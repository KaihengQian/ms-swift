# Copyright (c) FunEmbed Contributors.
"""Describe-then-Embed training plugin for ms-swift.

Load via `--custom_register_path /path/to/describe_then_embed_plugin.py` together with
`--loss_type describe_then_embed`, `--template describe_then_embed` and
`--new_special_tokens '<gen_emb>'`.

The contrastive term is selected by `CONTRASTIVE_LOSS`:
- `infonce` (default): ms-swift InfonceLoss, non-batch mode, 1 positive + K negatives
  per sample. A sample's other GT labels among the negatives are a known
  limitation (multi-label data has no room for them in the softmax).
- `cosent`: CoSENT pairwise ranking loss (sentence-transformers style),
  relevance = doc label ∈ sample doctor-GT set (multi-positive aware, matches
  retrieval semantics). Requires the dataset `gt_labels` column, hence
  `--remove_unused_columns false`.

This plugin ONLY adds new names into the existing registries (loss_map + template mapping);
it does not modify any core ms-swift source file.
"""
import os

import torch
import torch.nn.functional as F
from torch import nn

from swift.loss import BaseLoss, loss_map
from swift.loss.embedding import InfonceLoss
from swift.metrics import eval_metrics_map
from swift.metrics.base import EvalMetrics
from swift.model.patcher import get_lm_head_model
from swift.model.utils import get_llm_model
from swift.template.register import register_template
from swift.template.templates.qwen import Qwen3VLEmbTemplate, QwenTemplateMeta
from swift.utils import get_logger

logger = get_logger()

# Running loss instance (set in DescribeThenEmbedLoss.__init__); lets the logging
# callback read per-term loss components. Per-rank in DDP (each process has its own).
_LOSS_INSTANCE = None


def _extract_doc_label(messages):
    """Parse the doc label from a row's user message.

    Doc user first line: 'Diagnosis: {RAW_LABEL}' (2026-12-01 prompt revision;
    the pre-revision data used 'Disease: {RAW_LABEL}'). Anchor rows carry none.
    """
    for message in (messages or []):
        if message.get('role') != 'user':
            continue
        for line in str(message.get('content', '')).split('\n'):
            for prefix in ('Diagnosis:', 'Disease:'):
                if line.startswith(prefix):
                    return line[len(prefix):].strip()
    return None


class DescribeThenEmbedMetrics(EvalMetrics):
    """Retrieval metric for the describe-then-embed layout.

    The collator emits, per sample, exactly 18 embeddings in order
    `[anchor, positive, negative_0 .. negative_15]`. We group the eval
    predictions into chunks of 18 and measure how often the positive ranks
    first (retrieval top-1) plus the mean reciprocal rank of the positive.
    """

    def __init__(self, args, trainer):
        super().__init__(args, trainer)

    def compute_metrics(self, eval_prediction):
        preds = eval_prediction.predictions
        if not isinstance(preds, torch.Tensor):
            preds = torch.tensor(preds)
        preds = preds.float()
        if preds.ndim != 2 or preds.shape[0] < 18:
            return {}
        group = 18
        n_groups = preds.shape[0] // group
        preds = preds[:n_groups * group].reshape(n_groups, group, -1)
        anchor = F.normalize(preds[:, 0], dim=-1)   # [G, D]
        docs = F.normalize(preds[:, 1:], dim=-1)    # [G, 17, D]
        sims = torch.einsum('gd,gkd->gk', anchor, docs)  # [G, 17]
        # `positive` is docs[:, 0]
        top1 = (sims.argmax(dim=1) == 0).float().mean().item()
        rank = (sims > sims[:, 0:1]).sum(dim=1).float()
        mrr = (1.0 / (rank + 1.0)).mean().item()
        return {'retrieval_top1': top1, 'retrieval_mrr': mrr}


eval_metrics_map['describe_then_embed'] = DescribeThenEmbedMetrics

GEN_EMB_TOKEN = '<gen_emb>'
# number of consecutive <gen_emb> tokens appended per sequence (>=1);
# the representation vector is the L2-normalised mean of the hidden states
# at all <gen_emb> positions (mean pooling).
GEN_EMB_NUM = max(1, int(os.environ.get('GEN_EMB_NUM', '1')))


def _init_gen_emb_from_eos(model, tokenizer, gen_emb_id):
    """Copy the eos token's embedding row into the <gen_emb> row (one-shot, in place).

    Called right before the first forward. The base model's embed_tokens is frozen
    in this training setup, so <gen_emb>'s input vector would otherwise stay at its
    random init; initialising it from <eos> gives the pooled positions a sane
    starting point. Safe to call multiple times (idempotent).
    """
    eos_id = tokenizer.eos_token_id
    if eos_id is None or eos_id == gen_emb_id:
        return False
    with torch.no_grad():
        embed = model.get_input_embeddings()
        weight = embed.weight
        if weight.shape[0] <= max(eos_id, gen_emb_id):
            return False
        src, dst = weight[eos_id], weight[gen_emb_id]
        if not torch.allclose(src, dst):
            weight[gen_emb_id].copy_(src)
            return True
    return False


class DescribeThenEmbedLoss(BaseLoss):
    """Joint loss L = lambda_gen * L_gen + L_contrastive.

    - L_contrastive: `CONTRASTIVE_LOSS=infonce` (default) reuses ms-swift
      InfonceLoss (non-batch mode with fixed K negatives); `cosent` uses the
      CoSENT pairwise ranking loss whose relevance is doctor-GT-aware, so a
      sample's multiple GT labels all act as positives.
    - L_gen: token-level cross entropy over the description tokens (Query caption + Doc
      dictionary description), computed by re-applying the original lm_head weights onto the
      full last hidden states H.
    - DESC_EMBED_LAMBDA weights the GENERATIVE term: generative learning needs a larger
      effective learning rate than contrastive learning, so L_gen is scaled by lambda_gen.
    """

    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.lambda_gen = float(os.environ.get('DESC_EMBED_LAMBDA', '5.0'))
        # Fraction of the total training steps during which the generative loss L_gen
        # participates. GEN_LOSS_RATIO=0.2 keeps L_gen only for the first 20% of steps;
        # afterwards the loss is contrastive-only. 1.0 (default) keeps L_gen always on.
        self.gen_loss_ratio = float(os.environ.get('GEN_LOSS_RATIO', '1.0'))
        self.gen_emb_num = GEN_EMB_NUM
        self._gen_emb_init_done = False
        self._infonce = InfonceLoss(args, trainer)
        self._lm_head = None
        self._setup_done = False
        self.contrastive_loss = os.environ.get('CONTRASTIVE_LOSS', 'infonce').strip().lower()
        if self.contrastive_loss not in {'infonce', 'cosent'}:
            raise ValueError(
                f"[DescribeThenEmbed] CONTRASTIVE_LOSS={self.contrastive_loss!r} is not one of "
                "{'infonce', 'cosent'}.")
        self.cosent_scale = float(os.environ.get('COSENT_SCALE', '20.0'))
        self.cosent_pairs_per_anchor = int(os.environ.get('COSENT_MAX_PAIRS', '0'))
        logger.info(
            f'[DescribeThenEmbed] lambda_gen={self.lambda_gen} '
            f'gen_loss_ratio={self.gen_loss_ratio} gen_emb_num={self.gen_emb_num} '
            f'contrastive_loss={self.contrastive_loss}')

        global _LOSS_INSTANCE
        _LOSS_INSTANCE = self
        # 分项损失走 trainer.custom_metrics:ms-swift 的 Trainer.log() 会自动
        # compute+reset 并写入 logging.jsonl(transformers on_log 钩子会被 mixin.log 绕过)。

    def _report(self, name, value):
        """累计一个分项到 trainer 的 custom_metrics['train']（log 时自动求均值）。"""
        metrics = getattr(self.trainer, 'custom_metrics', None)
        if metrics is None:
            return
        metrics['train'][name].update(value)

    def _gen_loss_active(self) -> bool:
        if self.gen_loss_ratio >= 1.0:
            return True
        state = getattr(self.trainer, 'state', None)
        if state is None:
            return True
        max_steps = getattr(state, 'max_steps', None)
        if not max_steps:
            return True
        step = getattr(state, 'global_step', 0) or 0
        return (step / max_steps) < self.gen_loss_ratio

    def _setup(self):
        if self._setup_done:
            return
        self._setup_done = True
        model = self.trainer.model
        model_meta = self.trainer.model_meta
        lm_head_model = get_lm_head_model(model, model_meta=model_meta)
        lm_head = getattr(lm_head_model, 'lm_head', None)
        if not isinstance(lm_head, nn.Linear):
            raise RuntimeError(
                f'[DescribeThenEmbed] cannot locate a nn.Linear `lm_head`; found {type(lm_head)!r}.')
        self._lm_head = lm_head
        if not self._gen_emb_init_done:
            copied = _init_gen_emb_from_eos(
                self.trainer.model, self.trainer.template.tokenizer,
                self.trainer.template.gen_emb_token_id)
            self._gen_emb_init_done = True
            if copied:
                logger.info('[DescribeThenEmbed] <gen_emb> input embedding initialised '
                            'from <eos> embedding row.')

    def _pooled_embedding(self, E_last, H, template):
        """Mean-pool the hidden states at all <gen_emb> positions, then L2-normalise.

        Falls back to the framework-provided last-token embedding (E_last) when the
        position mask is unavailable, so GEN_EMB_NUM=1 without a mask behaves exactly
        like the original single-token protocol.
        """
        mask = getattr(template, '_last_gen_emb_mask', None)
        if mask is None or H is None or not bool(mask.any()):
            return E_last
        pooled = (H * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        pooled = F.normalize(pooled.float(), p=2, dim=-1)
        return pooled

    def _group_rows(self, labels):
        """Return (group_size, n_groups, anchor_offsets) from the row-level labels.

        labels is the flat float tensor [N_rows] with 1 at each group's anchor.
        Rows of one group are contiguous: [anchor, positive, neg0..negK].
        """
        anchors = torch.nonzero(labels, as_tuple=False).flatten().tolist()
        if isinstance(anchors, int):
            anchors = [anchors]
        n_groups = len(anchors)
        if n_groups == 0:
            return None
        group_size = labels.shape[0] // n_groups
        return group_size, n_groups, anchors

    def _cosent_loss(self, E, labels, row_doc_labels, row_gt_labels):
        """CoSENT pairwise ranking loss over each sample's own rows only.

        Relevance is GT-aware WITHIN the group: doc row j of sample g is a
        positive iff its label is in g's doctor-GT set (with the
        pollution-free negative pool this is exactly the dataset's positive
        row; any additional GT-labelled rows in the group also count as
        positives). NEGATIVES are ONLY the dataset-specified hard negatives
        of the sample — no cross-group rows (other anchors or other samples'
        docs) are ever collected from the batch.

        For every anchor, every (pos, neg) combination of ITS OWN doc rows
        contributes one ranking pair

            L = mean over (pos, neg) of -log σ(s(anchor, pos) - s(anchor, neg))

        so any positive similarity must exceed any negative similarity — no
        positive is skipped, and no softmax denominator exists. COSENT_MAX_PAIRS
        caps the per-anchor pair budget (0 = no cap). s = cosine · COSENT_SCALE;
        E rows are L2-normalised so the dot product is the cosine.
        """
        if not row_doc_labels or not row_gt_labels:
            raise RuntimeError(
                '[DescribeThenEmbed] CoSENT requires row_doc_labels / row_gt_labels '
                '(regenerate the data with gt_labels and pass --remove_unused_columns false).')
        grouped = self._group_rows(labels)
        if grouped is None:
            return E.new_zeros(())
        group_size, n_groups, anchors = grouped
        ai, pi, ni = [], [], []
        for g in range(n_groups):
            # the group's own doc rows only: [anchor+1, anchor+group_size)
            gt = set(row_gt_labels[g] or [])
            pos_idx, neg_idx = [], []
            for j in range(anchors[g] + 1, anchors[g] + group_size):
                dl = row_doc_labels[j]
                if dl and dl in gt:
                    pos_idx.append(j)
                else:
                    neg_idx.append(j)
            if not pos_idx or not neg_idx:
                continue
            pos_t = torch.tensor(pos_idx, device=E.device)
            neg_t = torch.tensor(neg_idx, device=E.device)
            n_pairs = len(pos_idx) * len(neg_idx)
            cap = self.cosent_pairs_per_anchor
            if cap and cap > 0 and n_pairs > cap:
                # uniform subsample of the cartesian set
                flat = torch.randint(n_pairs, (cap,), device=E.device)
                p_sel = flat // len(neg_idx)
                n_sel = flat % len(neg_idx)
            else:
                p_sel = torch.arange(len(pos_idx), device=E.device).repeat_interleave(len(neg_idx))
                n_sel = torch.arange(len(neg_idx), device=E.device).repeat(len(pos_idx))
            ai.append(torch.full_like(p_sel, anchors[g]))
            pi.append(pos_t[p_sel])
            ni.append(neg_t[n_sel])
        if not ai:
            return E.new_zeros(())
        ai = torch.cat(ai)
        pi = torch.cat(pi)
        ni = torch.cat(ni)
        s_pos = (E[ai] * E[pi]).sum(-1) * self.cosent_scale
        s_neg = (E[ai] * E[ni]).sum(-1) * self.cosent_scale
        return (-F.logsigmoid(s_pos - s_neg)).mean()

    def __call__(self, outputs, labels, *, num_items_in_batch=None, loss_scale=None, **kwargs):
        self._setup()
        template = self.trainer.template
        E_last = outputs['last_hidden_state']  # [N, D] framework last-valid-token embedding
        H = template._last_H  # [N, T, D]
        gen_labels = template._last_gen_labels  # [N, T] int64
        E = self._pooled_embedding(E_last, H, template)

        if self.contrastive_loss == 'cosent':
            # row-level label metadata (template._post_encode pops them; only
            # present when the dataset carries gt_labels, i.e.
            # --remove_unused_columns false)
            row_doc_labels = template._last_row_doc_labels  # per-row doc label ('' for anchors)
            row_gt_labels = template._last_row_gt_labels  # per-sample GT list, aligned with groups
            loss_contrastive = self._cosent_loss(E, labels, row_doc_labels, row_gt_labels)
        else:
            loss_contrastive = self._infonce({'last_hidden_state': E}, labels)

        loss_gen = E.new_zeros(())
        if self._gen_loss_active():
            if H is None:
                raise RuntimeError('[DescribeThenEmbed] `_last_H` is None; the H-capture hook did not fire.')
            if gen_labels is not None:
                rolled = torch.roll(gen_labels, shifts=-1, dims=-1)
                mask = rolled != -100
                if mask.any():
                    H_sup = H[mask]  # [S, D]
                    targets = rolled[mask].long()
                    Z = F.linear(H_sup, self._lm_head.weight, self._lm_head.bias)
                    loss_gen = F.cross_entropy(Z.float(), targets)

        self._report('loss_gen', loss_gen.detach().item())
        self._report('loss_contrastive', loss_contrastive.detach().item())
        return self.lambda_gen * loss_gen + loss_contrastive


loss_map['describe_then_embed'] = DescribeThenEmbedLoss


class DescribeThenEmbedTemplate(Qwen3VLEmbTemplate):
    gen_emb_token = GEN_EMB_TOKEN

    def _init_placeholder_tokens(self):
        super()._init_placeholder_tokens()
        self.placeholder_tokens = list(self.placeholder_tokens)
        # Doc-side generation supervision scope:
        #   all      - supervise positive + all negative doc descriptions (default)
        #   positive - supervise only the positive doc description (negatives masked)
        #   none     - supervise no doc description (anchor caption only)
        # Backwards-compatible aliases: true -> all, false -> none.
        doc_gen = os.environ.get('DOC_GEN_SUPERVISE', 'all').strip().lower()
        doc_gen = {'true': 'all', 'false': 'none'}.get(doc_gen, doc_gen)
        if doc_gen not in {'all', 'positive', 'none'}:
            raise ValueError(
                f"[DescribeThenEmbed] DOC_GEN_SUPERVISE={doc_gen!r} is not one of "
                "{'all', 'positive', 'none'}.")
        self.doc_gen_supervise = doc_gen
        attn_mode = os.environ.get('GEN_EMB_ATTN', 'default')
        valid_attn_modes = {'default', 'caption_only', 'image_only'}
        if attn_mode not in valid_attn_modes:
            raise ValueError(
                f'[DescribeThenEmbed] GEN_EMB_ATTN={attn_mode!r} is not one of {sorted(valid_attn_modes)}.')
        self.gen_emb_attn_mode = attn_mode
        gen_emb_id = self.tokenizer.convert_tokens_to_ids(self.gen_emb_token)
        if gen_emb_id is None:
            raise ValueError(
                f"[DescribeThenEmbed] token {self.gen_emb_token!r} not found in the tokenizer. "
                f"Please pass `--new_special_tokens '<gen_emb>'`.")
        self.gen_emb_token_id = gen_emb_id
        if self.gen_emb_token_id not in self.placeholder_tokens:
            self.placeholder_tokens.append(self.gen_emb_token_id)
        self.gen_emb_num = GEN_EMB_NUM

    def _encode(self, inputs):
        encoded = super()._encode(inputs)
        gen_emb_id = self.gen_emb_token_id
        n = self.gen_emb_num
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        gen_labels = list(labels) if labels is not None else [-100] * len(input_ids)
        # Row-level label metadata for the CoSENT contrastive variant:
        # - this row's doc label, parsed from the user text ('Diagnosis: X',
        #   legacy 'Disease: X'); anchor rows carry None;
        # - the anchor's full doctor-GT label set, read from the row-level
        #   `gt_labels` dataset field (survives only with
        #   --remove_unused_columns false; CoSENT runs must pass it — the
        #   InfoNCE path works without).
        doc_label = _extract_doc_label(inputs.messages)
        gt_labels = (inputs.extra_kwargs or {}).get('gt_labels') if hasattr(inputs, 'extra_kwargs') else None
        # <gen_emb> positions marker (for mean pooling over the pooled tokens)
        gen_emb_mask = [0] * len(input_ids) + [1] * n
        input_ids = list(input_ids) + [gen_emb_id] * n
        if labels is not None:
            labels = list(labels) + [-100] * n
        gen_labels = list(gen_labels) + [-100] * n
        encoded['input_ids'] = input_ids
        encoded['labels'] = labels
        encoded['gen_labels'] = gen_labels
        encoded['gen_emb_mask'] = gen_emb_mask
        encoded['row_doc_label'] = doc_label
        encoded['row_gt_labels'] = list(gt_labels) if gt_labels else None
        loss_scale = encoded.get('loss_scale')
        if loss_scale is not None:
            encoded['loss_scale'] = list(loss_scale) + [0] * n
        mm_token_type_ids = encoded.get('mm_token_type_ids')
        if mm_token_type_ids is not None:
            if not isinstance(mm_token_type_ids, torch.Tensor):
                mm_token_type_ids = torch.tensor(mm_token_type_ids)
            encoded['mm_token_type_ids'] = torch.cat(
                [mm_token_type_ids, torch.zeros(n, dtype=mm_token_type_ids.dtype)])
        return encoded

    def _truncate(self, input_ids, labels, encoded, truncation_strategy):
        gen_labels = encoded.get('gen_labels')
        if gen_labels is not None:
            placeholder_tokens = torch.tensor(self.placeholder_tokens)
            input_ids_tensor = torch.tensor(input_ids)
            protected = (input_ids_tensor[:, None] == placeholder_tokens).any(dim=-1)
            n_protected = protected.sum().item()
            if n_protected < self.max_length:
                non_protected = (~protected).nonzero(as_tuple=True)[0]
                if truncation_strategy == 'left':
                    idx = non_protected[-(self.max_length - n_protected):]
                else:
                    idx = non_protected[:self.max_length - n_protected]
                protected[idx] = True
            gen_labels = torch.tensor(gen_labels)[protected].tolist()
            gen_labels[0] = -100
            encoded['gen_labels'] = gen_labels
        gen_emb_mask = encoded.get('gen_emb_mask')
        if gen_emb_mask is not None:
            # keep the mask aligned with the truncated input_ids
            keep = torch.tensor(gen_emb_mask[:len(input_ids)])
            if len(keep) < len(input_ids):
                keep = torch.cat([keep, torch.zeros(len(input_ids) - len(keep), dtype=keep.dtype)])
            encoded['gen_emb_mask'] = keep.tolist()
        return super()._truncate(input_ids, labels, encoded, truncation_strategy)

    def _post_encode(self, model, inputs):
        self._last_gen_labels = inputs.pop('gen_labels', None)
        self._last_gen_emb_mask = inputs.pop('gen_emb_mask', None)
        self._last_row_doc_labels = inputs.pop('row_doc_labels', None)
        self._last_row_gt_labels = inputs.pop('row_gt_labels', None)
        self._ensure_H_capture_hook(model)
        return super()._post_encode(model, inputs)

    def _ensure_H_capture_hook(self, model):
        if getattr(self, '_H_hook_registered', False):
            return
        llm_model = get_llm_model(model, model_meta=self.model_meta)

        def _capture_H(module, args, kwargs, output):
            if hasattr(output, 'last_hidden_state'):
                self._last_H = output.last_hidden_state
            else:
                self._last_H = output[0]

        llm_model.register_forward_hook(_capture_H, with_kwargs=True)
        self._H_hook_registered = True
        logger.info(f'[DescribeThenEmbed] registered H-capture hook on {llm_model.__class__.__name__}.')

        if self.gen_emb_attn_mode != 'default':
            def _apply_ablation_mask(module, args, kwargs):
                inputs_embeds = kwargs.get('inputs_embeds')
                if inputs_embeds is not None and 'attention_mask' in kwargs:
                    kwargs = dict(kwargs)
                    kwargs['attention_mask'] = self._build_ablation_4d_mask(
                        inputs_embeds,
                        kwargs['attention_mask'],
                        kwargs.get('visual_pos_masks'),
                        getattr(self, '_last_gen_labels', None),
                    )
                return args, kwargs

            llm_model.register_forward_pre_hook(_apply_ablation_mask, with_kwargs=True)
            logger.info(
                f'[DescribeThenEmbed] registered GEN_EMB_ATTN ablation-mask pre-hook '
                f'(mode={self.gen_emb_attn_mode}) on {llm_model.__class__.__name__}.')

    def _build_ablation_4d_mask(self, inputs_embeds, attention_mask, visual_pos_masks, gen_labels):
        r"""Build a custom 4D additive mask restricting the `<gen_emb>` query row.

        All rows keep the standard causal + padding pattern. For the `<gen_emb>` row (the
        rightmost valid token of each sequence) the attended key/value columns are restricted to
        `caption_only` (token-level description labels) or `image_only` (visual token positions).
        """
        B, T = inputs_embeds.shape[:2]
        device = inputs_embeds.device

        if attention_mask is not None:
            valid = attention_mask.bool().to(device)
        else:
            valid = torch.ones(B, T, dtype=torch.bool, device=device)

        causal = torch.ones(T, T, dtype=torch.bool, device=device).tril()
        mask = causal[None, None, :, :] & valid[:, None, None, :]  # [B, 1, T, T]

        if self.gen_emb_attn_mode == 'caption_only':
            allowed = gen_labels != -100 if gen_labels is not None else torch.zeros(
                B, T, dtype=torch.bool, device=device)
        elif self.gen_emb_attn_mode == 'image_only':
            allowed = visual_pos_masks.bool().to(device) if visual_pos_masks is not None else torch.zeros(
                B, T, dtype=torch.bool, device=device)
        else:  # pragma: no cover - guarded by _init_placeholder_tokens
            raise ValueError(f'[DescribeThenEmbed] unknown GEN_EMB_ATTN mode: {self.gen_emb_attn_mode!r}')

        gen_emb_pos = valid.sum(dim=1) - 1  # [B]; index of the last valid token (<gen_emb>)
        diag = torch.arange(T, device=device)[None, :] == gen_emb_pos[:, None]  # keep self-attention
        allowed = (allowed | diag).to(device)

        for b in range(B):
            gp = gen_emb_pos[b]
            mask[b, 0, gp] = causal[gp] & valid[b] & allowed[b]

        return mask

    def _embedding_data_collator(self, batch, *, padding_to=None):
        labels = []
        new_batch = []
        gen_labels_rows = []
        gen_emb_mask_rows = []
        doc_label_rows = []
        doc_gen_supervise = getattr(self, 'doc_gen_supervise', 'all')
        for b in batch:
            if 'input_ids' in b:
                new_batch += [b]
                gen_labels_rows += [b.get('gen_labels')]
                gen_emb_mask_rows += [b.get('gen_emb_mask')]
                doc_label_rows += [b.get('row_doc_label')]
            else:
                keys = [key for key in b.keys() if 'negative' in key]
                max_neg = None
                for key in keys:
                    value_list = b[key]
                    suffix = key[len('negative_'):]
                    max_neg = len(value_list)
                    for i, value in enumerate(value_list):
                        b[f'negative{i}_{suffix}'] = value
                    b.pop(key)

                indexes = ['anchor_', 'positive_']
                if max_neg is not None:
                    for i in range(0, max_neg):
                        indexes.append(f'negative{i}_')
                for prefix in indexes:
                    new_batch += self._fetch_inputs_startswith([b], prefix)
                    gl = b.get(prefix + 'gen_labels')
                    gm = b.get(prefix + 'gen_emb_mask')
                    dl = b.get(prefix + 'row_doc_label')
                    if gl is not None and prefix != 'anchor_':
                        mask = doc_gen_supervise == 'none' or (doc_gen_supervise == 'positive'
                                                               and prefix.startswith('negative'))
                        if mask:
                            gl = [-100] * len(gl)
                    gen_labels_rows += [gl]
                    gen_emb_mask_rows += [gm if gm is not None else []]
                    doc_label_rows += [dl]
            labels.extend(b.get('labels', []))
        res = self._data_collator(new_batch, padding_to=padding_to)
        if labels:
            res['labels'] = torch.tensor(labels, dtype=torch.float32)
        if any(gl is not None for gl in gen_labels_rows):
            if 'input_ids' in res:
                max_len = res['input_ids'].shape[-1]
            else:
                max_len = max(len(gl) for gl in gen_labels_rows if gl is not None)
            padded = []
            for gl in gen_labels_rows:
                if gl is None:
                    gl = []
                padded.append(list(gl) + [-100] * (max_len - len(gl)))
            res['gen_labels'] = torch.tensor(padded, dtype=torch.long)
        if any(len(gm) > 0 for gm in gen_emb_mask_rows):
            max_len = res['input_ids'].shape[-1]
            padded = []
            for gm in gen_emb_mask_rows:
                gm = gm or []
                padded.append(list(gm) + [0] * (max_len - len(gm)))
            res['gen_emb_mask'] = torch.tensor(padded, dtype=torch.bool)
        if any(d is not None for d in doc_label_rows):
            res['row_doc_labels'] = [d if d is not None else '' for d in doc_label_rows]
        # anchor rows' doctor-GT label sets (dataset `gt_labels` field, requires
        # --remove_unused_columns false); one entry per BATCH SAMPLE, aligned
        # with the 18-row groups.
        anchor_gts = [b.get('anchor_row_gt_labels') for b in batch]
        if any(g is not None for g in anchor_gts):
            res['row_gt_labels'] = [g if g is not None else [] for g in anchor_gts]
        return res


register_template(
    QwenTemplateMeta(
        'describe_then_embed',
        default_system="Represent the user's input.",
        suffix=['<|endoftext|>'],
        template_cls=DescribeThenEmbedTemplate,
    ))

# ---------------------------------------------------------------------------
# Sub-batch modality bucketing (SUB_BATCH env switches, default on; ported
# from the v2 btoks plugin 2026-12-02).
#
# Without this patch the trainer's BatchSamplerShard does a global
# torch.randperm over rows, so every micro batch mixes C/O/B modalities and
# pads to the longest (combined/OCT) sequence of the batch. With the patch the
# row order is built as:
#   1. every row's modality is read from the dataset (query user text);
#   2. rows are bucketed by modality, each bucket cut into consecutive
#      SUB_BATCH_SIZE-sized chunks (contiguous same-source rows — the jsonl is
#      already modality-run-ordered, so 'consecutive' preserves the
#      file-native grouping);
#   3. the chunk list is rotated with a per-epoch seed (data_seed + epoch,
#      same determinism model as set_epoch); the unfolded chunk sequence
#      replaces randperm, then the per-rank stride split proceeds as before.
# SUB_BATCH_SIZE must divide the global batch (default 64 = NPROC x B x ACC)
# and be a multiple of the micro-batch row count (NPROC x B), so chunk
# boundaries never split a micro batch: each MICRO batch is single-modality
# and its padding is dominated only by its own modality (C rows no longer pad
# to combined/OCT lengths). A global batch consists of GLOBAL/SUB_BATCH chunks,
# which DO mix modalities across the gradient-accumulation window (the
# rotation shuffles C/O/B chunks) — per-sample 18-row groups are unaffected.
# ---------------------------------------------------------------------------
SUB_BATCH_BUCKETING = os.environ.get('SUB_BATCH_BUCKETING', 'on').strip().lower() in {'1', 'true', 'yes', 'on'}
SUB_BATCH_SIZE = int(os.environ.get('SUB_BATCH_SIZE', '8'))
_GLOBAL_BATCH = int(os.environ.get('SUB_BATCH_GLOBAL_BATCH', '64'))
# Per-modality chunk override for the combined (B) modality: combined rows carry
# CFP + all OCT B-scans and run to max_length, so a full SUB_BATCH of them can
# OOM even when C/O micro batches fit. B chunks use this size instead
# (default 2 = one 18-row group pair per micro batch with B=2 per device).
# Must be a multiple of the per-rank micro-batch row count (NPROC x B / NPROC
# aligned per rank is NOT required — chunks are cut globally then strided; the
# constraint is that NPROC x B must be a multiple of the chunk size so a
# micro batch never spans two chunks of different modality).
SUB_BATCH_SIZE_B = int(os.environ.get('SUB_BATCH_SIZE_B', '2'))


def _chunk_size_for(modality):
    return SUB_BATCH_SIZE_B if modality == 'B' and SUB_BATCH_SIZE_B > 0 else SUB_BATCH_SIZE


def _modalities_via_column(dataset, n):
    """Read the per-row modality WITHOUT triggering the per-row encode.

    dataset[i] on the trainer's train_dataset runs the full template encode
    (image loading + visual preprocessing) per row — iterating it at dataloader
    construction costs hours. A column batch read (`dataset['messages']`) goes
    through arrow only and returns the raw text for all rows at once.
    """
    try:
        col = dataset['messages']
        mods = []
        for msgs in col:
            user = str(msgs[0].get('content', '')) if msgs else ''
            if user.startswith('CFP Image: <image>') and 'OCT Scans' in user:
                mods.append('B')
            elif 'OCT' in user.split('\n')[0]:
                mods.append('O')
            else:
                mods.append('C')
        if len(mods) == n:
            return mods
    except Exception:
        pass
    return None


def _build_subbatch_order(trainer):
    """Rotated chunk index order for the current epoch; returns a plain list
    of row indices (length == len(dataset), a permutation)."""
    dataset = trainer.train_dataset
    n = len(dataset)
    sub = SUB_BATCH_SIZE
    if sub <= 0 or n == 0:
        return None
    if _GLOBAL_BATCH % sub != 0:
        raise ValueError(
            f'[DescribeThenEmbed] SUB_BATCH_SIZE={sub} must divide the global batch {_GLOBAL_BATCH}')
    if SUB_BATCH_SIZE_B > 0 and _GLOBAL_BATCH % SUB_BATCH_SIZE_B != 0:
        raise ValueError(
            f'[DescribeThenEmbed] SUB_BATCH_SIZE_B={SUB_BATCH_SIZE_B} must divide the global batch {_GLOBAL_BATCH}')
    mods = _modalities_via_column(dataset, n)
    if mods is None:
        logger.warning('[DescribeThenEmbed] column modality read failed; sub-batch bucketing off.')
        return None
    # bucket by modality; chunks are consecutive rows of the SAME modality
    # (file order is preserved inside each chunk).
    buckets = {'C': [], 'O': [], 'B': []}
    cur, run = [], []
    for i, m in enumerate(mods):
        if run and mods[run[-1]] != m:
            cur.append(run)
            run = []
        run.append(i)
    cur.append(run)
    for run in cur:
        buckets[mods[run[0]]].append(run)
    chunks = []
    for m in 'COB':
        size = _chunk_size_for(m)
        for run in buckets[m]:
            for s in range(0, len(run), size):
                chunks.append(run[s:s + size])
    # epoch-seeded rotation of the chunk order
    epoch = getattr(trainer, '_dte_epoch', 0)
    seed = (getattr(trainer.args, 'data_seed', None) or 0) + epoch
    rng = torch.Generator()
    rng.manual_seed(int(seed))
    order = torch.randperm(len(chunks), generator=rng).tolist()
    out = []
    for c in (chunks[i] for i in order):
        out.extend(c)
    return out


def patch_subbatch_sampler():
    """Wrap the Trainer class get_train_dataloader to replace the global
    shuffle with the sub-batch bucketed order (no core source changes)."""
    if not SUB_BATCH_BUCKETING:
        return
    from swift.trainers.mixin import DataLoaderMixin

    if getattr(DataLoaderMixin, '_dte_subbatch_patched', False):
        return
    DataLoaderMixin._dte_subbatch_patched = True

    _orig_get_train_dataloader = DataLoaderMixin.get_train_dataloader

    def _subbatch_get_train_dataloader(self, skip_batches=0):
        from swift.dataloader.shard import BatchSamplerShard
        # refresh the rotation epoch from the trainer state (the loop
        # rebuilds the dataloader every epoch; state.epoch updates in place)
        state = getattr(self, 'state', None)
        if state is not None:
            self._dte_epoch = int(getattr(state, 'epoch', 0) or 0)
        order = _build_subbatch_order(self)
        if order is None:
            return _orig_get_train_dataloader(self, skip_batches=skip_batches)

        _orig_iter = BatchSamplerShard.__iter__

        def _bucketed_iter(sampler_self):
            # deterministic bucketed order replaces the randperm; the
            # per-rank stride split and micro-batch chunking are inherited.
            if sampler_self.shuffle:
                total_idx = list(order)
            else:
                total_idx = range(sampler_self.rank, sampler_self.total_samples * sampler_self.world_size,
                                  sampler_self.world_size)
            total_idx = total_idx[sampler_self.rank::sampler_self.world_size]
            batch = []
            for idx in total_idx:
                batch.append(idx)
                if len(batch) == sampler_self.batch_size:
                    yield batch
                    batch = []
            if not sampler_self.drop_last and len(batch) > 0:
                yield batch
            return

        BatchSamplerShard.__iter__ = _bucketed_iter
        try:
            return _orig_get_train_dataloader(self, skip_batches=skip_batches)
        finally:
            BatchSamplerShard.__iter__ = _orig_iter

    DataLoaderMixin.get_train_dataloader = _subbatch_get_train_dataloader
    logger.info(f'[DescribeThenEmbed] sub-batch modality bucketing ON '
                f'(sub_batch={SUB_BATCH_SIZE}, sub_batch_B={SUB_BATCH_SIZE_B}, '
                f'global_batch={_GLOBAL_BATCH}); '
                'per-epoch rotation uses data_seed+epoch.')


# The rotation epoch is re-read from trainer.state at every dataloader
# construction (the loop rebuilds the dataloader each epoch).
patch_subbatch_sampler()
