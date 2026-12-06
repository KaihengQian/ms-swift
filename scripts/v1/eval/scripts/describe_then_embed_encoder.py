"""Describe-then-embed encoder plugin for the funembed-eval framework.

ALIGNED two-step representation (2026-12-03 revision) — the eval sequence is
now isomorphic to the TRAINING forward:

  1. GENERATE (causal_lm engine, qwen3_vl template): messages =
     [system: Qwen native default, user: training-side instruction] (images
     attached on the query side). Greedy, max 256 new tokens.
  2. EMBED (embedding engine, qwen3_vl_emb template): messages =
     [system: same, user: SAME training-side instruction,
      assistant: the generated description]. The encoding mirrors a training
     row (instruction as user + description as assistant); the template
     appends the trailing GEN_EMB_NUM <gen_emb> tokens and the vector is the
     mean of their final hidden states, L2-normalised.

Prompt version selection (env DTE_PROMPT_VERSION, default 'legacy'):
- 'legacy': the pre-2026-12-01 prompts (Disease: prefix, no bullet rules) —
  the templates the v0/v1/cap experiments actually trained on. Verbatim from
  git 937f5e2d / the backup_20261201_oldprompts snapshot.
- 'new': the current v1/prompts/*.json (Diagnosis: prefix, bullet-constrained)
  for experiments trained after 2026-12-01.
The framework's own I0/I1 system instructions never reach the model.

Baseline-untrained mode (env DTE_BASELINE_UNTRAINED=1): no adapter is
loaded; same aligned pipeline on the raw base model.

Contract required by funembed-eval ``encoder.backend=plugin``:
  create_encoder(config) -> object with .report: dict and
  .encode(branches) -> (np.float32 [N, d] unit-norm rows, [per-branch token count]).
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

GENERATION_MAX_NEW_TOKENS = 256
DEFAULT_SYSTEM = "Represent the user's input."
GEN_EMB_NUM = max(1, int(os.environ.get('GEN_EMB_NUM', '1')))
_TRAIN_V1_DIR = Path(os.environ.get('DTE_TRAIN_DIR',
                                    Path(__file__).resolve().parents[2] / 'train'))
_TEMPLATES_DIR = _TRAIN_V1_DIR / 'prompts'
PROMPT_VERSION = os.environ.get('DTE_PROMPT_VERSION', 'legacy').strip().lower()
BASELINE_UNTRAINED = os.environ.get('DTE_BASELINE_UNTRAINED', '').strip().lower() in {'1', 'true', 'yes', 'on'}

# Legacy (pre-2026-12-01) prompts — verbatim from git 937f5e2d; what the
# v0/v1/cap experiments' training data actually contains.
_LEGACY_QUERY = {
    'C': 'CFP Image: <image>\nDescribe the visual features of the Color Fundus Photography (CFP) image.',
    'O': 'OCT Scans: <image>...<image>\nDescribe the visual features of the Optical Coherence Tomography (OCT) scans.',
    'B': 'CFP Image: <image>\nOCT Scans: <image>...<image>\nDescribe the visual features of the provided images separately:',
}
_LEGACY_DOC = {
    'C': 'Disease: {DISEASE_NAME}\nDescribe the visual features for this disease in Color Fundus Photography (CFP).',
    'O': 'Disease: {DISEASE_NAME}\nDescribe the visual features for this disease in Optical Coherence Tomography (OCT).',
    'B': 'Disease: {DISEASE_NAME}\nDescribe the visual features for this disease separately in Color Fundus Photography (CFP) and Optical Coherence Tomography (OCT).',
}


def _load_instructions():
    if PROMPT_VERSION == 'new':
        q = json.loads((_TEMPLATES_DIR / 'query_instruction_prompt.json').read_text(encoding='utf-8'))
        d = json.loads((_TEMPLATES_DIR / 'doc_instruction_prompt.json').read_text(encoding='utf-8'))
        return ({'C': q['cfp_only'], 'O': q['oct_only'], 'B': q['cfp_oct_combined']},
                {'C': d['cfp_only'], 'O': d['oct_only'], 'B': d['cfp_oct_combined']})
    return dict(_LEGACY_QUERY), dict(_LEGACY_DOC)


def _format_label_for_prompt(raw_label):
    words = [w for w in raw_label.strip().split('_') if w]
    if not words:
        return raw_label
    return ' '.join(w[:1].upper() + w[1:] for w in words)


def _modality_from_branch(branch):
    n_img = len(branch.get('images') or [])
    if n_img == 0:
        return None
    if n_img >= 7:
        return 'B'
    if n_img >= 2:
        return 'O'
    return 'C'


def _doc_modality(branch):
    sys_txt = ' '.join(m['content'] for m in branch['messages'] if m['role'] == 'system').lower()
    has_oct, has_cfp = 'oct' in sys_txt, 'fundus' in sys_txt
    if has_oct and has_cfp:
        return 'B'
    if has_oct:
        return 'O'
    return 'C'


def _image_query_user(instr, mod, n_img):
    if mod == 'C':
        return instr['C'].replace('<image>', '<image>' * n_img)
    if mod == 'O':
        return instr['O'].replace('<image>...<image>', '<image>' * n_img)
    n_oct = max(0, n_img - 1)
    return instr['B'].replace(
        'CFP Image: <image>\nOCT Scans: <image>...<image>',
        'CFP Image: ' + '<image>' + '\nOCT Scans: ' + '<image>' * n_oct)


class DescribeThenEmbedEncoder:
    def __init__(self, config):
        e = config['encoder']
        framework = e.get('framework_path')
        if framework:
            sys.path.insert(0, framework)
        os.environ.update(HF_HUB_OFFLINE='1', MODELSCOPE_OFFLINE='1',
                          IMAGE_MAX_TOKEN_NUM=str(e.get('image_max_tokens', 1024)))

        train_plugin = e.get('train_plugin') or str(_TRAIN_V1_DIR / 'scripts' / 'describe_then_embed_plugin.py')
        spec = importlib.util.spec_from_file_location('dte_train_plugin', train_plugin)
        module = importlib.util.module_from_spec(spec)
        sys.modules['dte_train_plugin'] = module
        spec.loader.exec_module(module)

        import torch
        from swift.infer_engine import TransformersEngine, InferRequest, RequestConfig

        adapter = None if BASELINE_UNTRAINED else e.get('adapter')

        def make(task_type, template_type):
            return TransformersEngine(
                e['model'],
                adapters=[adapter] if adapter else None,
                model_type='qwen3_vl_emb',
                template_type=template_type,
                task_type=task_type,
                torch_dtype=torch.bfloat16,
                attn_impl='sdpa',
                device_map=e.get('device', 'cpu'),
                max_batch_size=e.get('batch_size', 1),
                new_special_tokens=['<gen_emb>'],
            )

        self.gen_engine = make('causal_lm', 'qwen3_vl')
        # Embedding engine uses the TRAINING template (describe_then_embed,
        # registered by the training plugin import above): it appends the
        # trailing GEN_EMB_NUM <gen_emb> tokens, so the embed input is
        # isomorphic to the training forward (system+user+assistant+<gen_emb>).
        self.emb_engine = make('embedding', 'describe_then_embed')
        for eng in (self.gen_engine, self.emb_engine):
            eng.model.requires_grad_(False)
            eng.model.eval()

        # <gen_emb> input embedding initialised from <eos> (idempotent, matches training)
        for eng in (self.gen_engine, self.emb_engine):
            tok = eng.processor.tokenizer
            gen_emb_id = tok.convert_tokens_to_ids('<gen_emb>')
            if gen_emb_id is not None and tok.eos_token_id is not None and gen_emb_id != tok.eos_token_id:
                with torch.no_grad():
                    w = eng.model.get_input_embeddings().weight
                    if w.shape[0] > max(gen_emb_id, tok.eos_token_id) and not torch.allclose(
                            w[gen_emb_id], w[tok.eos_token_id]):
                        w[gen_emb_id].copy_(w[tok.eos_token_id])

        self.gen_emb_num = GEN_EMB_NUM
        self.InferRequest = InferRequest
        self.torch = torch
        self.RequestConfig = RequestConfig
        self.query_instr, self.doc_instr = _load_instructions()
        self.classes = json.loads(Path(config['classes']).read_text(encoding='utf-8'))
        self.descriptions_dir = e.get('descriptions_dir') if e.get('save_descriptions') else None
        # doc branches arrive with the CANDIDATE TEXT as user (class name or,
        # under text_kind=definition, the full per-modality definition) — map
        # both back to the formatted disease label.
        self._label_by_normtext = {}
        texts_path = config.get('texts')
        definitions = {}
        if texts_path and Path(texts_path).is_file():
            try:
                for row in json.loads(Path(texts_path).read_text(encoding='utf-8')):
                    definitions[row['name'].strip().rstrip('.').lower()] = row.get('definition', {})
            except Exception:
                pass
        for c in self.classes:
            formatted = _format_label_for_prompt(c['label'])
            self._label_by_normtext[c['text'].strip().rstrip('.').lower()] = formatted
            for mod_def in (definitions.get(c['text'].strip().rstrip('.').lower()) or {}).values():
                if isinstance(mod_def, str) and mod_def.strip():
                    self._label_by_normtext[mod_def.strip().rstrip('.').lower()] = formatted

        self.report = {
            'backend': 'plugin',
            'implementation': 'describe_then_embed_two_step_aligned',
            'representation_protocol':
                f'generate(qwen default system + training-side user construction '
                f'[prompt_version={PROMPT_VERSION}], greedy, max_new_tokens='
                f'{GENERATION_MAX_NEW_TOKENS}) then embed via training-shaped sequence '
                f'(system + instruction user + generated assistant + trailing '
                f'GEN_EMB_NUM={GEN_EMB_NUM} <gen_emb>, mean-pool, L2)',
            'model': e['model'],
            'adapter': adapter,
            'baseline_untrained': BASELINE_UNTRAINED,
            'prompt_version': PROMPT_VERSION,
            'framework_path': framework,
            'train_plugin': train_plugin,
            'gen_template': 'qwen3_vl (causal_lm)',
            'emb_template': 'qwen3_vl_emb (embedding)',
            'query_instruction': self.query_instr,
            'doc_instruction': self.doc_instr,
            'system': DEFAULT_SYSTEM,
            'max_new_tokens': GENERATION_MAX_NEW_TOKENS,
            'train_new_special_tokens': ['<gen_emb>'],
            'save_descriptions': bool(self.descriptions_dir),
            'descriptions_dir': self.descriptions_dir,
        }

    # ---------------- steps ----------------
    def _generate(self, requests):
        cfg = self.RequestConfig(temperature=0, max_tokens=GENERATION_MAX_NEW_TOKENS)
        outs = self.gen_engine.infer(requests, cfg, use_tqdm=False)
        texts = []
        for r in outs:
            if isinstance(r, Exception):
                raise r
            texts.append(r.choices[0].message.content.strip())
        return texts

    def _embed(self, pairs):
        """Embed with TRAINING-SHAPED sequences.

        pairs: list of (user_instruction, generated_text) — the embed input
        mirrors a training row: system + user=instruction + assistant=text,
        the embedding template appends GEN_EMB_NUM trailing <gen_emb> tokens
        (the framework's embedding engine uses the describe_then_embed
        training template, which appends <gen_emb> at sequence end; the
        vector is the mean over those positions, L2-normalised).
        """
        reqs = [self.InferRequest(messages=[
            {'role': 'system', 'content': DEFAULT_SYSTEM},
            {'role': 'user', 'content': user},
            {'role': 'assistant', 'content': text}]) for user, text in pairs]
        # The qwen3_vl_emb template keeps the assistant turn visible and the
        # Qwen3VLEmbTemplate appends an empty assistant continuation; the
        # training template (registered below) is what appends <gen_emb>.
        # We register the training template name for the embedding engine by
        # re-creating it with the training template.
        outs = self.emb_engine.infer(reqs, self.RequestConfig(), use_tqdm=False)
        vecs, toks = [], []
        for r in outs:
            if isinstance(r, Exception):
                raise r
            emb = np.asarray(r.data[0].embedding, np.float64)
            n = float(np.linalg.norm(emb))
            if n == 0 or not np.isfinite(n):
                raise ValueError('non-finite or zero embedding')
            vecs.append(emb / n)
            toks.append(int(r.usage.prompt_tokens))
        return np.asarray(vecs, np.float32), toks

    # ---------------- framework contract ----------------
    def encode(self, branches):
        gen_reqs = []
        metas = []
        embed_pairs = []  # (user instruction, generated text) — training-shaped embed input
        for b in branches:
            images = b.get('images')
            if images:
                mod = _modality_from_branch(b)
                user = _image_query_user(self.query_instr, mod, len(images))
                kind = 'image_' + mod
                gen_reqs.append(self.InferRequest(
                    messages=[{'role': 'system', 'content': DEFAULT_SYSTEM},
                              {'role': 'user', 'content': user}],
                    images=list(images)))
            else:
                text = b['messages'][-1]['content']
                mod = _doc_modality(b)
                label = self._label_by_normtext.get(
                    text.strip().rstrip('.').lower(), _format_label_for_prompt(text))
                user = self.doc_instr[mod].replace('{DISEASE_NAME}', label)
                kind = 'doc_' + mod
                gen_reqs.append(self.InferRequest(
                    messages=[{'role': 'system', 'content': DEFAULT_SYSTEM},
                              {'role': 'user', 'content': user}]))
            metas.append({'kind': kind, 'prompt': user})
            embed_pairs.append(user)

        generated = self._generate(gen_reqs)
        vecs, toks = self._embed(list(zip(embed_pairs, generated)))
        self._dump_descriptions(metas, generated)

        norms = np.linalg.norm(vecs.astype(np.float64), axis=1)
        if not np.all(np.isfinite(vecs)):
            raise ValueError('non-finite vectors')
        if np.max(np.abs(norms - 1.0)) > 1e-3:
            raise ValueError('vectors not unit norm after fp32')
        return vecs, toks

    def _dump_descriptions(self, metas, generated):
        out_dir = self.descriptions_dir
        if not out_dir:
            return
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        by_kind = {}
        for meta, text in zip(metas, generated):
            by_kind.setdefault(meta['kind'], []).append(
                {'prompt': meta['prompt'], 'description': text})
        for kind, items in by_kind.items():
            with open(Path(out_dir) / f'{kind}.jsonl', 'a', encoding='utf-8') as f:
                for item in items:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')


def create_encoder(config):
    return DescribeThenEmbedEncoder(config)
