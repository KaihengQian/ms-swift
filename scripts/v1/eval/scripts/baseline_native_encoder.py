"""Baseline-native encoder plugin for the funembed-eval framework.

Baseline A (native / out-of-the-box): the MOST RAW input construction and
Qwen's native last-token representation — no task instructions, no generation:

- query side user = the modality declaration line only (v1 prompt templates
  truncated right after the modality line; everything from '\nDescribe...'
  onward is removed):
    C: 'CFP Image: <image>'
    O: 'OCT Scans: <image>...<image>'   (expanded to the actual count)
    B: 'CFP Image: <image>\nOCT Scans: <image>...<image>'
- doc side user = the disease label line only ('Diagnosis: {label}'); no
  definition text, no describe instruction.
- system = the Qwen native default ('Represent the user's input.'), same on
  both sides; the framework's I0/I1 instructions never reach the model.
- representation: last-valid-input-token final hidden state, L2 — the
  factory extraction protocol (equivalent to the framework's
  representation=swift_embedding path, with our truncated inputs).

Contract: create_encoder(config) -> object with .report and
.encode(branches) -> (np.float32 [N, d] unit-norm, [token counts]).
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

DEFAULT_SYSTEM = "Represent the user's input."
_TRAIN_V1_DIR = Path(os.environ.get('DTE_TRAIN_DIR',
                                    Path(__file__).resolve().parents[2] / 'train'))

# Truncated modality declaration lines (from the v1 query templates with the
# '\nDescribe...' instruction tail removed).
_DECLARE_QUERY = {
    'C': 'CFP Image: <image>',
    'O': 'OCT Scans: <image>...<image>',
    'B': 'CFP Image: <image>\nOCT Scans: <image>...<image>',
}
_DOC_LABEL_TEMPLATE = 'Diagnosis: {DISEASE_NAME}'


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


def _image_query_user(mod, n_img):
    if mod == 'C':
        return _DECLARE_QUERY['C'].replace('<image>', '<image>' * n_img)
    if mod == 'O':
        return _DECLARE_QUERY['O'].replace('<image>...<image>', '<image>' * n_img)
    n_oct = max(0, n_img - 1)
    return _DECLARE_QUERY['B'].replace(
        'CFP Image: <image>\nOCT Scans: <image>...<image>',
        'CFP Image: ' + '<image>' + '\nOCT Scans: ' + '<image>' * n_oct)


class BaselineNativeEncoder:
    def __init__(self, config):
        e = config['encoder']
        framework = e.get('framework_path')
        if framework:
            sys.path.insert(0, framework)
        os.environ.update(HF_HUB_OFFLINE='1', MODELSCOPE_OFFLINE='1',
                          IMAGE_MAX_TOKEN_NUM=str(e.get('image_max_tokens', 1024)))

        import torch
        from swift.infer_engine import TransformersEngine, InferRequest, RequestConfig

        adapter = e.get('adapter')  # normally None for the zero-shot baseline
        self.engine = TransformersEngine(
            e['model'],
            adapters=[adapter] if adapter else None,
            model_type='qwen3_vl_emb',
            template_type='qwen3_vl_emb',
            task_type='embedding',
            torch_dtype=torch.bfloat16,
            attn_impl='sdpa',
            device_map=e.get('device', 'cpu'),
            max_batch_size=e.get('batch_size', 1),
        )
        self.engine.model.requires_grad_(False)
        self.engine.model.eval()
        self.InferRequest = InferRequest
        self.RequestConfig = RequestConfig

        self.classes = json.loads(Path(config['classes']).read_text(encoding='utf-8'))
        # doc branches arrive with the candidate text as user (class name or,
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
            'implementation': 'baseline_native',
            'representation_protocol':
                'last-valid-input-token final hidden state, L2; inputs: query = '
                'modality declaration line only, doc = disease label line only, '
                'system = Qwen native default; no instructions, no generation',
            'model': e['model'],
            'adapter': adapter,
            'framework_path': framework,
            'query_declaration': _DECLARE_QUERY,
            'doc_label_template': _DOC_LABEL_TEMPLATE,
            'system': DEFAULT_SYSTEM,
        }

    def encode(self, branches):
        reqs = []
        for b in branches:
            images = b.get('images')
            if images:
                mod = _modality_from_branch(b)
                user = _image_query_user(mod, len(images))
                reqs.append(self.InferRequest(
                    messages=[{'role': 'system', 'content': DEFAULT_SYSTEM},
                              {'role': 'user', 'content': user}],
                    images=list(images)))
            else:
                text = b['messages'][-1]['content']
                label = self._label_by_normtext.get(
                    text.strip().rstrip('.').lower(), _format_label_for_prompt(text))
                user = _DOC_LABEL_TEMPLATE.replace('{DISEASE_NAME}', label)
                reqs.append(self.InferRequest(
                    messages=[{'role': 'system', 'content': DEFAULT_SYSTEM},
                              {'role': 'user', 'content': user}]))
        outs = self.engine.infer(reqs, self.RequestConfig(), use_tqdm=False)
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
        vecs = np.asarray(vecs, np.float32)
        norms = np.linalg.norm(vecs.astype(np.float64), axis=1)
        if np.max(np.abs(norms - 1.0)) > 1e-3:
            raise ValueError('vectors not unit norm after fp32')
        return vecs, toks


def create_encoder(config):
    return BaselineNativeEncoder(config)
