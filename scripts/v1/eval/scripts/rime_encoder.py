"""RIME (gen mode) encoder plugin for the funembed-eval framework.

Baseline D: third-party generative-embedding model (Rewrite-driven),
gen mode only, per its repo demo/image_gen_embed_demo.py protocol:
- Input: system = Qwen native default; user = the NEW describe instruction
  (v1/prompts current revision) + the RIME official prompt appended
  verbatim ("\n<disc_emb>\nGiven the above input text, images, videos, or any
  combination of the three. First output the thinking process in <thinking>
  tags. Then, use the <gen_emb> embedding tag to summarize both the thinking
  process and all the input given."); query branches carry the images.
- Generation: greedy, max_new_tokens=1024 (thinking needs headroom).
- Representation: the final hidden state one position AFTER the LAST
  generated <gen_emb> token (demo's get_gen_embedding_idx j+1), L2.

Image pixels aligned with the other baselines: min 128*32*32, max 768*32*32.

Contract: create_encoder(config) -> object with .report and
.encode(branches) -> (np.float32 [N, d] unit-norm rows, [token counts]).
"""
import json
import os
from pathlib import Path

import numpy as np
import torch

DEFAULT_SYSTEM = "Represent the user's input."
RIME_PROMPT = ("\n<disc_emb>\n"
               "Given the above input text, images, videos, or any combination of the three. "
               "First output the thinking process in <thinking> tags. "
               "Then, use the <gen_emb> embedding tag to summarize both the thinking process "
               "and all the input given.")
MAX_NEW_TOKENS = 1024
TRAIN_V1_DIR = Path(os.environ.get('DTE_TRAIN_DIR',
                                   Path(__file__).resolve().parents[2] / 'train'))
MIN_PIXELS = 128 * 32 * 32
MAX_PIXELS = 768 * 32 * 32


def _load_instructions():
    q = json.loads((TRAIN_V1_DIR / 'prompts' / 'query_instruction_prompt.json').read_text(encoding='utf-8'))
    d = json.loads((TRAIN_V1_DIR / 'prompts' / 'doc_instruction_prompt.json').read_text(encoding='utf-8'))
    return ({'C': q['cfp_only'], 'O': q['oct_only'], 'B': q['cfp_oct_combined']},
            {'C': d['cfp_only'], 'O': d['oct_only'], 'B': d['cfp_oct_combined']})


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


def _render_query_user(instr, mod, n_img):
    if mod == 'C':
        return instr['C'].replace('<image>', '<image>' * n_img)
    if mod == 'O':
        return instr['O'].replace('<image>...<image>', '<image>' * n_img)
    n_oct = max(0, n_img - 1)
    return instr['B'].replace(
        'CFP Image: <image>\nOCT Scans: <image>...<image>',
        'CFP Image: ' + '<image>' + '\nOCT Scans: ' + '<image>' * n_oct)


class RimeEncoder:
    def __init__(self, config):
        e = config['encoder']
        os.environ.update(HF_HUB_OFFLINE='1', MODELSCOPE_OFFLINE='1')
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        from qwen_vl_utils import process_vision_info
        self.process_vision_info = process_vision_info

        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            e['model'], dtype=torch.bfloat16,
            device_map=e.get('device', 'cpu'), low_cpu_mem_usage=True)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(
            e['model'], min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

        self.query_instr, self.doc_instr = _load_instructions()
        self.classes = json.loads(Path(config['classes']).read_text(encoding='utf-8'))
        texts_path = config.get('texts')
        definitions = {}
        if texts_path and Path(texts_path).is_file():
            try:
                for row in json.loads(Path(texts_path).read_text(encoding='utf-8')):
                    definitions[row['name'].strip().rstrip('.').lower()] = row.get('definition', {})
            except Exception:
                pass
        self._label_by_normtext = {}
        for c in self.classes:
            formatted = _format_label_for_prompt(c['label'])
            self._label_by_normtext[c['text'].strip().rstrip('.').lower()] = formatted
            for mod_def in (definitions.get(c['text'].strip().rstrip('.').lower()) or {}).values():
                if isinstance(mod_def, str) and mod_def.strip():
                    self._label_by_normtext[mod_def.strip().rstrip('.').lower()] = formatted

        self.descriptions_dir = e.get('descriptions_dir') if e.get('save_descriptions') else None

        self.report = {
            'backend': 'plugin',
            'implementation': 'rime_gen',
            'representation_protocol':
                f'generative: user = new describe instruction + RIME official prompt, greedy, '
                f'max_new_tokens={MAX_NEW_TOKENS}; representation = hidden state one position '
                f'after the last generated <gen_emb> token, L2',
            'model': e['model'],
            'system': DEFAULT_SYSTEM,
            'max_new_tokens': MAX_NEW_TOKENS,
            'rime_prompt': RIME_PROMPT,
            'query_instruction': self.query_instr,
            'doc_instruction': self.doc_instr,
            'min_pixels': MIN_PIXELS,
            'max_pixels': MAX_PIXELS,
            'save_descriptions': bool(self.descriptions_dir),
        }

    def _gen_embedding(self, messages):
        """Generate and extract the post-<gen_emb> hidden state for ONE branch."""
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs, _ = self.process_vision_info([messages], return_video_kwargs=True)
        inputs = self.processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors='pt')
        inputs = inputs.to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                temperature=None, output_hidden_states=True,
                return_dict_in_generate=True, use_cache=True)
        gen_ids = out.sequences
        hidden_states = out.hidden_states
        trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs['input_ids'], gen_ids)]
        gen_emb_id = self.processor.tokenizer.get_vocab()['<gen_emb>']

        # demo protocol: position AFTER the last generated <gen_emb>; fallback last token
        seq = trimmed[0].tolist()
        idx = None
        for j in range(len(seq) - 1, -1, -1):
            if seq[j] == gen_emb_id:
                idx = j + 1
                break
        if idx is None or idx >= len(seq):
            idx = len(seq) - 1
        # hidden_states[step][-1]: that generation step's last layer, batch 0
        step = min(idx, len(hidden_states) - 1)
        rep = hidden_states[step][-1][0]
        if rep.dim() > 1:
            rep = rep[-1]
        if not torch.isfinite(rep).all():
            # degenerate generation (runaway text, no <gen_emb>) produced a
            # non-finite hidden state — fall back to the LAST generated step's
            # last-layer hidden, which is finite even for garbage text
            rep = hidden_states[-1][-1][0]
            if rep.dim() > 1:
                rep = rep[-1]
        rep = torch.nn.functional.normalize(rep.float(), p=2, dim=-1)
        if not torch.isfinite(rep).all():
            rep = torch.zeros_like(rep)  # ultimate guard; framework rejects non-finite
        return rep.cpu().numpy().astype(np.float64), len(seq), seq

    def encode(self, branches):
        vecs, toks = [], []
        dump = []
        for b in branches:
            images = b.get('images')
            if images:
                mod = _modality_from_branch(b)
                user = _render_query_user(self.query_instr, mod, len(images))
                content = [{'type': 'image', 'image': p, 'min_pixels': MIN_PIXELS, 'max_pixels': MAX_PIXELS}
                           for p in images]
                content.append({'type': 'text', 'text': user + RIME_PROMPT})
                kind = 'image_' + mod
            else:
                text = b['messages'][-1]['content']
                mod = _doc_modality(b)
                label = self._label_by_normtext.get(
                    text.strip().rstrip('.').lower(), _format_label_for_prompt(text))
                user = self.doc_instr[mod].replace('{DISEASE_NAME}', label)
                content = [{'type': 'text', 'text': user + RIME_PROMPT}]
                kind = 'doc_' + mod
            messages = [{'role': 'system', 'content': DEFAULT_SYSTEM},
                         {'role': 'user', 'content': content}]
            rep, n_tok, seq = self._gen_embedding(messages)
            vecs.append(rep)
            toks.append(n_tok)
            dump.append({'kind': kind, 'prompt': (user + RIME_PROMPT)[:400],
                         'description': self.processor.tokenizer.decode(seq, skip_special_tokens=True)[:600]})
        self._dump(dump)
        vecs = np.asarray(vecs, np.float32)
        norms = np.linalg.norm(vecs.astype(np.float64), axis=1)
        if np.max(np.abs(norms - 1.0)) > 1e-3:
            raise ValueError('vectors not unit norm after fp32')
        return vecs, toks

    def _dump(self, items):
        if not self.descriptions_dir:
            return
        Path(self.descriptions_dir).mkdir(parents=True, exist_ok=True)
        by_kind = {}
        for it in items:
            by_kind.setdefault(it['kind'], []).append(
                {'prompt': it['prompt'], 'description': it['description']})
        for kind, rows in by_kind.items():
            with open(Path(self.descriptions_dir) / f'{kind}.jsonl', 'a', encoding='utf-8') as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')


def create_encoder(config):
    return RimeEncoder(config)
