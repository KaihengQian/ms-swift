"""Embed-RL encoder plugin for the funembed-eval framework.

Baseline D: third-party model, native single-forward inference protocol:
- Input: user content = images (query side) + the NEW describe instruction
  (v1/prompts current revision) + "Summarize the above content in one word:";
  assistant = "<emb>" (fixed). system absent (its native protocol has none).
- Representation: ONE forward through the language backbone
  (model.model(**inputs)); hidden state at the LAST occurrence of <emb>,
  L2-normalised (replicates its get_embedding_reps).

Contract: create_encoder(config) -> object with .report and
.encode(branches) -> (np.float32 [N, d] unit-norm rows, [token counts]).
"""
import json
import os
from pathlib import Path

import numpy as np
import torch

SUMMARY_INSTRUCTION = "Summarize the above content in one word:"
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


def _get_embedding_reps(last_hidden_state, input_ids, emb_token_id):
    """Replicates Embed-RL's get_embedding_reps: hidden at the last <emb>."""
    if emb_token_id is None:
        return last_hidden_state[:, -1, :]
    embedding_idx = (input_ids == emb_token_id)
    batch_size = last_hidden_state.shape[0]
    embedding_pos = []
    for i in range(batch_size):
        positions = torch.where(embedding_idx[i])[0]
        embedding_pos.append(positions[-1] if len(positions) > 0 else input_ids.shape[1] - 1)
    embedding_pos = torch.tensor(embedding_pos, device=last_hidden_state.device)
    reps = last_hidden_state[
        torch.arange(batch_size, device=last_hidden_state.device), embedding_pos]
    return reps


class EmbedRlEncoder:
    def __init__(self, config):
        e = config['encoder']
        os.environ.update(HF_HUB_OFFLINE='1', MODELSCOPE_OFFLINE='1')
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        from qwen_vl_utils import process_vision_info
        self.process_vision_info = process_vision_info

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            e['model'], dtype=torch.bfloat16,
            device_map=e.get('device', 'cpu'), low_cpu_mem_usage=True,
            trust_remote_code=True)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(e['model'], trust_remote_code=True)

        cfg = self.model.config
        if getattr(cfg, 'emb_token_ids', None):
            self.emb_token_id = cfg.emb_token_ids[0]
        else:
            self.emb_token_id = self.processor.tokenizer.convert_tokens_to_ids('<emb>')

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

        self.report = {
            'backend': 'plugin',
            'implementation': 'embed_rl_forward',
            'representation_protocol':
                'single forward; user = images + new describe instruction + '
                '"Summarize the above content in one word:", assistant = <emb>; '
                'hidden state at the last <emb> position, L2',
            'model': e['model'],
            'emb_token_id': self.emb_token_id,
            'summary_instruction': SUMMARY_INSTRUCTION,
            'query_instruction': self.query_instr,
            'doc_instruction': self.doc_instr,
        }

    def encode(self, branches):
        vecs, toks = [], []
        for b in branches:
            images = b.get('images')
            if images:
                mod = _modality_from_branch(b)
                user = _render_query_user(self.query_instr, mod, len(images))
                content = [{'type': 'image', 'image': p, 'min_pixels': MIN_PIXELS, 'max_pixels': MAX_PIXELS}
                           for p in images]
                content.append({'type': 'text', 'text': user})
            else:
                text = b['messages'][-1]['content']
                mod = _doc_modality(b)
                label = self._label_by_normtext.get(
                    text.strip().rstrip('.').lower(), _format_label_for_prompt(text))
                user = self.doc_instr[mod].replace('{DISEASE_NAME}', label)
                content = [{'type': 'text', 'text': user}]
            content.append({'type': 'text', 'text': SUMMARY_INSTRUCTION})
            messages = [
                {'role': 'user', 'content': content},
                {'role': 'assistant', 'content': [{'type': 'text', 'text': '<emb>'}]},
            ]
            text = self.processor.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False)
            image_inputs, video_inputs, video_kwargs = self.process_vision_info(
                [messages], return_video_kwargs=True,
                image_patch_size=16, return_video_metadata=True)
            inputs = self.processor(
                text=[text], images=image_inputs, videos=video_inputs,
                video_metadata=None, **video_kwargs,
                do_resize=True, padding=True, return_tensors='pt')
            inputs = inputs.to(self.model.device)
            with torch.no_grad():
                outputs = self.model.model(**inputs, return_dict=True)
            rep = _get_embedding_reps(
                outputs.last_hidden_state, inputs['input_ids'], self.emb_token_id)
            rep = torch.nn.functional.normalize(rep.float(), p=2, dim=-1)
            vecs.append(rep[0].cpu().numpy().astype(np.float64))
            toks.append(int(inputs['input_ids'].shape[1]))
        vecs = np.asarray(vecs, np.float32)
        norms = np.linalg.norm(vecs.astype(np.float64), axis=1)
        if np.max(np.abs(norms - 1.0)) > 1e-3:
            raise ValueError('vectors not unit norm after fp32')
        return vecs, toks


def create_encoder(config):
    return EmbedRlEncoder(config)
