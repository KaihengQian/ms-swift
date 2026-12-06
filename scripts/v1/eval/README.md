# FunEmbed v1 Evaluation — Describe-then-Embed Retrieval Protocol

Evaluation entry for the v1 paradigm. See the top-level `scripts/v1/README.md` for the method overview, environment setup, model download, the evaluation protocol, and the usage quick start; this README covers the directory contents, the configuration knobs, and throughput guidance derived from measured runs.

## 1. Directory Contents

| File | Description |
| --- | --- |
| `scripts/run_eval.sh` | Evaluation entry point. Wraps the full pipeline (init-lab → patch → check → encode → evaluate → audit), supports evaluating one checkpoint or all checkpoints of an experiment, the five zero-shot baseline modes, and dual-split parallelism across GPUs. |
| `scripts/describe_then_embed_encoder.py` | Two-step encoder plugin for trained checkpoints (generate a description, then embed it through a training-shaped sequence). Loaded by the framework via `encoder.backend=plugin`. |
| `scripts/baseline_native_encoder.py` | Baseline encoder — raw Qwen inputs (modality declaration / label line only) with the native last-token representation. |
| `scripts/ume_r1_encoder.py` | Baseline encoder for [UME-R1](https://huggingface.co/zhibinlan/UME-R1-2B) (generative mode, `max_new_tokens=1024`, thinking + `<gen_emb>`). |
| `scripts/rime_encoder.py` | Baseline encoder for [RIME](https://huggingface.co/leafyseay/RIME-2B) (generative mode, official RIME prompt appended). |
| `scripts/embed_rl_encoder.py` | Baseline encoder for [Embed-RL](https://huggingface.co/ZoengHouNaam/Embed-RL-2B) (single forward, `<emb>` position). |
| `environment.yml` / `requirements.txt` | Environment lock for the `funeval` conda env (Python 3.11, torch 2.9.1+cu128, transformers 4.57.3). |

The evaluation framework itself lives at `../../funembed_eval/` (lab-delivered, pinned from `wvw13/ms-swift@4504dad`; install with `pip install -e` to get the `funembed-eval` CLI). The private evaluation bundle (manifest, classes, texts) is **not** in this repository — obtain it from the data provider.

Run outputs include a `descriptions/` directory with the generated text per branch (prompt + description), for manual inspection of the generation step.

## 2. Configuration (CLI Flags and Environment Variables)

| Flag / variable | Default | Meaning |
| --- | --- | --- |
| `--bundle` | required | Private evaluation bundle directory (manifest/classes/texts/bundle.json). |
| `--adapter` | required for `dte` mode | A single checkpoint dir, or an experiment dir containing `checkpoint-*` (all are evaluated). |
| `--mode` | dte | `dte` (trained checkpoints) or one of the five baselines: `baseline-native`, `baseline-untrained`, `baseline-ume`, `baseline-rime`, `baseline-embedrl`. Baseline models are passed via `--model`. |
| `--splits` | "internal_test external_test" | Space-separated; with one GPU per split they run in parallel. |
| `--gpu` | "0,1" | Comma-separated card list, one card per split (cycled if fewer). |
| `--batch` | 8 | Per-GPU inference batch (shared by the generation and embedding steps). |
| `--model` | (local Qwen3-VL-Embedding-2B path) | Base model directory; pass your downloaded checkpoint path here (see top-level README §2). |
| `--prompt-version` | new | Template generation for the dte encoder: `new` (bullet-constrained) / `legacy` (`Disease:` style) — must match what the checkpoint was trained on. |
| `--work-dir` | (workspace path) | Root for run outputs. |
| `--run-name` | auto per mode/split | Override the run label. |
| `--smoke` | off | Quick test: 2 queries / 4 gallery / 22 texts. |
| `GEN_EMB_NUM` (env) | 1 | Trailing `<gen_emb>` tokens; must match training. |

## 3. Throughput Guidance

Measured on a single RTX 5880 (48 GB), where the heaviest branch is B-modality (7 images):

| batch | Result | Peak memory | Throughput |
| --- | --- | --- | --- |
| 2 / 4 / 8 | OK | 11.4 / 14.8 / 21.7 GB | 2.7 / 1.85 / **1.45 s/branch** |
| 16 | OK | 35.4 GB | 1.34 s/branch |
| 17–24 | OOM | ~45 GB | — |

Default is `--batch 8`: batch 16 fits but is close to the ceiling and the throughput gain flattens. Text branches are far lighter than image branches. On larger-memory GPUs (e.g. H20 141 GB), `--batch 16` is safe with wide headroom; the two-step pipeline is generation-bound on CPU (expect hours per split on GPU vs days on CPU).

A full run (one checkpoint × one split ≈ 1038 image queries × 3 modalities + 66 doc branches) takes roughly 1–2 hours per GPU at batch 8; an experiment with 5 checkpoints × 2 splits ≈ 10–20 GPU-hours total.
