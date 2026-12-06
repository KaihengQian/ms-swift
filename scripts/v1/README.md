# FunEmbed v1: Describe-then-Embed Multimodal Retrieval

Training and evaluation code for **Describe-then-Embed**, a generative embedding paradigm for ophthalmic multimodal retrieval, built on [Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B) and the [ms-swift](https://github.com/modelscope/ms-swift) training framework.

**TL;DR** — the model is trained to describe an input before embedding it. A single forward pass jointly optimizes a caption-generation loss and a contrastive loss:

```
L = λ · L_gen + L_contra,   λ = 5
```

The representation is the final hidden state of a trailing `<gen_emb>` token (L2-normalized). Training covers three image→text retrieval tasks: CFP→disease, OCT→disease, and CFP+OCT→disease. All training logic is registered via a plugin (`--custom_register_path`) — **no core ms-swift source files are modified**.

## Repository Layout

```
scripts/v1/
├── train/                      # training (see train/README.md)
│   ├── environment.yml         #   conda env "swift" (Python 3.10)
│   ├── requirements.txt        #   pinned training dependencies
│   ├── prompts/                #   query / doc instruction templates
│   └── scripts/
│       ├── describe_then_embed_plugin.py           # loss + template + metrics + sub-batch bucketing
│       └── describe_then_embed_qwen3_vl_emb_2b.sh # training entry point
└── eval/                       # evaluation (see eval/README.md)
    ├── environment.yml         #   conda env "funeval" (Python 3.11)
    ├── requirements.txt        #   pinned evaluation dependencies
    └── scripts/
        ├── run_eval.sh         # evaluation entry point (trained models + 5 zero-shot baselines)
        └── *_encoder.py         # per-model encoders (dte / native / UME-R1 / RIME / Embed-RL)
```

The evaluation framework itself lives at `scripts/funembed_eval/` (shared across versions).

> **Note on data**: the training JSONL and the evaluation bundle are private and not included in this repository. Prepare them as described in `train/README.md` §3 and obtain the bundle from the data provider.

## 1. Environment Setup

Two independent conda environments are used: `swift` for training and `funeval` for evaluation.

```bash
# (a) Training environment
conda create -n swift python=3.10 -y
conda activate swift
cd <repo-root> && pip install -e .                       # ms-swift (this fork)
pip install -r scripts/v1/train/requirements.txt

# (b) Evaluation environment
conda create -n funeval python=3.11 -y
conda activate funeval
pip install -e <repo-root>/scripts/funembed_eval        # provides the `funembed-eval` CLI
pip install -r scripts/v1/eval/requirements.txt
```

CUDA-enabled PyTorch wheels are already pinned in the requirements files; install them on a machine with a compatible CUDA driver. GPU count and card assignment are configurable at run time (next sections) — no fixed hardware assumption.

## 2. Model

| | |
|---|---|
| Base | Qwen3-VL-Embedding-2B (`model_type=qwen3_vl_emb`) |
| Adapter | LoRA r=16 / α=32 on all linear layers of the language backbone; ViT and aligner frozen |
| New token | `<gen_emb>` (initialized from the `<eos>` embedding row) appended at the end of every sequence |
| Representation | final hidden state at `<gen_emb>` (mean over `GEN_EMB_NUM` trailing tokens), L2-normalized |
| Contrastive loss | InfoNCE (τ=0.05, 1 positive + 16 hard negatives per sample) or CoSENT (`CONTRASTIVE_LOSS=cosent`) |

### Downloading the model

Download the base checkpoint from Hugging Face (or ModelScope) into a local directory, e.g.:

```bash
# Hugging Face
huggingface-cli download Qwen/Qwen3-VL-Embedding-2B --local-dir /path/to/models/Qwen3-VL-Embedding-2B

# ModelScope mirror (useful when HF is unreachable)
modelscope download --model Qwen/Qwen3-VL-Embedding-2B --local_dir /path/to/models/Qwen3-VL-Embedding-2B
```

The same applies to the optional third-party baseline models used by the evaluation baselines: [UME-R1-2B](https://huggingface.co/zhibinlan/UME-R1-2B), [RIME-2B](https://huggingface.co/leafyseay/RIME-2B) and [Embed-RL-2B](https://huggingface.co/ZoengHouNaam/Embed-RL-2B).

## 3. Data

Each training record is one **(sample, label, modality)** triple in a JSONL file. The dataset covers three image→text retrieval tasks (CFP→disease, OCT→disease, CFP+OCT→disease) over 22 shared disease labels. A single record:

```json
{
  "messages": [query instruction, assistant caption],       // anchor: image(s) + instruction -> bullet caption (<=3 bullets)
  "positive_messages": [[doc instruction, assistant description]],  // 1 positive doc: "Diagnosis: {label}" -> description (<=5 bullets)
  "negative_messages": [[...], ...],                         // 16 hard-negative docs (same doc format, non-GT labels)
  "images": ["/abs/path/..."],                               // CFP single image; OCT = n B-scans; combined = CFP first then B-scans
  "gt_labels": ["label_a", ...]                             // sample-level doctor-annotated label set (consumed by the CoSENT variant)
}
```

- **Query / doc instructions** are the templates in `train/prompts/*.json` (bullet-constrained; `Diagnosis:` prefix — one class is `no_abnormality`, so "Disease:" would be misleading). The doc-side description text is one bullet per sentence from the description bank.
- **Hard negatives**: the pool is the 22 labels minus the sample's full doctor-annotated label set, ranked by caption–label similarity (highest first); negatives are the top-16. The strict exclusion guarantees no true label ever appears as a negative.
- **Reference split** used in our runs: train 13,739 rows (C 5,442 / O 5,241 / B-combined 3,056), internal test 3,328, external test 3,145.

The training JSONL is **private** (contains medical images and annotations) and is not included in this repository. The builder script (`make_describe_embed_data.py`) lives in the project workspace, not in this repo; the schema above is the contract the training script expects (`--dataset <train.jsonl>`).

### Rewriting image paths

The `images` fields in the JSONL contain **absolute paths from the machine where the data was built** (e.g. `/data2/.../anno_mm_yulaoshilinyan_size1024/<batch>/<center>.../<sample>/<file>.jpg`). On a different machine, rewrite the prefix so the paths point to your local copy of the image collection:

```python
import json

OLD_PREFIX = "/data2/wqj/imgdata/anno_mm_yulaoshilinyan_size1024"   # machine where the data was built
NEW_PREFIX = "/your/local/path/anno_mm_yulaoshilinyan_size1024"

with open("train.jsonl") as fin, open("train.rewritten.jsonl", "w", encoding="utf-8") as fout:
    for line in fin:
        row = json.loads(line)
        row["images"] = [p.replace(OLD_PREFIX, NEW_PREFIX, 1) for p in row["images"]]
        fout.write(json.dumps(row, ensure_ascii=False) + "
")
```

The directory layout under the prefix (batch / center / sample / file) must be preserved — the relative structure is what the evaluation bundle's manifest matches against.

## 4. Training

One record per (sample, label, modality) triple — see §3 for the data schema.

```bash
conda activate swift
MODEL=/path/to/models/Qwen3-VL-Embedding-2B \
DATA=/path/to/describe_then_embed_train.jsonl \
OUTPUT_DIR=/path/to/output \
bash scripts/v1/train/scripts/describe_then_embed_qwen3_vl_emb_2b.sh
```

- Defaults: `NPROC=4` GPUs, `B=1` (one sample expands to 18 rows: anchor + 1 positive + 16 negatives), gradient accumulation derived for a **global batch of 64**, 5 epochs.
- All knobs are environment variables (`NPROC`, `CUDA_VISIBLE_DEVICES`, `MODEL`, `DATA`, `OUTPUT_DIR`, `CONTRASTIVE_LOSS`, `DESC_EMBED_LAMBDA`, …); see the header of the script. Adjust `NPROC`/`CUDA_VISIBLE_DEVICES` to your GPU count — the global batch stays 64 automatically.
- Memory-saving: a sub-batch modality bucketing sampler groups C/O/B rows so each micro-batch is single-modality (C/O chunks of 8, combined chunks of 2). ~20 GB per card with `B=1`.
- The CoSENT variant simply reruns the same script with `CONTRASTIVE_LOSS=cosent`.

## 5. Evaluation

The evaluation protocol is aligned with training: the same system prompt, the same query/doc instructions, and the same `<gen_emb>` representation — the model first **generates** a description for each branch (greedy, `max_new_tokens=256`), then **embeds** it through a training-shaped sequence (system + instruction user + generated assistant + trailing `<gen_emb>`).

```bash
conda activate funeval
bash scripts/v1/eval/scripts/run_eval.sh \
    --adapter <experiment dir or single checkpoint> \
    --bundle <private evaluation bundle> \
    --model /path/to/models/Qwen3-VL-Embedding-2B \
    --splits "internal_test external_test" \
    --gpu 0,1 --batch 8 --prompt-version new
```

- `--gpu` accepts a comma-separated card list; with one card per split, internal/external run in parallel (with a single card they run serially).
- **Metrics**: Hit@K / Recall@K / NDCG@K (K = 1, 3, 5) over five within-split case-retrieval directions (C_C, O_O, B_B, O_C, C_O) and three text-retrieval modalities (C/O/B → 22 disease definitions).
- **Zero-shot baselines**: five modes via `--mode baseline-native | baseline-untrained | baseline-ume | baseline-rime | baseline-embedrl` — pass the corresponding model directory via `--model`.
- Full parameter reference: `eval/README.md`.

## Notes

- Private medical data and evaluation outputs must not be uploaded to public repositories.
