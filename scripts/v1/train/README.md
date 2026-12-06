# FunEmbed v1 Training — Describe-then-Embed on Qwen3-VL-Embedding-2B

Training entry for the v1 paradigm. See the top-level `scripts/v1/README.md` for the method overview, environment setup, and data schema; this README covers the directory contents, the training configuration knobs, and batch-size guidance derived from measured runs.

## 1. Directory Contents

| File | Description |
| --- | --- |
| `scripts/describe_then_embed_qwen3_vl_emb_2b.sh` | Training entry point. Paths (`MODEL`, `DATA`, `PLUGIN`, `OUTPUT_DIR`), GPU assignment (`NPROC`, `CUDA_VISIBLE_DEVICES`), and batch derivation (`B`, `ACC`) are all environment-variable overridable; defaults are relative to the script location, so it can be run from any directory. |
| `scripts/describe_then_embed_plugin.py` | The core plugin, loaded via `--custom_register_path` (no core ms-swift files are modified). Registers: `DescribeThenEmbedLoss` (joint loss, `GEN_LOSS_RATIO` schedule, per-term loss logging via the trainer's `custom_metrics` channel), `DescribeThenEmbedTemplate` (appends trailing `<gen_emb>` tokens, builds `gen_labels`, three-state `DOC_GEN_SUPERVISE`, embedding collator), `DescribeThenEmbedMetrics` (held-out `retrieval_top1` / `retrieval_mrr`), and the sub-batch modality-bucketing sampler patch. |
| `prompts/query_instruction_prompt.json` | Query-side instruction templates — `cfp_only` / `oct_only` / `cfp_oct_combined`; ≤3 bullet points per modality section; the combined task uses two sections (`CFP Features:` / `OCT Features:`). |
| `prompts/doc_instruction_prompt.json` | Doc-side instruction templates — `Diagnosis: {DISEASE_NAME}` prefix (one class is `no_abnormality`), ≤5 bullet points; the combined task uses the same two-section format. |
| `environment.yml` / `requirements.txt` | Environment lock for the `swift` conda env (Python 3.10, torch 2.14.1+cu130, transformers 5.20.2, peft 0.20.0, deepspeed 0.19.9). |

Key CLI flags wired by the entry script: `--loss_type describe_then_embed --template describe_then_embed --new_special_tokens '<gen_emb>' --eval_metric describe_then_embed --remove_unused_columns false` (the last flag lets the `gt_labels` column reach the template — required by the CoSENT variant, harmless for InfoNCE).

## 2. Training Configuration (Environment Variables)

| Variable | Default | Meaning |
| --- | --- | --- |
| `CONTRASTIVE_LOSS` | infonce | Contrastive loss variant: `infonce` (softmax over 1 positive + K negatives) or `cosent` (pairwise ranking loss; a doc is positive iff its label is in the sample's doctor-annotated GT set; negatives come only from the dataset-specified hard negatives, never collected from the batch; requires the `gt_labels` column). |
| `COSENT_SCALE` | 20.0 | CoSENT similarity scale (cosine × scale into the logsigmoid). |
| `COSENT_MAX_PAIRS` | 0 | Cap on (pos, neg) pairs per anchor for CoSENT (0 = full cartesian product). |
| `SUB_BATCH_BUCKETING` | on | Sub-batch modality bucketing: rows are grouped by C/O/B and cut into consecutive same-modality chunks, rotated with an epoch-seeded shuffle — every **micro-batch is single-modality**, avoiding cross-modality padding. The modality mix within a gradient-accumulation window is unaffected. |
| `SUB_BATCH_SIZE` | 8 | Chunk size for C/O rows (must divide the global batch). |
| `SUB_BATCH_SIZE_B` | 2 | Chunk size for combined (B) rows: a combined row carries CFP + all OCT B-scans and runs to `max_length`, so its chunks must stay small. |
| `SUB_BATCH_GLOBAL_BATCH` | 64 | Global effective batch (NPROC × B × ACC), used for divisibility checks. |
| `DESC_EMBED_LAMBDA` | 5 | Weight λ of the generative term in `L = λ·L_gen + L_contra` (the relative learning rate between the two objectives). |
| `INFONCE_TEMPERATURE` | 0.05 | InfoNCE temperature τ. |
| `INFONCE_HARD_NEGATIVES` | 16 | First K negatives per sample (data is ordered hardest-first). |
| `INFONCE_USE_BATCH` | false | Do not collect in-batch negatives (they are given explicitly in the data). |
| `DOC_GEN_SUPERVISE` | positive | Scope of doc-side generation supervision: `all` (positive + negative descriptions) / `positive` (positive only) / `none` (anchor caption only). |
| `GEN_LOSS_RATIO` | 1.0 | Fraction of training steps in which `L_gen` participates (`0.2` = first 20% of steps, contrastive-only afterwards). |
| `GEN_EMB_ATTN` | default | Attention ablation for the `<gen_emb>` row: `default` (full causal) / `caption_only` / `image_only`. |
| `GEN_EMB_NUM` | 1 | Number of trailing `<gen_emb>` tokens; the representation is the mean of their final hidden states (L2-normalized). The `<gen_emb>` input embedding is initialized from the `<eos>` row. |

Switching to the CoSENT variant is just `export CONTRASTIVE_LOSS=cosent` before running the same entry script.

## 3. Batch-Size Guidance

Measured on 2× RTX 5880 (48 GB each, deepspeed zero2, bf16, `max_length=8192`, gradient checkpointing):

| per_device_batch | Result |
| --- | --- |
| 1 | works — peak ~22.8 GB on long (4–5 image) samples |
| 2 | OOM on long samples (46.5 GB peak; the bottleneck is the long-sequence forward, not the doc supervision scope) |
| 4 / 8 | OOM on ordinary samples |
| 2 + sub-batch bucketing | still OOM — the batch counts **samples**, and one sample expands to 18 rows (anchor + 1 positive + 16 negatives); B=2 means 36 rows × 8192 tokens per forward |
| 1 + sub-batch bucketing | works — two cards, ACC=32, global batch 64; each micro-batch is one single-modality 18-row group |

Two facts drive the guidance: (i) the per-sample row expansion — 1 sample = 18 rows, and a combined-modality row alone nearly fills a 48 GB card; (ii) sub-batch bucketing removes the cross-modality padding overhead but cannot shrink an 18-row group below one forward.

**Suggested settings on H20 (141 GB)** — roughly 3× the measured 48 GB budget:

- Keep `B=1` and `SUB_BATCH_SIZE_B=2` (the safe baseline verified on 5880); the extra memory is better spent on throughput.
- Try `B=2` with sub-batch bucketing enabled (`SUB_BATCH_BUCKETING=on`): 36 rows per forward should fit comfortably in 141 GB with headroom for the combined-modality spike. If it holds for the first ~100 steps (longest combined samples appear early), raise to `B=3`.
- `B=4` is the stretch case — 72 rows × 8192 tokens; likely feasible on 141 GB without bucketing penalties but verify with a short `--max_steps 50` run first.
- The entry script auto-derives `ACC` for a global batch of 64 (`ACC = 64 / (NPROC × B)`); if you change `B`, also revisit `SUB_BATCH_GLOBAL_BATCH` if you want a different global batch.
- Estimate the wall-clock gain before committing: the 5880 run at `B=1` averaged ~255 s/step (2 cards, 5 epochs = 1055 steps ≈ 75 h); `B=2` roughly halves the step count's per-step overhead only if the forward scales — measure, don't assume.
