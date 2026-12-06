export INFONCE_TEMPERATURE=0.05
# 参与前 K 个负例（按相似度从高到低，前 K 个即最难 K 个）；16 = 全部
export INFONCE_HARD_NEGATIVES=16
export INFONCE_USE_BATCH=false
# 对比损失变体：infonce（默认，单正例 softmax）或 cosent
# （CoSENT 成对排序损失，组内 GT 感知：doc 标签 ∈ 样本医生 GT 即为正，
#   负例仅为数据集为该样本指定的负例、不从 batch 收集；
#   需数据含 gt_labels 字段 + --remove_unused_columns false）
export CONTRASTIVE_LOSS=${CONTRASTIVE_LOSS:-infonce}
# CoSENT 专属：相似度缩放（cos·scale 进 logsigmoid）
export COSENT_SCALE=${COSENT_SCALE:-20.0}
# CoSENT 专属：每 anchor 的 (pos,neg) 配对数上限（0=不设限；完整笛卡尔积）
export COSENT_MAX_PAIRS=${COSENT_MAX_PAIRS:-0}
# λ：生成式损失的相对学习率权重（L = λ·L_gen + L_contra，生成式学习需要更大学习率）
export DESC_EMBED_LAMBDA=5
# <gen_emb> 行注意力模式：default / caption_only / image_only
export GEN_EMB_ATTN=default
# Doc 侧生成监督范围：all（正+负例描述都监督）/ positive（仅正例）/ none
export DOC_GEN_SUPERVISE=positive
# L_gen 参与训练的步数比例（1.0=全程；0.2=仅前 20% 步，之后纯对比）
export GEN_LOSS_RATIO=1.0
# 序列末尾连续 <gen_emb> token 数（>=1）
export GEN_EMB_NUM=1

# Sub-batch 模态分桶（自 v2 移植）：按 C/O/B 分桶切成连续同模态块，
# 每个微批为单模态（免跨模态 padding）。C/O 块大小 SUB_BATCH_SIZE；
# B（combined）模态行含 CFP+全部 OCT B-scan、序列顶到 max_length，
# 单独用更小的 SUB_BATCH_SIZE_B（默认 2 = 单微批一个 18 行组）。
export SUB_BATCH_BUCKETING=${SUB_BATCH_BUCKETING:-on}
export SUB_BATCH_SIZE=${SUB_BATCH_SIZE:-8}
export SUB_BATCH_SIZE_B=${SUB_BATCH_SIZE_B:-2}
export SUB_BATCH_GLOBAL_BATCH=${SUB_BATCH_GLOBAL_BATCH:-64}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ===== 路径（按需修改；默认相对本脚本定位，可在任意目录执行）=====
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-/home/qkh/models/Qwen--Qwen3-VL-Embedding-2B}
PLUGIN=${PLUGIN:-${SCRIPT_DIR}/describe_then_embed_plugin.py}
DATA=${DATA:-/home/qkh/FunEmbed/20261027_model_train/v1/data/describe_then_embed_train.jsonl}
OUTPUT_DIR=${OUTPUT_DIR:-/home/qkh/FunEmbed/20261027_model_train/v1/models/default}

# ===== batch 推导：有效 batch 固定 64 =====
# B=1：embedding 任务每行样本在 collator 展开为 18 行（anchor+正例+16 负例），
# combined 模态 18 行×8192 token 已接近单卡上限；B=2（36 行）实测 OOM（2026-12-02）。
# 与 v2 btoks 一致取 B=1；两卡 ACC=32、四卡 ACC=16。
NPROC=${NPROC:-4}
B=${B:-1}
ACC=${ACC:-$((SUB_BATCH_GLOBAL_BATCH / (NPROC * B)))}

NPROC_PER_NODE=${NPROC} \
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3} \
swift sft \
    --model ${MODEL} \
    --model_type qwen3_vl_emb \
    --task_type embedding \
    --tuner_type lora \
    --loss_type describe_then_embed \
    --template describe_then_embed \
    --new_special_tokens '<gen_emb>' \
    --dataset ${DATA} \
    --custom_register_path ${PLUGIN} \
    --padding_free false \
    --torch_dtype bfloat16 \
    --max_length 8192 \
    --gradient_checkpointing true \
    --split_dataset_ratio 0.02 \
    --per_device_train_batch_size ${B} \
    --gradient_accumulation_steps ${ACC} \
    --learning_rate 2e-5 \
    --warmup_ratio 0.05 \
    --lr_scheduler_type cosine \
    --num_train_epochs 5 \
    --save_steps 0.2 \
    --eval_steps 0.1 \
    --eval_metric describe_then_embed \
    --logging_steps 20 \
    --save_total_limit 5 \
    --target_modules all-linear \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --freeze_llm false \
    --freeze_vit true \
    --freeze_aligner true \
    --remove_unused_columns false \
    --output_dir ${OUTPUT_DIR} \
    --deepspeed zero2
