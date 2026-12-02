# Describe-then-Embed v1 —— Qwen3-VL-Embedding 描述式训练

> 目录：`scripts/train/v1/`（按版本分目录；环境文件跨版本共享于 `scripts/train/` 根，v2 时新建 `scripts/train/v2/`）
> 目标模型：`Qwen3-VL-Embedding-2B`（`model_type=qwen3_vl_emb`）
> 本目录自成一体：训练脚本、插件（Loss+Template+评估指标）、数据构建脚本、prompt、环境锁定文件。

---

## 1. 方法概述

Describe-then-Embed：让 embedding 模型先"描述"再"嵌入"。联合损失：

```
L = λ · L_gen + L_contra        （λ = DESC_EMBED_LAMBDA，默认 5）
```

- **L_gen（生成式损失）**：对监督 token（Query caption + Doc 疾病描述）做词表级交叉熵——把原始 lm_head 权重重新作用到最终层隐藏态 `Z = F.linear(H_sup, lm_head.weight)`。λ 乘在生成式项上（生成式学习需要比对比学习更大的有效学习率）。
- **L_contra（对比损失）**：复用 ms-swift `InfonceLoss`（非 batch 模式，每样本 1 正例 + K 个硬负例，τ=0.05）。embedding 取序列末尾 `GEN_EMB_NUM` 个连续 `<gen_emb>` token 位置最终隐藏态的**均值**（L2 归一化；`GEN_EMB_NUM=1` 即原单 token 协议）；`<gen_emb>` 的输入 embedding 初始化为 `<eos>` 的 embedding 行。
- 推理口径（方式 B）：先用训练侧指令生成描述，再把生成的描述文本编码为向量；直接用末 token 表征（方式 A）也兼容。

## 2. 目录内容

| 文件 | 说明 |
| --- | --- |
| `scripts/describe_then_embed_qwen3_vl_emb_2b.sh` | 训练入口（含全部环境变量注释；路径可用环境变量覆盖，默认相对脚本定位，可在任意目录执行） |
| `scripts/describe_then_embed_plugin.py` | **核心插件**：`DescribeThenEmbedLoss`（联合损失+GEN_LOSS_RATIO 调度+组件日志）、`DescribeThenEmbedTemplate`（追加 `<gen_emb>`、gen_labels、DOC_GEN_SUPERVISE 三态、collator）、`DescribeThenEmbedMetrics`（retrieval_top1/mrr 评估指标）。经 `--custom_register_path` 加载，**不改动 ms-swift 核心源码** |
| `prompts/query_instruction_prompt.json` | Query 侧指令（cfp_only / oct_only / cfp_oct_combined；≤3 分点约束，combined 两节 `CFP Features:` / `OCT Features:`） |
| `prompts/doc_instruction_prompt.json` | Doc 侧指令（`{DISEASE_NAME}` 占位符；`Diagnosis:` 前缀（含 no_abnormality 类）、≤5 分点约束，combined 两节格式） |
| `../requirements.txt` / `../environment.yml` | 环境锁定（python 3.10 / torch 2.14.1+cu130 / transformers 5.20.2 / peft 0.20.0 / deepspeed 0.19.9 / kernels 0.17.2；跨版本共享，位于 `scripts/train/` 根） |

## 3. 数据格式

`describe_then_embed_train.jsonl` 每行一个 (样本, 标签, 模态) 记录，覆盖三种图文检索任务（CFP→疾病 / OCT→疾病 / CFP+OCT→疾病）：

```json
{"messages": [{"role":"user","content":"CFP Image: <image>\nDescribe... in at most 3 bullet points..."},
              {"role":"assistant","content":"- <caption 分点，≤3 条>"}],
 "positive_messages": [[{"role":"user","content":"Diagnosis: Diabetic Retinopathy\nDescribe... in at most 5 bullet points..."},
                        {"role":"assistant","content":"- <字典描述按句分点，≤5 条>"}]],
 "negative_messages": [[...], ... 16 个],
 "images": ["/abs/path/fundus.jpg"]}
```

- CFP=1 图；OCT=n 张编号 B-scan（仅样本根目录的 `_NNN.jpg`，octa/ en-face 已排除）；combined=CFP 在前 + OCT B-scan，Query/Doc 均为 `"CFP Features:\n...\nOCT Features:\n..."` 两节分点格式；
- Query 侧 assistant = 合成 caption（≤3 分点）；Doc 侧 assistant = 描述字典 v1 按句拆分的 `- ` 分点（≤5 条）；
- 负例池 = 22 标签 − 样本 manifest GT − 该样本全部 caption 标签（医生标注排除，杜绝把真实标签推远），按相似度从高到低取前 K=16（`INFONCE_HARD_NEGATIVES` 可在训练时再截短）；
- 数据来源依赖项目内另一数据合成仓库（caption v2 + 描述字典 v1 + 质量评估分数 + 评测 manifest）及其构建脚本，私有数据不在本仓库；本目录只负责训练。

## 4. 训练配置项（环境变量）

| 变量 | 默认 | 含义 |
| --- | --- | --- |
| `CONTRASTIVE_LOSS` | infonce | 对比损失变体：`infonce`（单正例 softmax，1 正 + K 负）或 `cosent`（CoSENT 成对排序损失：组内 doc 标签 ∈ 样本医生 GT 即正例，支持多正例；**负例仅为数据集为该样本指定的负例，不从 batch 收集**；需数据含 `gt_labels` 字段——训练脚本已带 `--remove_unused_columns false`） |
| `COSENT_SCALE` | 20.0 | CoSENT 相似度缩放（cosine × scale 进 logsigmoid） |
| `COSENT_MAX_PAIRS` | 0 | CoSENT 每 anchor 的 (pos,neg) 配对数上限（0 = 完整笛卡尔积不设限） |
| `SUB_BATCH_BUCKETING` | on | Sub-batch 模态分桶（自 v2 移植）：按 C/O/B 分桶、切成连续同模态块并按 epoch 种子轮转——每个**微批为单模态**，免跨模态 padding（C 行不再 pad 到 combined/OCT 长度）；梯度累计窗口内模态混合不受影响 |
| `SUB_BATCH_SIZE` | 8 | C/O 模态每块的行数（须整除全局批 64） |
| `SUB_BATCH_SIZE_B` | 2 | **B（combined）模态每块行数**：combined 行 = CFP+全部 OCT B-scan、序列顶到 max_length，块过大即 OOM；默认 2 = 单微批一个 18 行组 |
| `SUB_BATCH_GLOBAL_BATCH` | 64 | 全局有效 batch（= NPROC × B × ACC，校验整除用） |
| `DESC_EMBED_LAMBDA` | 5 | 生成式项权重 λ（`L = λ·L_gen + L_contra`；两个目标的相对学习率） |
| `INFONCE_TEMPERATURE` | 0.05 | InfoNCE 温度 |
| `INFONCE_HARD_NEGATIVES` | 16 | 每样本参与对比的前 K 个负例（数据已按最难在前排序） |
| `INFONCE_USE_BATCH` | false | 不做 batch 内负例（负例已显式给定） |
| `DOC_GEN_SUPERVISE` | positive | Doc 侧生成监督范围：`all`（正+负例描述）/ `positive`（仅正例）/ `none`（仅 anchor caption） |
| `GEN_LOSS_RATIO` | 1.0 | L_gen 参与训练的步数比例（`0.2`=前 20% 步，之后纯对比） |
| `GEN_EMB_ATTN` | default | `<gen_emb>` 行注意力消融：`default` / `caption_only` / `image_only` |
| `GEN_EMB_NUM` | 1 | 序列末尾连续 `<gen_emb>` token 数；表征 = 这些位置最终隐藏态均值（L2）。`<gen_emb>` 输入 embedding 由 `<eos>` 初始化 |

关键 CLI：`--loss_type describe_then_embed --template describe_then_embed --new_special_tokens '<gen_emb>' --eval_metric describe_then_embed --remove_unused_columns false`（后者保证 `gt_labels` 列到达模板，CoSENT 必需、InfoNCE 兼容）。CoSENT 切换：`export CONTRASTIVE_LOSS=cosent` 后正常跑训练脚本。

## 5. 显存与 batch 实测（2×RTX 5880 48G，deepspeed zero2，bf16，max_length 8192，gradient checkpointing）

| per_device_batch | 结果 |
| --- | --- |
| 1 | ✅ 跑通（长样本 4–5 图峰值 ~22.8 GiB） |
| 2 | ❌ 长样本（4–5 图锚点）OOM 46.5 GiB（与 DOC_GEN_SUPERVISE 无关，瓶颈是长序列前向） |
| 4 / 8 | ❌ 普通样本即 OOM |
| 2 + sub-batch 分桶（B 块=2） | ❌ 仍 OOM：embedding 任务的 batch 计数单位是**样本**，1 样本 = collator 展开 18 行——B=2 即 36 行×8192 token，超单卡上限 |
| 1 + sub-batch 分桶 | ✅ 两卡跑通（ACC=32，有效 batch 64；微批 18 行单模态）——2026-12-02 实测 |

→ 2026-12-02 起训练脚本默认 **B=1**（与 v2 btoks 一致；微批一个 18 行组）+ sub-batch 分桶（C/O 块 8、B 块 2）+ `ACC` 从全局 64 推导；两卡 `B=1/ACC=32`、四卡 `B=1/ACC=16`。

## 6. 使用步骤

```bash
# 1) 环境（见 requirements.txt 头部注释；本仓库 pip install -e .）
conda create -n swift python=3.10 -y && conda activate swift
pip install -e <本仓库根目录>
pip install -r ../requirements.txt

# 2) 训练（GPU 卡号、模型/数据/插件路径可用环境变量覆盖；训练数据 JSONL 需自行按 §3 格式准备）
#    快速验证可加 --max_steps 10 小跑
bash scripts/describe_then_embed_qwen3_vl_emb_2b.sh          # 默认 NPROC=4, B=1, ACC=16, 有效 64
NPROC=2 CUDA_VISIBLE_DEVICES=1,2 bash scripts/describe_then_embed_qwen3_vl_emb_2b.sh   # 两卡：ACC 自动变 32，有效 batch 仍 64
```

训练产物：`output_dir` 下 5 个 checkpoint（`save_steps 0.2`），`logging.jsonl` 含总 loss、`loss_gen`、`loss_contrastive`、grad_norm、lr。
