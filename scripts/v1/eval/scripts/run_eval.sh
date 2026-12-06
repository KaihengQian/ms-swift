BUNDLE_DEFAULT="/home/qkh/FunEmbed/20261108_model_eval/funembed_eval_linyan_20261109_v3_2"
MODEL_DEFAULT="/home/qkh/models/Qwen--Qwen3-VL-Embedding-2B"
ADAPTER_DEFAULT="/home/qkh/FunEmbed/20261027_model_train/v1/models/default/v1-20261112-184439"
WORK_DIR_DEFAULT="/home/qkh/FunEmbed/20261108_model_eval/v1"
SPLITS_DEFAULT="internal_test external_test"
GPU_DEFAULT="0,1"
BATCH_DEFAULT=8
GEN_EMB_NUM_DEFAULT=1
MAX_NEW_TOKENS=256
GENERATION_TEMPERATURE=0
TRAIN_PLUGIN="${TRAIN_PLUGIN:-${SCRIPT_DIR}/../../train/scripts/describe_then_embed_plugin.py}"

usage() {
  cat <<'USAGE'
用法: run_eval.sh [--bundle DIR] [--adapter DIR] [--splits "internal_test external_test"]
                  [--gpu "3,2"] [--batch 8] [--model DIR] [--work-dir DIR] [--run-name NAME]
                  [--mode {dte,baseline-native,baseline-untrained,baseline-ume,baseline-embedrl,baseline-rime}] [--prompt-version {legacy,new}] [--cpu] [--smoke]
  --bundle    私有输入包目录（含 manifest/classes/texts/bundle.json）
  --adapter   单 checkpoint 目录 或 含 checkpoint-* 的实验目录（基线模式可省略）
  --mode      dte（默认，训练模型两步表征）/ baseline-native（基线A：模态声明+标签行、last-token）/
              baseline-untrained（基线B：新版指令两步管线、无 adapter）
              baseline-ume（基线C：UME-R1 gen 模式 1024）/ baseline-embedrl（基线E：Embed-RL 单前向）
              baseline-rime（基线D：RIME gen 模式 1024）
  --prompt-version  legacy（默认，旧版 Describe 指令——v0/v1/cap 等旧模型）/ new（2026-12-01 后新模板）
  --cpu       CPU 执行（device=cpu, fp32 语义 bf16 载入）
USAGE
}

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"  # ms-swift 仓库根（framework_path 用）
ENCODER="$SCRIPT_DIR/describe_then_embed_encoder.py"

BUNDLE="$BUNDLE_DEFAULT"; ADAPTER="$ADAPTER_DEFAULT"; MODEL="$MODEL_DEFAULT"
SPLITS="$SPLITS_DEFAULT"; GPU="$GPU_DEFAULT"; BATCH="$BATCH_DEFAULT"
WORK_DIR="$WORK_DIR_DEFAULT"; RUN_NAME=""; SMOKE=""
MODE="dte"; PROMPT_VERSION="legacy"; USE_CPU=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bundle)   BUNDLE="$2"; shift 2 ;;
    --adapter)  ADAPTER="$2"; shift 2 ;;
    --splits)   SPLITS="$2"; shift 2 ;;
    --gpu)      GPU="$2"; shift 2 ;;
    --batch)    BATCH="$2"; shift 2 ;;
    --model)    MODEL="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --mode)     MODE="$2"; shift 2 ;;
    --prompt-version) PROMPT_VERSION="$2"; shift 2 ;;
    --cpu)      USE_CPU="1"; shift ;;
    --smoke)    SMOKE="--smoke"; shift ;;
    *) usage >&2; echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
[ -z "$BUNDLE" ] && { usage >&2; exit 2; }
if [[ "$MODE" == baseline-* ]]; then
  ADAPTER=""; CKPTS=("")
else
  [ -z "$ADAPTER" ] && { echo "缺少 --adapter" >&2; exit 2; }
  ADAPTER="$(cd "$ADAPTER" && pwd)"
fi
command -v funembed-eval >/dev/null || { echo "未找到 funembed-eval（funeval 环境安装）" >&2; exit 2; }

read -r -a SPLIT_ARR <<< "$SPLITS"
read -r -a GPU_ARR <<< "$(echo "$GPU" | tr ',' ' ')"   # "0,1" → (0 1)
export GEN_EMB_NUM="$GEN_EMB_NUM_DEFAULT"

# ---------- checkpoint 收集（单 ckpt 或实验目录全部；基线模式跳过） ----------
if [[ "$MODE" == baseline-* ]]; then
  CKPTS=("")
elif compgen -G "$ADAPTER/checkpoint-*" >/dev/null; then
  CKPTS=()
  for d in "$ADAPTER"/checkpoint-*; do
    [ -f "$d/adapter_config.json" ] && CKPTS+=("$d")
  done
  [ ${#CKPTS[@]} -eq 0 ] && { echo "$ADAPTER 下无有效 checkpoint-*" >&2; exit 2; }
  IFS=$'\n' CKPTS=($(sort -t- -k2 -n <<< "${CKPTS[*]}")); unset IFS
else
  [ -f "$ADAPTER/adapter_config.json" ] || { echo "$ADAPTER 既不是有效 checkpoint（缺 adapter_config.json），也不是含 checkpoint-* 的实验目录" >&2; exit 2; }
  CKPTS=("$ADAPTER")
fi

# ---------- 单次评测（一个 split × 一个 checkpoint / 基线） ----------
run_one() {  # $1=split $2=gpu $3=checkpoint(""=基线)
  local SPLIT="$1" GPU="$2" ADPT="$3"
  local CKPT_REL="${ADPT#*models/}"
  local MODE_DIR RUN_PREFIX
  case "$MODE" in
    dte)                 MODE_DIR=""; RUN_PREFIX="dte" ;;
    baseline-native)     MODE_DIR="baseline/native"; RUN_PREFIX="nat" ;;
    baseline-untrained)  MODE_DIR="baseline/untrained_v1"; RUN_PREFIX="unv1" ;;
    baseline-ume)        MODE_DIR="baseline/ume_r1"; RUN_PREFIX="ume" ;;
    baseline-rime)       MODE_DIR="baseline/rime"; RUN_PREFIX="rime" ;;
    baseline-embedrl)    MODE_DIR="baseline/embed_rl"; RUN_PREFIX="erl" ;;
    *) echo "unknown mode $MODE" >&2; return 1 ;;
  esac
  local RUN="${RUN_NAME:-${RUN_PREFIX}_${SPLIT%_test}}"
  local RUN_DIR="$WORK_DIR/runs/$MODE_DIR/$CKPT_REL/$RUN"
  local CONFIG="$RUN_DIR/config.json"

  if [ -e "$RUN_DIR/results" ]; then
    echo "[skip] $RUN_DIR/results 已存在"; return 0
  fi

  # 1) init-lab（within_split: 候选库=query 同测试集；protocol_id 自动带 _within_split）
  local INIT_ARGS=()
  [[ -n "$ADPT" ]] && INIT_ARGS+=(--adapter "$ADPT")
  funembed-eval init-lab --bundle "$BUNDLE" \
    --model "$MODEL" "${INIT_ARGS[@]}" \
    --framework-path "$REPO_ROOT" \
    --model-type qwen3_vl_emb --representation describe_then_embed_two_step \
    --run-dir "$RUN_DIR" --config "$CONFIG" \
    --case-directions C-C O-O B-B O-C C-O --text-modalities C O B \
    --query-split "$SPLIT" --case-protocol within_split --batch-size "$BATCH" $SMOKE

  # 2) patch：encoder 段为 plugin（按模式选择）；dte/untrained 开启描述文本导出
  local PLUGIN="$ENCODER"
  case "$MODE" in
    baseline-native)    PLUGIN="$SCRIPT_DIR/baseline_native_encoder.py" ;;
    baseline-ume)       PLUGIN="$SCRIPT_DIR/ume_r1_encoder.py" ;;
    baseline-rime)      PLUGIN="$SCRIPT_DIR/rime_encoder.py" ;;
    baseline-embedrl)   PLUGIN="$SCRIPT_DIR/embed_rl_encoder.py" ;;
  esac
  DTE_PROMPT_VERSION="$PROMPT_VERSION" python3 - "$CONFIG" "$PLUGIN" "$RUN_DIR" "$MODE" <<'PYEOF'
import json, os, sys
cfg_path, plugin, run_dir, mode = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
c = json.load(open(cfg_path, encoding='utf-8'))
e = c['encoder']
e['backend'] = 'plugin'
e['plugin'] = plugin
e['representation'] = 'baseline_native' if mode == 'baseline-native' else 'describe_then_embed_two_step'
if mode == 'baseline-native':
    e['representation_protocol'] = ('baseline native: query = modality declaration line only, '
                                    'doc = disease label line only, system = qwen default; '
                                    'last-valid-input-token final hidden state, L2; no generation')
else:
    pv = os.environ.get('DTE_PROMPT_VERSION', 'legacy')
    e['representation_protocol'] = ('describe_then_embed_two_step(aligned): generate(qwen default '
                                    'system + training-side user construction '
                                    f'[prompt_version={pv}], greedy, max_new_tokens=256) then '
                                    'embed via training-shaped sequence (system + instruction '
                                    'user + generated assistant + trailing GEN_EMB_NUM <gen_emb>, '
                                    'mean-pool, L2)')
    e['save_descriptions'] = True
    e['descriptions_dir'] = run_dir + '/descriptions'
    c['descriptions_dir'] = run_dir + '/descriptions'
if mode == 'baseline-untrained':
    e.pop('adapter', None)
json.dump(c, open(cfg_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
print('   encoder patched ->', plugin)
PYEOF

  # 3) check → encode → evaluate → audit
  funembed-eval check --config "$CONFIG" --files --environment
  local RUN_CMD="funembed-eval encode --config $CONFIG"
  if [[ -n "$USE_CPU" ]]; then
    DTE_PROMPT_VERSION="$PROMPT_VERSION" DTE_BASELINE_UNTRAINED=$([[ "$MODE" == baseline-untrained ]] && echo 1 || echo 0)       python3 -c "import json,sys; c=json.load(open('$CONFIG')); c['encoder']['device']='cpu'; json.dump(c,open('$CONFIG','w'),ensure_ascii=False,indent=2)"
    $RUN_CMD
  else
    CUDA_VISIBLE_DEVICES="$GPU" DTE_PROMPT_VERSION="$PROMPT_VERSION" DTE_BASELINE_UNTRAINED=$([[ "$MODE" == baseline-untrained ]] && echo 1 || echo 0) $RUN_CMD
  fi
  funembed-eval evaluate --config "$CONFIG"
  funembed-eval audit-results --output "$RUN_DIR/results"
  echo "   results : $RUN_DIR/results/"
}

# ---------- 调度：splits 数 ≤ gpus 数时按划分并行，否则串行 ----------
# 每个划分一个后台子进程（该划分的全部 checkpoint 在卡内串行）
PIDS=(); NAMES=()
if [ "${#SPLIT_ARR[@]}" -ge 1 ] && [ "${#GPU_ARR[@]}" -ge "${#SPLIT_ARR[@]}" ] && [ "${#SPLIT_ARR[@]}" -gt 1 ]; then
  for i in "${!SPLIT_ARR[@]}"; do
    SPLIT="${SPLIT_ARR[$i]}"
    FIRST_GPU=""
    [ ${#GPU_ARR[@]} -gt 0 ] && FIRST_GPU="${GPU_ARR[$(( i % ${#GPU_ARR[@]} ))]}"
    (
      for ADPT in "${CKPTS[@]}"; do
        run_one "$SPLIT" "$FIRST_GPU" "$ADPT" || { echo "[fail] $ADPT $SPLIT" >&2; continue; }
      done
    ) &
    PIDS+=($!); NAMES+=("$SPLIT@gpu$FIRST_GPU")
  done
  FAIL=0
  for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done
  [ "$FAIL" -ne 0 ] && exit 1
else
  gi=0
  for SPLIT in "${SPLIT_ARR[@]}"; do
    for ADPT in "${CKPTS[@]}"; do
      GPU_NOW=""
      [ ${#GPU_ARR[@]} -gt 0 ] && GPU_NOW="${GPU_ARR[$(( gi % ${#GPU_ARR[@]} ))]}"
      run_one "$SPLIT" "$GPU_NOW" "$ADPT"
      gi=$(( gi + 1 ))
    done
  done
fi

# ---------- 汇总表（modal 协议，全部 checkpoint × 全部划分） ----------
echo "== 汇总（modal，ndcg@5 / recall@5 / hit@1）=="
python3 - "$WORK_DIR" "$MODE" "${CKPTS[@]}" <<'PYEOF'
import csv, sys
from pathlib import Path
work, mode, ckpts = sys.argv[1], sys.argv[2], sys.argv[3:]
splits = ['internal_test', 'external_test']
tasks = ['C_C', 'O_O', 'B_B', 'O_C', 'C_O']
prefix = {'dte': 'dte', 'baseline-native': 'nat', 'baseline-untrained': 'unv1', 'baseline-ume': 'ume', 'baseline-embedrl': 'erl', 'baseline-rime': 'rime'}[mode]
mode_dir = {'dte': '', 'baseline-native': 'baseline/native', 'baseline-untrained': 'baseline/untrained_v1', 'baseline-ume': 'baseline/ume_r1', 'baseline-embedrl': 'baseline/embed_rl', 'baseline-rime': 'baseline/rime'}[mode]
print(f"{'checkpoint':<15}{'split':<15}{'task':<7}{'ndcg@5':>9}{'recall@5':>10}{'hit@1':>8}")
for adpt in ckpts:
    rel = adpt.split('models/', 1)[1] if 'models/' in adpt else adpt
    for split in splits:
        run = prefix + '_' + split.replace('_test', '')
        p = Path(work) / 'runs' / mode_dir / rel / run / 'results' / 'results_long.csv'
        d = {}
        if p.is_file():
            for r in csv.DictReader(open(p)):
                if r['label_protocol'] == 'modal' and r['metric'] in ('ndcg@5', 'recall@5', 'hit@1'):
                    d[(r['task'], r['metric'])] = float(r['value'])
        if not d:
            print(f"{Path(adpt).name:<15}{split:<15}（无结果）")
            continue
        for task in tasks:
            if not any(k[0] == task for k in d):
                continue
            print(f"{Path(adpt).name:<15}{split:<15}{task:<7}"
                  f"{d.get((task, 'ndcg@5'), float('nan')):>9.4f}"
                  f"{d.get((task, 'recall@5'), float('nan')):>10.4f}"
                  f"{d.get((task, 'hit@1'), float('nan')):>8.4f}")
PYEOF
echo "== done =="
