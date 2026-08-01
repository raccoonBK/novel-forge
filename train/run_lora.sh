#!/usr/bin/env bash
# 在腾讯云 GPU 实例上一键 LoRA 微调（Qwen2.5-7B）
# 前置：已跑完 python -m train.build_dataset，生成 train/style_pairs.json
# 推荐机型：GN7.2XLARGE32（T4 16G，约 ¥8/小时）或 PNV4（A10 24G，约 ¥12/小时）
# 3000 条样本 3 epoch，T4 约 4-6 小时，A10 约 2-3 小时。用完立刻销毁实例。
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
LF_DIR="${LF_DIR:-$HOME/LLaMA-Factory}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
OUT_DIR="${OUT_DIR:-$HERE/output/qwen25-7b-style-lora}"

echo "==> 1/4 安装 LLaMA-Factory"
if [ ! -d "$LF_DIR" ]; then
  git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git "$LF_DIR"
fi
cd "$LF_DIR"
pip install -q -e ".[torch,metrics,bitsandbytes]"
pip install -q modelscope   # 国内下载模型更快

echo "==> 2/4 注册数据集"
mkdir -p "$LF_DIR/data"
cp "$HERE/style_pairs.json" "$LF_DIR/data/style_pairs.json"
python - <<PY
import json, pathlib
p = pathlib.Path("$LF_DIR/data/dataset_info.json")
info = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
info["style_pairs"] = {
    "file_name": "style_pairs.json",
    "columns": {"prompt": "instruction", "query": "input", "response": "output"},
}
p.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
print("dataset_info.json 已更新")
PY

echo "==> 3/4 开始 QLoRA 微调"
export USE_MODELSCOPE_HUB=1
llamafactory-cli train \
  --stage sft \
  --do_train true \
  --model_name_or_path "$BASE_MODEL" \
  --dataset style_pairs \
  --template qwen \
  --finetuning_type lora \
  --lora_target all \
  --lora_rank 64 \
  --lora_alpha 128 \
  --lora_dropout 0.05 \
  --quantization_bit 4 \
  --output_dir "$OUT_DIR" \
  --overwrite_cache true \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --lr_scheduler_type cosine \
  --learning_rate 1e-4 \
  --num_train_epochs 3 \
  --cutoff_len 2048 \
  --logging_steps 10 \
  --save_steps 200 \
  --warmup_ratio 0.05 \
  --bf16 true \
  --plot_loss true

echo "==> 4/4 完成"
echo "LoRA 权重: $OUT_DIR"
echo
echo "下一步（在同一台 GPU 机器上起推理服务）："
echo "  llamafactory-cli api --model_name_or_path $BASE_MODEL \\"
echo "    --adapter_name_or_path $OUT_DIR --template qwen --infer_backend vllm"
echo
echo "然后在应用服务器的 .env 里打开："
echo "  LOCAL_MODEL_ENABLED=true"
echo "  LOCAL_MODEL_URL=http://<GPU机器内网IP>:8000/v1"
echo
echo "⚠️ 训练完把 LoRA 权重下载到本地保存，然后立刻销毁 GPU 实例停止计费。"
