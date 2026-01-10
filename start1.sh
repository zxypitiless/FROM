#!/bin/bash
# =========================================================
# 🧠 OccFace 自动断点续训脚本（增强版）
# 支持自动检测最新 checkpoint 并从断点继续训练
# =========================================================

CONFIG="experiments/CASIA-112x96-LMDB-Mask.yaml"
OUTPUT_DIR="output/train_checkpoints"

echo "=========================================="
echo " 🧠 OccFace 训练启动"
echo " 📄 配置文件: $CONFIG"
echo "=========================================="

# === 创建输出目录（如果不存在）===
mkdir -p "$OUTPUT_DIR"

# === 智能查找最新有效的 checkpoint 文件 ===
# 优先级：checkpoint.pth.tar > checkpoint_epoch_*.pth.tar（最新） > model_best.pth.tar

CHECKPOINT=""

# 1. 检查默认的 checkpoint.pth.tar
if [ -f "$OUTPUT_DIR/checkpoint.pth.tar" ]; then
    CHECKPOINT="$OUTPUT_DIR/checkpoint.pth.tar"
    echo "✅ 找到默认断点文件: $CHECKPOINT"
fi

# 2. 如果没有默认文件，查找最新的 epoch checkpoint
if [ -z "$CHECKPOINT" ]; then
    LATEST_EPOCH_CKPT=$(find "$OUTPUT_DIR" -type f -name "checkpoint_epoch_*.pth.tar" 2>/dev/null | sort -V | tail -n 1)
    if [ -n "$LATEST_EPOCH_CKPT" ]; then
        CHECKPOINT="$LATEST_EPOCH_CKPT"
        echo "✅ 找到最新 epoch 断点文件: $CHECKPOINT"
    fi
fi

# 3. 如果还没有，尝试使用最佳模型
if [ -z "$CHECKPOINT" ]; then
    if [ -f "$OUTPUT_DIR/model_best.pth.tar" ]; then
        CHECKPOINT="$OUTPUT_DIR/model_best.pth.tar"
        echo "⚠️  仅找到最佳模型文件，将从该点继续训练"
    fi
fi

# === 根据是否找到 checkpoint 决定训练模式 ===
COMMON_ARGS=(
    --cfg "$CONFIG"
    --model 'LResNet50E_IR_FPN'
    --batch_size 64
    --gpus '0'
    --lr 0.01
    --weight_pred 1
    --optim 'sgd'
    --ratio 3
    --pattern 1
    --debug 0
)

if [ -n "$CHECKPOINT" ]; then
    # === 断点续训模式 ===
    echo "------------------------------------------"
    echo " 🚀 继续训练模式"
    echo " 📂 断点文件: $CHECKPOINT"
    echo " ⏰ 启动时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "------------------------------------------"
    
    python -u train.py \
        "${COMMON_ARGS[@]}" \
        --resume \
        --resume_path "$CHECKPOINT" \
        --pretrained 'No'
else
    # === 全新训练模式 ===
    echo "------------------------------------------"
    echo " ⚠️  未检测到断点文件"
    echo " 🆕 开始新的训练..."
    echo " ⏰ 启动时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "------------------------------------------"
    
    python -u train.py \
        "${COMMON_ARGS[@]}"
fi

# === 训练结束处理 ===
EXIT_CODE=$?

echo ""
echo "=========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo " ✅ 训练完成"
    echo " 📊 结果保存在: $OUTPUT_DIR"
else
    echo " ❌ 训练异常退出 (退出码: $EXIT_CODE)"
    echo " 💡 提示: 重新运行此脚本可从断点继续"
fi
echo " ⏰ 结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="

exit $EXIT_CODE