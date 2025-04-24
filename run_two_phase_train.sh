#!/usr/bin/env bash
# Two-phase FP32 pretrain then QAT finetune for BranchyQuantizedSNN

# Phase 1: FP32 pre-training with RL
python3 train.py \
  --model branchy_quantized_snn \
  --use_rl \
  --agent_output results/rl_agent.pkl \
  --output_model branchy_quantized_snn_fp32_rl.pth \
  --epochs 10 \
  --lr 0.005

# Phase 2: QAT fine-tuning with RL
python3 train.py \
  --model branchy_quantized_snn \
  --qat \
  --use_rl \
  --agent_output results/rl_agent.pkl \
  --output_model branchy_quantized_snn_int8_rl.pth \
  --epochs 10 \
  --lr 5e-6
