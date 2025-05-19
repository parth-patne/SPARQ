#!/bin/bash
# Run all AlexNet/SNN/QDSNN experiments and evaluations
set -e

# 1. Standard AlexNet (ANN)
echo "==== Training Standard AlexNet (ANN) ===="
python train.py --model standard_alexnet --epochs 50 --batch_size 128 --lr 0.001 --output_model results/standard_alexnet.pth

echo "==== Evaluating Standard AlexNet (ANN) ===="
python evaluate.py --model standard_alexnet --model_path results/standard_alexnet.pth --batch_size 128

# 2. Dynamic/Branchy AlexNet
echo "==== Training Dynamic/Branchy AlexNet ===="
python train.py --model branchy_alexnet --epochs 50 --batch_size 128 --lr 0.001 --output_model results/branchy_alexnet.pth --use_rl --agent_output results/rl_agent_branchy.pkl

echo "==== Evaluating Dynamic/Branchy AlexNet ===="
python evaluate.py --model dynamic_alexnet --model_path results/branchy_alexnet.pth --agent_path results/rl_agent_branchy.pkl --batch_size 128 --confidence_thresholds 0.25 0.4

# 3. SNN AlexNet
echo "==== Training SNN AlexNet ===="
python train_fp32_snn_alexnet.py --epochs 50 --batch_size 128 --lr 0.001 --output_model results/snn_alexnet.pth

echo "==== Converting and Evaluating SNN AlexNet with SpikingJelly ===="
python convert_with_spikingjelly.py \
  --ann_checkpoint results/standard_alexnet.pth \
  --time_steps 32 \
  --batch_size 128 \
  --mode 99.9% \
  --momentum 1.0

# 4. Quantized Dynamic SNN AlexNet (QDSNN)
echo "==== Training Quantized Dynamic SNN AlexNet (QDSNN) ===="
python train.py --model branchy_quantized_snn --epochs 50 --batch_size 128 --lr 0.00005 --qat --output_model results/branchy_quantized_snn_qat.pth --use_rl --agent_output results/rl_agent_qat.pkl --mixup_alpha 0.0 --rl_confidence_bins 10

echo "==== Evaluating Quantized Dynamic SNN AlexNet (QDSNN) ===="
python evaluate.py --model branchy_quantized_snn --model_path results/branchy_quantized_snn_qat.pth --agent_path results/rl_agent_qat.pkl --batch_size 128 --confidence_thresholds 0.25 0.4

# 5. Quantized SNN AlexNet (QSNN)
echo "==== Training Quantized SNN AlexNet (QSNN) ===="
python train_quantized_snn_alexnet.py

echo "==== Evaluating Quantized SNN AlexNet (QSNN) ===="
python evaluate_quantized_snn.py --model_path quantized_snn_alexnet_qat.pth --batch_size 128

# 6. Aggregate and Visualize Results
echo "==== Aggregating and Visualizing Results ===="
python visualize.py

echo "==== All experiments complete! ===="
