#!/bin/bash

# Create directories
mkdir -p results/logs
mkdir -p results/plots

# Train standard LeNet
echo "Training standard LeNet..."
python train.py --model standard_lenet --epochs 30 --batch_size 128 --lr 0.001 --output_model results/standard_lenet.pth

# Train dynamic LeNet with RL agent
echo "Training dynamic LeNet with RL agent..."
python train.py --model branchy_lenet --epochs 30 --batch_size 128 --lr 0.001 --output_model results/branchy_lenet.pth --agent_path results/q_agent.pth

# Train quantized SNN LeNet with QAT
echo "Training quantized SNN LeNet with QAT..."
python train.py --model branchy_quantized_snn --epochs 30 --batch_size 128 --lr 0.0005 --output_model results/branchy_quantized_snn.pth --time_window 25 --beta 0.9 --qat --agent_path results/q_agent.pth

echo "Training complete! Models saved in results/ directory."