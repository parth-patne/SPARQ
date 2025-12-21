#!/bin/bash

# Run evaluation for all models
echo "Running evaluation for all models..."

# Standard LeNet
echo "Evaluating standard LeNet..."
python evaluate.py --model standard_lenet --model_path results/standard_lenet.pth

# Dynamic LeNet
echo "Evaluating dynamic LeNet..."
python evaluate.py --model dynamic_lenet --model_path results/branchy_lenet.pth --agent_path results/q_agent.pth

# Branchy Quantized SNN
echo "Evaluating branchy quantized SNN..."
python evaluate.py --model branchy_quantized_snn --model_path results/branchy_quantized_snn_int8.pth --agent_path results/q_agent.pth

# Generate visualizations
echo "Generating visualizations..."
python visualize.py

echo "Evaluation complete! Results saved in results/logs/ and plots in results/plots/"