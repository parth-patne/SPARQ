#!/bin/bash

# Training script for 5-Layer MLP models on MNIST

echo "Training 5-Layer MLP models on MNIST dataset..."

# Set PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Standard MLP
echo "Training Standard MLP..."
python train.py --model mlp --epochs 20 --lr 0.001

# SNN MLP
echo "Training SNN MLP..."
python train.py --model snn_mlp --epochs 20 --lr 0.001 --time_steps 32

# Branchy MLP
echo "Training Branchy MLP..."
python train.py --model branchy_mlp --epochs 20 --lr 0.001

# Quantized SNN MLP
echo "Training Quantized SNN MLP..."
python train.py --model quantized_snn_mlp --epochs 20 --lr 0.001 --time_steps 32

echo "All models trained successfully!" 