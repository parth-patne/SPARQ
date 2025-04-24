# AlexNet → SNN Conversion for CIFAR-10

This project provides a simple pipeline to:

1. Train a standard AlexNet on CIFAR-10.
2. Convert the trained ANN to a Spiking Neural Network (SNN) via layer-wise weight normalization.
3. Evaluate the SNN on CIFAR-10.

## Setup

```bash
pip install -r requirements.txt
```

## Train the ANN

```bash
python train_ann.py \
  --epochs 50 \
  --batch_size 128 \
  --lr 1e-3 \
  --save_path checkpoints/ann.pth
```

## Convert & Evaluate SNN

```bash
python evaluate_snn.py \
  --ann_checkpoint checkpoints/ann.pth \
  --time_steps 4 \
  --batch_size 128 \
  --beta 0.95 \
  --gain 1.0
```
