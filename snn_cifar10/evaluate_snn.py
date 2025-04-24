import os
import time
import torch
import argparse
from data_loader import get_train_loader, get_test_loader
from utils import normalize_weights, encode_rate
from models.alexnet import AlexNet
from models.alexnet_snn import AlexNetSNN


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def main(args):
    device = get_device()
    print(f'Using device: {device}')

    # Data loaders
    train_loader = get_train_loader(args.batch_size)
    test_loader = get_test_loader(args.batch_size)

    # Load and eval ANN
    ann = AlexNet(num_classes=10).to(device)
    ann.load_state_dict(torch.load(args.ann_checkpoint, map_location=device))
    ann.eval()

    # Calibrate thresholds via weight normalization
    print('Calibrating SNN thresholds...')
    thresholds = normalize_weights(
        ann, train_loader,
        time_steps=args.time_steps,
        device=device,
        max_batches=args.calib_batches
    )
    print('Thresholds:', thresholds)

    # Instantiate SNN
    snn_model = AlexNetSNN(
        thresholds=thresholds,
        beta=args.beta,
        time_steps=args.time_steps
    ).to(device)

    # Transfer weights from ANN to SNN
    print('Transferring weights from ANN to SNN...')
    snn_state = snn_model.state_dict()
    ann_state = ann.state_dict()
    for name, param in ann_state.items():
        if name in snn_state and snn_state[name].shape == param.shape:
            snn_state[name] = param
    snn_model.load_state_dict(snn_state, strict=False)

    # Evaluation
    print(f'Evaluating SNN for {args.time_steps} timesteps...')
    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1,3,1,1)
    std = torch.tensor([0.2023, 0.1994, 0.2010], device=device).view(1,3,1,1)

    total, correct = 0, 0
    snn_model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            # Denormalize and clamp to [0,1]
            imgs_denorm = images * std + mean
            imgs_rescaled = torch.clamp(imgs_denorm, 0.0, 1.0)
            # Encode to spikes
            spike_train = encode_rate(imgs_rescaled, num_steps=args.time_steps, gain=args.gain)
            # Forward
            mem_out = snn_model(spike_train)
            # Sum membrane potentials over time
            scores = mem_out.sum(dim=0)
            # Accuracy
            _, preds = scores.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = 100 * correct / total if total>0 else 0
    print(f'Final SNN Accuracy: {acc:.2f}%')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate AlexNet→SNN on CIFAR-10')
    parser.add_argument('--ann_checkpoint', type=str, required=True,
                        help='Path to trained ANN checkpoint')
    parser.add_argument('--time_steps', type=int, default=20,
                        help='Simulation time steps (T) -- recommended >=20 for weight-norm conversion')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size for evaluation')
    parser.add_argument('--beta', type=float, default=0.95,
                        help='Leaky IF beta decay')
    parser.add_argument('--gain', type=float, default=1.0,
                        help='Rate encoding gain')
    parser.add_argument('--calib_batches', type=int, default=5,
                        help='Number of batches for threshold calibration')
    args = parser.parse_args()
    # Warn and enforce minimum steps for weight-normalization conversion
    if args.time_steps < 20:
        print('Warning: time_steps < 20 yields poor accuracy with weight-normalization conversion; setting to 20.')
        args.time_steps = 20
    main(args)
