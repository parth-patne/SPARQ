import argparse
import os
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
import pandas as pd
from tqdm import tqdm

from config import config
from data_loader import get_data_loaders
from utils import encode_rate
from models.branchy_models import BranchyAlexNet
from models.rl_environment import QLearningAgent
from spikingjelly.activation_based.ann2snn import Converter


def main():
    parser = argparse.ArgumentParser(description="Evaluate Dynamic SNN via SpikingJelly Converter")
    parser.add_argument('--ann_checkpoint', type=str, required=True, help='Branchy ANN checkpoint path')
    parser.add_argument('--agent_path', type=str, default=None, help='RL agent Q-table path')
    parser.add_argument('--use_rl', action='store_true', help='Enable RL early exits')
    parser.add_argument('--batch_size', type=int, default=config['test_batch_size'], help='Test batch size')
    parser.add_argument('--num_steps', type=int, default=config['num_steps'], help='Time steps for SNN')
    parser.add_argument('--calib_batch_size', type=int, default=128, help='Calibration batch size')
    parser.add_argument('--mode', type=str, default='99.9%', help='Calibration mode for Converter')
    parser.add_argument('--momentum', type=float, default=1.0, help='Calibration momentum')
    parser.add_argument('--results_dir', type=str, default='results/logs', help='Directory for CSV')
    parser.add_argument('--model_name', type=str, default='branchy_snn_converter', help='Prefix for CSV filename')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Data loader
    _, _, test_loader, _ = get_data_loaders(augment=False)

    # Load ANN
    ann = BranchyAlexNet(num_classes=config['num_classes'])
    ann.load_state_dict(torch.load(args.ann_checkpoint, map_location=device))
    # Load RL agent and set thresholds for inference
    if args.use_rl and args.agent_path:
        agent = QLearningAgent(n_exits=2)
        agent.load(args.agent_path)
        thresholds = agent.get_confidence_thresholds()
    else:
        agent = None
        thresholds = None
    ann.prepare_for_inference(confidence_thresholds=thresholds)
    ann.eval()

    # Calibration loader
    calib_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))
    ])
    calib_dataset = torchvision.datasets.CIFAR10(
        root=config['data_dir'], train=True, download=True, transform=calib_transform)
    calib_loader = DataLoader(calib_dataset, batch_size=args.calib_batch_size, shuffle=False, num_workers=4)

    # Convert to SNN via SpikingJelly
    converter = Converter(
        dataloader=calib_loader, device=device,
        mode=args.mode, momentum=args.momentum, fuse_flag=True)
    snn_model = converter(ann)
    snn_model.to(device).eval()

    total, correct = 0, 0
    exit_counts = {1:0, 2:0, 3:0}

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Eval'):
            images, labels = images.to(device), labels.to(device)
            spike_inputs = encode_rate(images, num_steps=args.num_steps, gain=1.0)
            # Reset SNN states
            for m in snn_model.modules():
                if hasattr(m, 'reset'): m.reset()
            B = images.size(0)
            final_outputs = torch.zeros(B, config['num_classes'], device=device)
            exit_points = torch.zeros(B, dtype=torch.long, device=device)
            done = torch.zeros(B, dtype=torch.bool, device=device)

            for t in range(args.num_steps):
                frame = spike_inputs[t]
                outs, exits = snn_model(frame)
                # Assign outputs for new exits
                new_exit = (~done) & (exits != 3)
                final_outputs[new_exit] = outs[new_exit]
                exit_points[new_exit] = exits[new_exit]
                done |= new_exit
                if done.all(): break
            # Final exit for remaining
            rem = ~done
            if rem.any():
                final_outputs[rem] = outs[rem]
                exit_points[rem] = 3

            preds = final_outputs.argmax(dim=1)
            correct += preds.eq(labels).sum().item()
            total += B
            for e in exit_points.cpu().tolist():
                exit_counts[e] = exit_counts.get(e, 0) + 1

    accuracy = 100.0 * correct / total if total>0 else 0
    os.makedirs(args.results_dir, exist_ok=True)
    df = pd.DataFrame([{  
        'model_name': args.model_name,
        'ann_checkpoint': args.ann_checkpoint,
        'agent': args.agent_path or 'None',
        'use_rl': args.use_rl,
        'batch_size': args.batch_size,
        'num_steps': args.num_steps,
        'calib_batch_size': args.calib_batch_size,
        'mode': args.mode,
        'momentum': args.momentum,
        'accuracy': accuracy,
        'exit1_pct': exit_counts[1]/total,
        'exit2_pct': exit_counts[2]/total,
        'exit3_pct': exit_counts[3]/total
    }])
    csv_path = os.path.join(args.results_dir, f"{args.model_name}_eval.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved evaluation results to {csv_path}")


if __name__ == '__main__':
    main()
