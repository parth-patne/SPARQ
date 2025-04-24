import torch
import argparse
import os
from config import config
from models.alexnet_qcfs import AlexNetQCFS
from models.quantized_dynamic_snn import QuantizedDynamicSNN

def convert_snn(ann_checkpoint, output_path, time_steps, beta, device):
    # Load trained QCFS-ANN
    ann = AlexNetQCFS(num_classes=config['num_classes'])
    state = torch.load(ann_checkpoint, map_location=device)
    ann.load_state_dict(state)
    ann.eval()

    # Instantiate Quantized Dynamic SNN
    snn_model = QuantizedDynamicSNN(
        num_classes=config['num_classes'],
        time_steps=time_steps,
        beta=beta
    )
    snn_model.to(device)
    snn_model.eval()

    # Copy matching parameters from ANN to SNN
    ann_dict = ann.state_dict()
    snn_dict = snn_model.state_dict()
    mapping = {
        # features1: conv and QCFS lambda
        'features1.0.weight': 'features.0.weight',
        'features1.0.bias':   'features.0.bias',
        'features1.1.lambda_param': 'features.2.lambda_param',
        # features2: conv and QCFS lambda
        'features2.0.weight': 'features.4.weight',
        'features2.0.bias':   'features.4.bias',
        'features2.1.lambda_param': 'features.6.lambda_param'
    }
    for snn_key, ann_key in mapping.items():
        if ann_key in ann_dict and snn_key in snn_dict:
            snn_dict[snn_key] = ann_dict[ann_key].clone()
    snn_model.load_state_dict(snn_dict, strict=False)

    # Save SNN weights
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(snn_model.state_dict(), output_path)
    print(f"Converted SNN saved to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser("Convert QCFS-ANN to Quantized Dynamic SNN checkpoint")
    parser.add_argument('--ann',      type=str, required=True,
                        help='Path to QCFS-trained ANN checkpoint')
    parser.add_argument('--output',   type=str, required=True,
                        help='Output path for SNN checkpoint')
    parser.add_argument('--time_steps', type=int, default=config.get('num_steps', 20),
                        help='Number of steps for SNN simulation')
    parser.add_argument('--beta',       type=float, default=config.get('beta', 0.95),
                        help='Decay rate for LIF neurons')
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    convert_snn(args.ann, args.output, args.time_steps, args.beta, device)
