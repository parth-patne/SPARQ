import torch
import argparse
import torchvision
from torchvision import transforms
from config import config
from models.alexnet import AlexNet
from models.alexnet_qcfs import AlexNetQCFS
from spikingjelly.activation_based.ann2snn import Converter
from spikingjelly.activation_based.ann2snn.modules import VoltageScaler


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def main(args):
    device = get_device()
    print(f"Using device: {device}")

    # Load trained ANN or QCFS model
    if args.model_type == 'ann':
        model_cls = AlexNet
    else:
        model_cls = AlexNetQCFS
    ann = model_cls(num_classes=args.num_classes).to(device)
    ann.load_state_dict(torch.load(args.ann_checkpoint, map_location=device))
    ann.eval()

    # Convert ANN to SNN via SpikingJelly
    print('Converting ANN to SNN with SpikingJelly Converter...')
    calib_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    calib_dataset = torchvision.datasets.CIFAR10(
        root=config['data_dir'], train=True, download=True, transform=calib_transform)
    calib_loader = torch.utils.data.DataLoader(
        calib_dataset, batch_size=args.calib_batch_size, shuffle=False, num_workers=4)
    converter = Converter(
        dataloader=calib_loader,
        device=device,
        mode=args.mode,
        momentum=args.momentum,
        fuse_flag=True
    )
    snn_model = converter(ann).to(device)
    snn_model.eval()

    # Debug: print threshold scales
    print("Threshold scales for each VoltageScaler:")
    for name, module in snn_model.named_modules():
        if isinstance(module, VoltageScaler):
            print(f"{name}: {module.scale.item():.4f}")

    # Save converted SNN if requested
    if args.save_snn:
        torch.save(snn_model.state_dict(), args.save_snn)
        print(f"SNN state_dict saved to {args.save_snn}")

    # Evaluate SNN
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    test_dataset = torchvision.datasets.CIFAR10(
        root=config['data_dir'], train=False, download=True, transform=test_transform)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=4, pin_memory=True)
    total, correct = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            # Reset SNN internal state
            for m in snn_model.modules():
                if hasattr(m, 'reset'):
                    m.reset()
            # Run time-loop
            mem_list = []
            for t in range(args.time_steps):
                mem_list.append(snn_model(images))
            out = torch.stack(mem_list, dim=0)
            scores = out.sum(dim=0)
            preds = scores.argmax(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

    acc = 100.0 * correct / total if total > 0 else 0
    print(f"SpikingJelly SNN Accuracy: {acc:.2f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Convert AlexNet to SNN and evaluate using SpikingJelly')
    parser.add_argument(
        '--ann_checkpoint', type=str, required=True,
        help='Path to ANN model checkpoint (.pth)')
    parser.add_argument(
        '--num_classes', type=int, default=10,
        help='Number of output classes')
    parser.add_argument(
        '--time_steps', type=int, default=100,
        help='Simulation time steps (T)')
    parser.add_argument(
        '--batch_size', type=int, default=128,
        help='Batch size for evaluation')
    parser.add_argument(
        '--calib_batch_size', type=int, default=128,
        help='Batch size for calibration loader')
    parser.add_argument(
        '--mode', type=str, default='99.9%',
        help="Conversion mode: 'max', '99.9%%', or float (0<x<=1)")
    parser.add_argument(
        '--momentum', type=float, default=1.0,
        help='Momentum for voltage calibration')
    parser.add_argument('--model_type', choices=['ann','qcfs'], default='ann',
                        help='Model type: standard ANN or QCFS-ANN')
    parser.add_argument('--save_snn', type=str, default=None,
                        help='File path to save converted SNN state_dict')
    args = parser.parse_args()
    main(args)
