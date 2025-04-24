import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import os
import time
from tqdm import tqdm
import numpy as np

from models.alexnet import AlexNet
from models.branchy_models import BranchyAlexNet
from models.branchy_quantized_snn import BranchyQuantizedSNN
from models.alexnet_qcfs import AlexNetQCFS # Import the QCFS model

from config import config
from data_loader import get_data_loaders, get_calibration_loader
import torch.nn.functional as F  # for softmax
from models.rl_environment import QLearningAgent

def mixup_data(x, y, alpha=0.4):
    '''Returns mixed inputs and paired targets with lambda.'''
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, outputs, y_a, y_b, lam, weights):
    '''MixUp loss for multiple exit outputs.'''
    losses_a = [criterion(o, y_a) for o in outputs]
    losses_b = [criterion(o, y_b) for o in outputs]
    loss_a = sum(w * l for w, l in zip(weights, losses_a))
    loss_b = sum(w * l for w, l in zip(weights, losses_b))
    return lam * loss_a + (1 - lam) * loss_b

def verify_quantization(model):
    quantized_layers = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.quantized.Conv2d):
            assert module.weight().dtype == torch.qint8, f"{name} not quantized"
            quantized_layers += 1
    print(f"Verified {quantized_layers} quantized Conv2d layers")

def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS device")
    else:
        device = torch.device("cpu")
        print("No GPU available, using CPU")
    return device

def get_model(model_name, num_classes, **kwargs):
    if model_name == 'standard_alexnet':
        from models.alexnet import AlexNet
        return AlexNet(num_classes=num_classes)
    elif model_name == 'branchy_alexnet':
        return BranchyAlexNet(num_classes=num_classes)
    elif model_name == 'branchy_quantized_snn':
        return BranchyQuantizedSNN(num_classes=num_classes, time_window=kwargs.get('time_window', 25), beta=kwargs.get('beta', 0.9))
    else:
        raise ValueError(f"Unknown model: {model_name}")

    """
    Check for available GPU devices and return the appropriate device.
    Priority: CUDA > MPS > CPU
    """
    # Check for CUDA (NVIDIA GPU)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA device count: {torch.cuda.device_count()}")
    # Check for MPS (Apple Silicon)
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS device")
    # Fallback to CPU
    else:
        device = torch.device("cpu")
        print("No GPU available, using CPU")
    
    return device

# Add lr parameter to the function signature
def train_branchy_quantized_snn(model, train_loader, val_loader, device, lr, num_epochs=100, save_path=None, qat=False, rl_agent=None):
    import torch.ao.quantization as quantization
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    if qat:
        # Configure per-channel weight QAT and per-tensor activation observers
        from torch.ao.quantization import QConfig, MinMaxObserver, PerChannelMinMaxObserver
        model.qconfig = QConfig(
            activation=MinMaxObserver.with_args(dtype=torch.quint8, qscheme=torch.per_tensor_affine),
            weight=PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric),
        )
        import snntorch as snn
        from models.branchy_quantized_snn import ExitClassifier
        # Exclude SNN neurons, exit heads, and BatchNorm from quantization
        for name, module in model.named_modules():
            if isinstance(module, snn.Leaky) or isinstance(module, ExitClassifier) or isinstance(module, nn.BatchNorm2d):
                module.qconfig = None
                print(f"Excluded {name} from quantization")
        # Prepare QAT in CPU for quantization modules
        model.to('cpu')
        quantization.prepare_qat(model, inplace=True)
        # After QAT prep, enforce stable thresholds on SNN neurons
        for name, module in model.named_modules():
            if isinstance(module, snn.Leaky):
                # Set threshold buffer without breaking buffer type
                module.threshold.data.fill_(0.75)
                print(f"Set {name} threshold to 0.75")
        # Move model back to training device
        model.to(device)
        print("Model prepared for QAT (FakeQuant modules inserted) and moved to device.")
    best_val_acc = 0.0
    patience_counter = 0
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            # RL update on real images before training
            if rl_agent is not None:
                model.eval()
                with torch.no_grad():
                    result_rl = model(images)
                    exit_outputs_rl, final_output_rl = result_rl if isinstance(result_rl, tuple) else (result_rl, None)
                    for i in range(labels.size(0)):
                        # Stage 1: exit1
                        out1 = exit_outputs_rl[0][i]
                        conf1 = F.softmax(out1, dim=0).max()
                        state1 = rl_agent.get_state(0, conf1.item())
                        action1 = rl_agent.select_action(state1)
                        if action1 == 0:
                            pred1 = out1.argmax().item()
                            reward1 = 1 if pred1 == labels[i].item() else -1
                            rl_agent.update(state1, action1, reward1, done=True)
                        else:
                            # Stage 2: exit2
                            out2 = exit_outputs_rl[1][i]
                            conf2 = F.softmax(out2, dim=0).max()
                            state2 = rl_agent.get_state(1, conf2.item())
                            rl_agent.update(state1, action1, 0, next_state=state2)
                            action2 = rl_agent.select_action(state2)
                            if action2 == 0:
                                pred2 = out2.argmax().item()
                                reward2 = 1 if pred2 == labels[i].item() else -1
                                rl_agent.update(state2, action2, reward2, done=True)
                            else:
                                outf = final_output_rl[i]
                                predf = outf.argmax().item()
                                rewardf = 1 if predf == labels[i].item() else -1
                                rl_agent.update(state2, action2, rewardf, done=True)
                model.train()
            optimizer.zero_grad()
            # MixUp augmentation
            mixed_images, labels_a, labels_b, lam = mixup_data(images, labels, alpha=config.get('mixup_alpha', 0.4))
            result = model(mixed_images)
            if isinstance(result, tuple):
                exit_outputs, final_output = result
                outputs = exit_outputs + [final_output]
            else:
                outputs = result
            exit_loss_weights = model.exit_loss_weights if hasattr(model, 'exit_loss_weights') else [1.0/len(outputs)] * len(outputs)
            # Compute MixUp loss across exits
            loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam, exit_loss_weights)
            loss.backward()
            # Clip gradients to stabilize QAT training
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs[-1], 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
        train_acc = correct / total
        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {running_loss/total:.4f} | Train Acc: {train_acc:.4f}")
    if save_path:
        # Save trained (FP32-QAT) model
        torch.save(model.state_dict(), save_path)
        print(f"Model saved to {save_path}")
        if qat:
            # Recalibrate early-exit thresholds on fake-quant model
            from data_loader import get_calibration_loader
            calib_loader = get_calibration_loader(num_batches=50)
            model = recalibrate_thresholds(model, calib_loader, device, num_batches=50)
            # Save recalibrated thresholds for inspection
            print(f"Saved recalibrated thresholds: {model.confidence_thresholds}")
            # Calibrate QAT observers on CPU before final conversion
            from data_loader import get_calibration_loader
            obs_loader = get_calibration_loader(num_batches=200)
            print("Calibrating QAT observers for INT8 conversion...")
            model.eval()
            with torch.no_grad():
                for images, _ in obs_loader:
                    model(images.to(torch.device('cpu')))
            # Convert to INT8 after recalibration and observer calibration
            model.eval()
            model.to(torch.device('cpu'))
            # Ensure all ExitClassifier heads remain FP32 (not quantized)
            from models.branchy_quantized_snn import ExitClassifier
            for name, module in model.named_modules():
                if isinstance(module, ExitClassifier):
                    # Replace with fresh nn.Linear to guarantee FP32 (not quantized)
                    in_features = module.fc.in_features
                    out_features = module.fc.out_features
                    bias = module.fc.bias is not None
                    module.fc = nn.Linear(in_features, out_features, bias=bias)

            quantization.convert(model, inplace=True)
            quantized_model = model
            # Validate quantization
            verify_quantization(quantized_model)
            # Save INT8 state_dict
            int8_state_dict_path = save_path.replace('.pth', '_int8.pth')
            torch.save(quantized_model.state_dict(), int8_state_dict_path)
            print(f"Quantized INT8 state_dict saved to {int8_state_dict_path}")

def train_standard_alexnet(model, train_loader, val_loader, device, lr, num_epochs=100, save_path=None):
    """Train standard AlexNet or QCFS model."""
    print(f"Using learning rate: {lr:.6f}")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    # Use the learning rate passed to the function
    # Ensure all parameters, including QCFS lambda_param, are optimized
    print("Optimizer will include parameters:", [name for name, param in model.named_parameters() if param.requires_grad])
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for inputs, labels in train_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            # Support QuantizedDynamicSNN returning (outputs, exit_idx)
            model_out = model(inputs)
            if isinstance(model_out, tuple):
                outputs, _ = model_out
            else:
                outputs = model_out
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            train_bar.set_postfix({
                'loss': running_loss / (train_bar.n + 1),
                'acc': 100. * correct / total
            })
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct / total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validation"):
                inputs, labels = inputs.to(device), labels.to(device)
                # Support QuantizedDynamicSNN returning (outputs, exit_idx)
                model_out = model(inputs)
                if isinstance(model_out, tuple):
                    outputs, _ = model_out
                else:
                    outputs = model_out
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Learning rate scheduler step
        scheduler.step()
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            if save_path:
                save_dir = os.path.dirname(save_path)
                if save_dir:
                    os.makedirs(save_dir, exist_ok=True)
                torch.save(model.state_dict(), save_path)
                print(f"Model saved to {save_path}")
        else:
            patience_counter += 1
            if patience_counter >= config["early_stopping_patience"]:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
    
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    return best_val_acc

def train_branchy_alexnet(model, train_loader, val_loader, device, num_epochs=100, save_path=None):
    """Train BranchyAlexNet model with multiple exits."""
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Get exit loss weights from model
    exit_loss_weights = model.exit_loss_weights
    
    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        model.training_mode = True
        running_loss = 0.0
        correct = 0
        total = 0
        
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for inputs, labels in train_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)  # Returns list of outputs from all exits
            
            # Calculate weighted loss from all exits
            loss = 0
            for i, exit_output in enumerate(outputs):
                loss += exit_loss_weights[i] * criterion(exit_output, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # Calculate accuracy using final exit
            _, predicted = torch.max(outputs[-1].data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            train_bar.set_postfix({
                'loss': running_loss / (train_bar.n + 1),
                'acc': 100. * correct / total
            })
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct / total
        
        # Validation phase
        model.eval()
        model.training_mode = False
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validation"):
                inputs, labels = inputs.to(device), labels.to(device)
                outputs, _ = model(inputs)  # In inference mode, returns (outputs, exit_points)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Learning rate scheduler step
        scheduler.step()
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            if save_path:
                save_dir = os.path.dirname(save_path)
                if save_dir:
                    os.makedirs(save_dir, exist_ok=True)
                torch.save(model.state_dict(), save_path)
                print(f"Model saved to {save_path}")
        else:
            patience_counter += 1
            if patience_counter >= config["early_stopping_patience"]:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
    
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    return best_val_acc

def main():
    parser = argparse.ArgumentParser(description="Train AlexNet models")
    parser.add_argument("--model", type=str, default="standard_alexnet",
                        choices=["standard_alexnet", "branchy_alexnet", "alexnet_qcfs", "quantized_dynamic_snn", "branchy_quantized_snn"],
                        help="Model to train")
    parser.add_argument("--epochs", type=int, default=config["num_epochs"],
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=config["batch_size"],
                        help="Batch size for training")
    # Add learning rate argument
    parser.add_argument("--lr", type=float, default=config["learning_rate"],
                        help="Learning rate for optimizer")
    parser.add_argument("--output_model", type=str, default=None,
                        help="Path to save the trained model")
    parser.add_argument("--use_rl", action='store_true', help='Enable RL early-exit training for branchy_quantized_snn')
    parser.add_argument("--agent_output", type=str, default='results/rl_agent.pkl', help='Path to save RL agent Q-table')
    args = parser.parse_args()
    
    # Set device
    device = get_device()
    print(f"Using device: {device}")
    
    # Get data loaders
    train_loader, val_loader, _, _ = get_data_loaders(distributed=False, augment=True)
    
    # Create model
    if args.model == "standard_alexnet":
        model = AlexNet(num_classes=config["num_classes"]).to(device)
        print("Created standard AlexNet model")
        
        # Train model
        train_standard_alexnet(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            lr=args.lr, # Pass learning rate
            num_epochs=args.epochs,
            save_path=args.output_model
        )
    
    elif args.model == "branchy_alexnet":
        model = BranchyAlexNet(num_classes=config["num_classes"]).to(device)
        print("Created BranchyAlexNet model")
        
        # Train model
        train_branchy_alexnet(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            num_epochs=args.epochs,
            save_path=args.output_model
        )

    elif args.model == "alexnet_qcfs":
        model = AlexNetQCFS(num_classes=config["num_classes"]).to(device)
        print("Created AlexNetQCFS model")

        # Use the standard training function for QCFS model, defaulting save path if not provided
        save_path = args.output_model if args.output_model else "results/alexnet_qcfs.pth"
        train_standard_alexnet(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            lr=args.lr,
            num_epochs=args.epochs,
            save_path=save_path
        )

    elif args.model == "quantized_dynamic_snn":
        model = QuantizedDynamicSNN(num_classes=config["num_classes"],
                                    time_steps=config.get("num_steps", 20),
                                    beta=config.get("beta", 0.95)).to(device)
        print("Created QuantizedDynamicSNN model")
        train_standard_alexnet(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            lr=args.lr,
            num_epochs=args.epochs,
            save_path=args.output_model
        )
    elif args.model == 'branchy_quantized_snn':
        # Initialize RL agent if enabled
        agent = QLearningAgent(n_exits=3) if args.use_rl else None
        model = BranchyQuantizedSNN(num_classes=config["num_classes"]).to(device)
        print("Created BranchyQuantizedSNN model")
        train_branchy_quantized_snn(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            lr=args.lr,
            num_epochs=args.epochs,
            save_path=args.output_model,
            rl_agent=agent
        )
        # Save RL agent and learned thresholds
        if agent is not None:
            os.makedirs(os.path.dirname(args.agent_output), exist_ok=True)
            agent.save(args.agent_output)
            thresholds = agent.get_confidence_thresholds()
            model.confidence_thresholds = thresholds
            print(f"Saved RL agent Q-table to {args.agent_output}")
            print(f"Learned confidence thresholds: {thresholds}")
    else:
        raise ValueError(f"Unknown model: {args.model}")

def recalibrate_thresholds(model, calib_loader, device, num_batches=None):
    """
    Recalibrate early-exit confidence thresholds using calibration data.
    Returns model with updated model.confidence_thresholds.
    """
    model.eval()
    # Force recalibration to CPU to avoid GPU quantization kernel errors
    import torch
    device = torch.device('cpu')
    model.to(device)

    # Prepare lists for each early exit
    num_exits = model.n_exits if hasattr(model, 'n_exits') else len(model.exit_loss_weights)
    confidences = [[] for _ in range(num_exits)]
    with torch.no_grad():
        for idx, (images, _) in enumerate(calib_loader):
            images = images.to(device)
            # Only calibrate early exits
            exit_outputs, _ = model(images) if isinstance(model(images), tuple) else (model(images), None)
            for i, out in enumerate(exit_outputs):
                conf = torch.softmax(out, dim=1).max(1)[0]
                conf_8bit = (conf * 255).round() / 255
                confidences[i].append(conf_8bit.cpu())
            if num_batches and (idx+1) >= num_batches:
                break
    # Compute mean thresholds
    thresholds = [torch.cat(conf).mean().item() for conf in confidences]
    model.confidence_thresholds = thresholds
    print(f"Recalibrated thresholds: {thresholds}")
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, choices=['standard_alexnet', 'branchy_alexnet', 'alexnet_qcfs', 'quantized_dynamic_snn', 'branchy_quantized_snn'])
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--output_model', type=str, required=True)
    parser.add_argument('--qat', action='store_true', help='Enable Quantization-Aware Training for branchy_quantized_snn')
    parser.add_argument('--use_rl', action='store_true', help='Enable RL early-exit training for branchy_quantized_snn')
    parser.add_argument('--agent_output', type=str, default='results/rl_agent.pkl', help='Path to save RL agent Q-table')
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")
    num_classes = config['num_classes']
    model = get_model(args.model, num_classes, time_window=config.get('num_steps', 25), beta=config.get('beta', 0.9))
    model.to(device)  # Ensure model is always on the correct device
    train_loader, val_loader, _, _ = get_data_loaders()

    if args.model == 'branchy_quantized_snn':
        # Initialize RL agent if enabled
        agent = QLearningAgent(n_exits=3) if args.use_rl else None
        train_branchy_quantized_snn(
            model, train_loader, val_loader, device,
            args.lr, num_epochs=args.epochs,
            save_path=args.output_model, qat=args.qat, rl_agent=agent
        )
        # Save RL agent and learned thresholds
        if agent is not None:
            os.makedirs(os.path.dirname(args.agent_output), exist_ok=True)
            agent.save(args.agent_output)
            thresholds = agent.get_confidence_thresholds()
            model.confidence_thresholds = thresholds
            print(f"Saved RL agent Q-table to {args.agent_output}")
            print(f"Learned confidence thresholds: {thresholds}")
        # QAT training already handled threshold recalibration and INT8 conversion

    elif args.model == 'branchy_alexnet':
        # Train using BranchyAlexNet multi-exit logic
        train_branchy_alexnet(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            num_epochs=args.epochs,
            save_path=args.output_model
        )
    else:
        train_standard_alexnet(model, train_loader, val_loader, device, args.lr, num_epochs=args.epochs, save_path=args.output_model)
