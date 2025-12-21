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


def get_qconfig(current_step, total_steps):
    # Example: just use default QAT config, but can be made progressive
    return torch.quantization.get_default_qat_qconfig('fbgemm')

def train_branchy_quantized_snn(model, train_loader, val_loader, device, lr, num_epochs=100, save_path=None, qat=False, rl_agent=None, agent_output=None):
    print("[DEBUG] Entered train_branchy_quantized_snn function.")
    import torch.ao.quantization as quantization
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    print("[DEBUG] Preparation complete. About to enter main training loop...")
    for epoch in range(num_epochs):
        print(f"[DEBUG] >>> Starting Epoch {epoch+1}/{num_epochs} <<<")
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        batch_idx = 0
        for images, labels in train_bar:
            print(f"[DEBUG] Epoch {epoch+1} Batch {batch_idx+1} start.")
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            result = model(images)
            if isinstance(result, tuple):
                if len(result) == 3:
                    exit_outputs, final_output, _ = result  
                elif len(result) == 2:
                    exit_outputs, final_output = result
                else:
                    raise ValueError(f"Model output tuple has unexpected length: {len(result)}. Expected 2 or 3.")
                outputs = exit_outputs + [final_output]
            else:
                outputs = result
                if not isinstance(outputs, list):
                    outputs = [outputs]
            loss_weights = [1.0, 1.0, 1.0] # New weights: Equal contribution
            if len(outputs) == len(loss_weights):
                 individual_losses = [criterion(output, labels) for output in outputs]
            loss = sum(w * l for w, l in zip(loss_weights, individual_losses))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = torch.max(outputs[-1].data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            train_bar.set_postfix({
                'loss': running_loss / (train_bar.n + 1),
                'acc': 100. * correct / total
            })
            print(f"[DEBUG] Epoch {epoch+1} Batch {batch_idx+1} end.")
            batch_idx += 1
        print(f"[DEBUG] Epoch {epoch+1} finished. Train Loss: {running_loss/total:.4f} | Train Acc: {100. * correct / total:.2f}%")
    print("[DEBUG] Training loop finished. About to start post-QAT processing (if any).")
    if save_path:
        print(f"[DEBUG] Saving state_dict to {save_path}...")
        try:
            torch.save(model.state_dict(), save_path)
            print(f"[DEBUG] State_dict saved successfully to {save_path}")
        except Exception as e_save_sd:
            print(f"[ERROR] FAILED to save state_dict: {e_save_sd}")
        if qat:
            print("[DEBUG] Starting Post-QAT specific processing...")
            # 1. Recalibrate RL thresholds on fake-quant model (if using RL)
            if rl_agent is not None:
                from data_loader import get_calibration_loader
                print("[QAT] Recalibrating RL thresholds on fake-quant model...")
                calib_loader_rl = get_calibration_loader(num_batches=50)
                model = recalibrate_thresholds(model, calib_loader_rl, device, num_batches=50)
                print(f"[QAT] RL thresholds after recalibration (pre-quant): {model.confidence_thresholds}")
                if hasattr(model, 'confidence_thresholds'):
                    print(f"[INFO] Assigning calibrated thresholds {model.confidence_thresholds} to rl_agent object.")
                    rl_agent.confidence_thresholds = model.confidence_thresholds
                else:
                    print("[WARN] Model does not have confidence_thresholds after recalibration. Agent thresholds not set.")
            # 2. Calibrate QAT observers on CPU before final conversion
            from data_loader import get_calibration_loader
            obs_loader = get_calibration_loader(num_batches=200)
            print("[QAT] Calibrating QAT observers for INT8 conversion (on CPU)...")
            model.eval()
            model.to(torch.device('cpu'))
            with torch.no_grad():
                for images, _ in tqdm(obs_loader, desc="Observer Calibration"):
                    model(images.to(torch.device('cpu')))
            print("[QAT] Observer calibration complete.")
            # 3. Ensure FP32 Exits
            print("[QAT] Ensuring ExitClassifier heads remain FP32...")
            from models.branchy_quantized_snn import ExitClassifier
            # Exclude local import of torch.nn as nn
            for name, module in model.named_modules():
                if isinstance(module, ExitClassifier):
                    try:
                        in_features = module.fc.in_features
                        out_features = module.fc.out_features
                        bias = module.fc.bias is not None
                        new_fc = nn.Linear(in_features, out_features, bias=bias)
                        if module.fc.weight is not None:
                            new_fc.weight.data.copy_(module.fc.weight.data)
                        if module.fc.bias is not None:
                            new_fc.bias.data.copy_(module.fc.bias.data)
                        module.fc = new_fc.to(torch.float32)
                        module.fc.qconfig = None
                        print(f"  Replaced and ensured FP32 for {name}.fc")
                    except Exception as e:
                        print(f"  [ERROR] Failed to replace/ensure FP32 for {name}.fc: {e}")
            # 4. Convert to INT8
            print("[QAT] Converting model to INT8...")
            try:
                model.eval()
                model.to(torch.device('cpu'))
                model_int8 = torch.quantization.convert(model, inplace=False)
                print("[QAT] Model converted successfully to INT8.")
            except Exception as e:
                print(f"[ERROR] Failed during torch.quantization.convert: {e}")
                raise e
            # 5. Save full quantized model object
            full_quantized_model_path = 'results/branchy_quantized_snn_qat_int8.pth'
            if hasattr(model_int8, 'confidence_thresholds'):
                print(f"[INT8 Export] Final RL thresholds in quantized model: {model_int8.confidence_thresholds}")
            print(f"[QAT] Attempting to save full INT8 model object to: {full_quantized_model_path}")
            try:
                torch.save(model_int8, full_quantized_model_path)
                print(f"[SUCCESS] Full quantized model saved successfully to {full_quantized_model_path}")
            except Exception as e:
                print(f"[ERROR] Failed to save the full quantized model object: {e}")
                state_dict_path = 'results/branchy_quantized_snn_qat_int8_state_dict.pth'
                try:
                    torch.save(model_int8.state_dict(), state_dict_path)
                    print(f"[Fallback] Saved quantized model state_dict instead to {state_dict_path}")
                except Exception as e_sd:
                    print(f"[ERROR] Also failed to save state_dict: {e_sd}")
            print("--- Finished Post-QAT Processing ---")
        else:
            print("[DEBUG] Skipping Post-QAT specific processing (qat=False).")
    else:
        print("[DEBUG] No save_path provided, skipping model saving.")
    if rl_agent is not None:
        print("[DEBUG] RL agent calibration and saving complete.")
        if agent_output is not None:
            agent_path = agent_output
        else:
            agent_path = save_path.replace('.pth', '_agent.pkl') if save_path else 'rl_agent_qat.pkl'
        import pickle
        with open(agent_path, 'wb') as f:
            pickle.dump(rl_agent, f)
        print(f"RL agent saved as a full object to {agent_path}")
        thresholds = rl_agent.get_confidence_thresholds()
        model.confidence_thresholds = thresholds
        print(f"Learned confidence thresholds: {thresholds}")
    print("[DEBUG] === EXITING train_branchy_quantized_snn function ===")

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

def train_snn_mlp(model, train_loader, val_loader, device, lr, num_epochs=100, save_path=None):
    """Train SNN MLP model with proper spike encoding - matches LeNet/AlexNet SNN pattern."""
    print(f"[INFO] Training SNN MLP...")
    print(f"Using learning rate: {lr:.6f}")
    
    # Adjust learning rate for SNN - they typically need higher learning rates
    snn_lr = lr * 5.0  # 5x multiplier like LeNet/AlexNet SNNs
    print(f"Adjusted SNN learning rate: {snn_lr:.6f}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=snn_lr, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

    # Get time steps from model config 
    num_steps = getattr(model, 'time_steps', 32)
    
    def encode_poisson(x, num_steps, gain=2.0):
        """Convert input batch to Poisson spike trains - matches LeNet/AlexNet encoding."""
        # Normalize input to [0,1] range
        x = (x - x.min()) / (x.max() - x.min() + 1e-8)
        x = torch.clamp(x * gain, 0, 1)
        
        batch_size = x.size(0)
        # Flatten spatial dimensions for MLP
        x_flat = x.view(batch_size, -1)  # [batch_size, 784] for MNIST
        
        # Generate Poisson spikes: [time_steps, batch_size, features]  
        spike_prob = x_flat.unsqueeze(0).expand(num_steps, -1, -1)
        spikes = torch.rand_like(spike_prob) < spike_prob
        return spikes.float()

    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        train_bar = tqdm(train_loader, desc=f"[Epoch {epoch+1}/{num_epochs}]")
        for inputs, labels in train_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Convert images to spike trains [time_steps, batch_size, features]
            spike_trains = encode_poisson(inputs, num_steps, gain=2.0)
            
            optimizer.zero_grad()
            
            # Forward pass through SNN - returns [time_steps, batch_size, num_classes]
            mem_outputs = model(spike_trains)
            
            # Sum membrane potentials over time for final prediction 
            outputs = mem_outputs.sum(dim=0)  # [batch_size, num_classes]
            
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping for SNN stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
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
                
                # Convert images to spike trains
                spike_trains = encode_poisson(inputs, num_steps, gain=2.0)
                
                # Forward pass through SNN
                mem_outputs = model(spike_trains)
                
                # Sum membrane potentials over time for final prediction
                outputs = mem_outputs.sum(dim=0)  # [batch_size, num_classes]
                
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        print(f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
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
                print(f"Best model saved to {save_path}")
        else:
            patience_counter += 1
            if patience_counter >= config["early_stopping_patience"]:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
    
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    return best_val_acc

def main():
    # Enable anomaly detection for debugging inplace operation errors
    import torch
    torch.autograd.set_detect_anomaly(True)
    parser = argparse.ArgumentParser(description="Train AlexNet models")
    parser.add_argument("--model", type=str, default="standard_alexnet",
                        choices=["standard_alexnet", "branchy_alexnet", "alexnet_qcfs", "quantized_dynamic_snn", "branchy_quantized_snn"],
                        help="Model to train")
    parser.add_argument("--epochs", type=int, default=config["num_epochs"],
                        help="Number of training epochs")
    parser.add_argument("--mixup_alpha", type=float, default=0.4, help="Alpha value for MixUp augmentation")
    parser.add_argument("--batch_size", type=int, default=config["batch_size"],
                        help="Batch size for training")
    # Add learning rate argument
    parser.add_argument("--lr", type=float, default=config["learning_rate"],
                        help="Learning rate for optimizer")
    parser.add_argument("--output_model", type=str, default=None,
                        help="Path to save the trained model")
    parser.add_argument("--qat", action='store_true', help="Enable Quantization-Aware Training for branchy_quantized_snn")
    parser.add_argument("--use_rl", action='store_true', help='Enable RL early-exit training for branchy_quantized_snn')
    parser.add_argument("--agent_output", type=str, default='results/rl_agent.pkl', help='Path to save RL agent Q-table')
    parser.add_argument("--lr_scheduler", type=str, default="cosine", choices=["cosine","step","none"], help="LR scheduler type")
    parser.add_argument("--quant_steps", type=int, default=5, help="Number of progressive quantization steps")
    parser.add_argument("--teacher_model_path", type=str, default="results/standard_alexnet.pth", help="Path to FP32 teacher model for KD")
    parser.add_argument("--kd_alpha", type=float, default=1.0, help="Alpha weight for CE in KD loss (use <1 to enable KD)")
    parser.add_argument("--kd_temperature", type=float, default=1.0, help="Temperature for KD soft targets")
    parser.add_argument("--rl_confidence_bins", type=int, default=10, help="Number of bins for RL confidence discretization")
    args = parser.parse_args()
    # Log CLI args for reproducibility
    import os, json
    os.makedirs('results', exist_ok=True)
    with open('results/experiment_args_train.json', 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    # Set device
    device = get_device()
    print(f"Using device: {device}")
    
    # Get data loaders
    train_loader, val_loader, _, _ = get_data_loaders(distributed=False, augment=True)
    
    # Update config with CLI arguments
    config['mixup_alpha'] = args.mixup_alpha
    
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
        agent = QLearningAgent(n_exits=3, n_confidence_bins=args.rl_confidence_bins) if args.use_rl else None
        model = BranchyQuantizedSNN(num_classes=config["num_classes"], time_window=config["num_steps"], beta=config.get("beta", 0.95)).to(device)
        # Automatically fuse BN layers for QAT if requested
        if args.qat:
            model.fuse_bn()
            print("Fused Conv+BN layers for QAT.")
        print(f"Created BranchyQuantizedSNN model with RL agent (bins={args.rl_confidence_bins})" if args.use_rl else "Created BranchyQuantizedSNN model")
        train_branchy_quantized_snn(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            lr=args.lr,
            num_epochs=args.epochs,
            save_path=args.output_model,
            rl_agent=agent,
            agent_output=args.agent_output
        )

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
    main()