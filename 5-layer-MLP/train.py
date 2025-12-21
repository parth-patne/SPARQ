import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
import os
import time
import random
import numpy as np
from tqdm import tqdm

from models.mlp import MLP
from models.mlp_snn import MLPSNN
from models.branchy_mlp import BranchyMLP
from models.quantized_snn_mlp import QuantizedSNNMLP
from models.branchy_quantized_snn_mlp import BranchyQuantizedSNNMLP
from models.rl_environment import QLearningAgent

from config import config
from data_loader import get_data_loaders, get_calibration_loader, get_validation_loader
import torch.nn.functional as F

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
    quantized_convs = 0
    quantized_linears = 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.quantized.Conv2d):
            quantized_convs += 1
        elif isinstance(module, torch.nn.quantized.Linear):
            quantized_linears += 1
    print(f"Verified {quantized_convs} quantized Conv2d and {quantized_linears} quantized Linear layers")

def get_device():
    """
    Check for available GPU devices and return the appropriate device.
    Priority: CUDA > MPS > CPU
    """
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
    """Get model instance based on model name."""
    if model_name == 'mlp':
        return MLP(num_classes=num_classes)
    elif model_name == 'snn_mlp':
        # Get thresholds from the logged output if available, otherwise use defaults
        thresholds = kwargs.get('thresholds', None)
        return MLPSNN(num_classes=num_classes, 
                      beta=kwargs.get('beta', config['snn']['beta']),
                      thresholds=thresholds,
                      time_steps=kwargs.get('time_steps', config['num_steps']))
    elif model_name == 'branchy_mlp':
        return BranchyMLP(num_classes=num_classes)
    elif model_name == 'quantized_snn_mlp':
        return QuantizedSNNMLP(num_classes=num_classes,
                               beta=kwargs.get('beta', config['snn']['beta']),
                               time_steps=kwargs.get('time_steps', config['num_steps']))
    elif model_name == 'branchy_quantized_snn_mlp':
        return BranchyQuantizedSNNMLP(num_classes=num_classes,
                                      time_window=kwargs.get('time_steps', config['num_steps']),
                                      beta=kwargs.get('beta', config['snn']['beta']))
    else:
        raise ValueError(f"Unknown model: {model_name}")

def train_branchy_quantized_snn(model, train_loader, val_loader, device, lr, num_epochs=100, save_path=None, qat=False, rl_agent=None):
    """Train Branchy Quantized SNN MLP."""
    print("[INFO] Training Branchy Quantized SNN MLP...")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            # Flatten images for MLP input (key difference from LeNet)
            images = images.view(images.size(0), -1).to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # Simple forward pass without MixUp for now
            exit_outputs, final_output, _ = model(images)
            outputs = exit_outputs + [final_output]
            
            # Weighted loss for all exits
            exit_loss_weights = model.exit_loss_weights if hasattr(model, 'exit_loss_weights') else [0.3, 0.3, 1.0]
            individual_losses = [criterion(output, labels) for output in outputs]
            loss = sum(w * l for w, l in zip(exit_loss_weights, individual_losses))
            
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
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                # Flatten images for MLP input
                images = images.view(images.size(0), -1).to(device)
                labels = labels.to(device)
                
                exit_outputs, final_output, _ = model(images)
                
                loss = criterion(final_output, labels)
                val_loss += loss.item() * images.size(0)
                
                _, predicted = torch.max(final_output, 1)
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)
        
        val_acc = val_correct / val_total
        print(f"Epoch {epoch+1}/{num_epochs} | Val Loss: {val_loss/val_total:.4f} | Val Acc: {val_acc:.4f}")
        
        # Learning rate scheduler step
        scheduler.step()
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save(model.state_dict(), save_path)
                print(f"Model saved to {save_path}")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config["early_stopping_patience"]:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
    
    print(f"Training completed. Best validation accuracy: {best_val_acc:.2f}%")
    return model

def train_standard_mlp(model, train_loader, val_loader, device, lr, num_epochs=100, save_path=None):
    """Train standard MLP."""
    print("[INFO] Training Standard MLP...")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, 'max', patience=5, factor=0.5, verbose=True)
    
    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(num_epochs):
        print(f"\n[Epoch {epoch+1}/{num_epochs}]")
        
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        train_bar = tqdm(train_loader, desc="Training")
        
        for images, labels in train_bar:
            images = images.view(images.size(0), -1).to(device)  # Flatten for MLP
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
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
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.view(images.size(0), -1).to(device)
                labels = labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        train_acc = 100. * correct / total
        
        print(f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Train Loss: {running_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            if save_path:
                torch.save(model.state_dict(), save_path)
                print(f"Best model saved to {save_path}")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= config["early_stopping_patience"]:
            print(f"Early stopping triggered after {patience_counter} epochs without improvement")
            break
        
        scheduler.step(val_acc)
    
    print(f"Training completed. Best validation accuracy: {best_val_acc:.2f}%")
    return model

def train_quantized_snn_mlp(model, train_loader, val_loader, device, lr, num_epochs=100, save_path=None, qat=False):
    """Train quantized SNN MLP model with proper quantization-aware training."""
    print(f"[INFO] Training Quantized SNN MLP... QAT: {qat}")
    print(f"Using learning rate: {lr:.6f}")
    
    # Adjust learning rate for SNN - they typically need higher learning rates
    snn_lr = lr * 5.0  # 5x multiplier like other SNNs
    print(f"Adjusted SNN learning rate: {snn_lr:.6f}")
    
    # Enable QAT if requested
    if qat:
        print("[INFO] Enabling Quantization Aware Training (QAT)")
        # Use per-tensor quantization instead of per-channel to avoid compatibility issues
        qconfig = torch.quantization.QConfig(
            activation=torch.quantization.MinMaxObserver.with_args(dtype=torch.qint8),
            weight=torch.quantization.MinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_tensor_symmetric)
        )
        model.qconfig = qconfig
        model = torch.quantization.prepare_qat(model)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=snn_lr, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

    # Get time steps from model config 
    num_steps = getattr(model, 'time_steps', 32)
    
    def encode_poisson(x, num_steps, gain=2.0):
        """Convert input batch to Poisson spike trains - matches other SNN training."""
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
        
        train_bar = tqdm(train_loader, desc=f"Training")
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
                
                # Convert to quantized model before saving if QAT was used
                if qat:
                    print("[INFO] Converting QAT model to quantized model before saving")
                    model.eval()
                    model_quantized = torch.quantization.convert(model)
                    torch.save(model_quantized.state_dict(), save_path)
                else:
                    torch.save(model.state_dict(), save_path)
                print(f"Best model saved to {save_path}")
        else:
            patience_counter += 1
            if patience_counter >= config["early_stopping_patience"]:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
    
    print(f"Training completed. Best validation accuracy: {best_val_acc:.2f}%")
    return model

# REMOVED DUPLICATE train_snn_mlp FUNCTION - Using the one defined later in file

def train_snn_mlp(model, train_loader, val_loader, device, lr, num_epochs=100, save_path=None):
    """Train SNN MLP model with proper spike encoding - matches LeNet/AlexNet SNN pattern exactly."""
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
        
        train_bar = tqdm(train_loader, desc=f"Training")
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

def train_branchy_mlp(model, train_loader, val_loader, device, num_epochs=100, save_path=None):
    """Train Branchy MLP with early exits."""
    print("[INFO] Training Branchy MLP...")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Check if model has custom confidence thresholds that aren't the default
    has_custom_thresholds = (hasattr(model, 'confidence_thresholds') and 
                           model.confidence_thresholds is not None and 
                           model.confidence_thresholds != [0.8, 0.9])
    
    if has_custom_thresholds:
        # Model has custom thresholds - don't override with RL agent
        print(f"Using fixed confidence thresholds: {model.confidence_thresholds}")
        rl_agent = None
        model.rl_agent = None
    else:
        # Initialize RL agent for dynamic inference
        rl_agent = QLearningAgent(
            n_exits=2,
            n_confidence_bins=config["rl"]["n_confidence_bins"],
            learning_rate=config["rl"]["learning_rate"],
            exploration_rate=config["rl"]["epsilon"]
        )
        model.rl_agent = rl_agent
        print(f"Using RL agent for dynamic thresholds")
    
    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(num_epochs):
        print(f"\n[Epoch {epoch+1}/{num_epochs}]")
        
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        train_bar = tqdm(train_loader, desc="Training")
        
        for images, labels in train_bar:
            images = images.view(images.size(0), -1).to(device)  # Flatten for MLP
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            exit_outputs, final_output, exit_points = model(images)
            outputs = exit_outputs + [final_output]
            
            # Weighted loss for all exits
            loss_weights = [0.3, 0.3, 1.0]
            individual_losses = [criterion(output, labels) for output in outputs]
            loss = sum(w * l for w, l in zip(loss_weights, individual_losses))
            
            loss.backward()
            optimizer.step()
            
            # RL agent training (only if RL agent exists)
            if rl_agent is not None:
                batch_size = images.size(0)
                for i in range(batch_size):
                    # Train RL agent based on exit decisions
                    exit_point = exit_points[i].item() if exit_points is not None else 2
                    for exit_idx in range(len(exit_outputs)):
                        conf = torch.softmax(exit_outputs[exit_idx][i], dim=0).max().item()
                        state = rl_agent.get_state(exit_idx, conf)
                        
                        # Reward based on accuracy and energy savings
                        pred = outputs[exit_idx][i].argmax().item()
                        correct_pred = (pred == labels[i].item())
                        energy_saved = (len(outputs) - exit_idx - 1) / len(outputs)
                        reward = 1.0 if correct_pred else -1.0
                        reward += 0.1 * energy_saved
                        
                        action = 1 if exit_point == exit_idx else 0
                        rl_agent.update(state, action, reward, done=True)
                
                rl_agent.end_episode()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs[-1], 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            train_bar.set_postfix({
                'loss': running_loss / (train_bar.n + 1),
                'acc': 100. * correct / total
            })
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.view(images.size(0), -1).to(device)
                labels = labels.to(device)
                
                exit_outputs, final_output, _ = model(images)
                loss = criterion(final_output, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(final_output, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        train_acc = 100. * correct / total
        
        print(f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Train Loss: {running_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f}")
        if rl_agent is not None:
            print(f"RL Agent Thresholds: {rl_agent.get_confidence_thresholds()}")
        else:
            print(f"Fixed Thresholds: {model.confidence_thresholds}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            if save_path:
                torch.save(model.state_dict(), save_path)
                print(f"Best model saved to {save_path}")
                # Save RL agent only if it exists
                if rl_agent is not None:
                    agent_path = save_path.replace('.pth', '_agent.pkl')
                    rl_agent.save(agent_path)
                    print(f"RL agent saved to {agent_path}")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= config["early_stopping_patience"]:
            print(f"Early stopping triggered after {patience_counter} epochs without improvement")
            break
        
        scheduler.step()
    
    print(f"Training completed. Best validation accuracy: {best_val_acc:.2f}%")
    return model

def main():
    parser = argparse.ArgumentParser(description="Train MLP models on MNIST")
    parser.add_argument("--model", type=str, default="mlp",
                        choices=["mlp", "snn_mlp", "branchy_mlp", "quantized_snn_mlp", "branchy_quantized_snn_mlp"],
                        help="Model to train")
    parser.add_argument("--epochs", type=int, default=config["epochs"],
                        help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=config["learning_rate"],
                        help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=config["batch_size"],
                        help="Batch size")
    parser.add_argument("--time_steps", type=int, default=config["num_steps"],
                        help="Time steps for SNN models")
    parser.add_argument("--qat", action="store_true",
                        help="Enable quantization-aware training")
    parser.add_argument("--save_path", type=str, default=None,
                        help="Path to save trained model")
    parser.add_argument("--thresholds", type=float, nargs=2, default=None,
                        help="Confidence thresholds for branchy models (e.g., --thresholds 0.6 0.7)")
    
    args = parser.parse_args()
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    # Get device
    device = get_device()
    
    # Load data
    train_loader, test_loader = get_data_loaders(batch_size=args.batch_size)
    train_loader, val_loader = get_validation_loader()
    
    # Create model
    model = get_model(args.model, num_classes=config["num_classes"], 
                      time_steps=args.time_steps)
    
    # Set custom thresholds for branchy models
    if args.thresholds and "branchy" in args.model:
        model.confidence_thresholds = args.thresholds
        print(f"Using custom confidence thresholds: {args.thresholds}")
    
    model.to(device)
    
    print(f"Training {args.model} for {args.epochs} epochs...")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Set default save path
    if args.save_path is None:
        save_dir = "results"
        os.makedirs(save_dir, exist_ok=True)
        model_name_map = {
            "mlp": "standard_mlp.pth",
            "snn_mlp": "snn_mlp.pth",
            "branchy_mlp": "branchy_mlp.pth",
            "quantized_snn_mlp": "quantized_snn_mlp.pth",
            "branchy_quantized_snn_mlp": "branchy_quantized_snn_mlp.pth"
        }
        args.save_path = os.path.join(save_dir, model_name_map[args.model])
    
    # Train model
    if args.model == "mlp":
        train_standard_mlp(model, train_loader, val_loader, device, args.lr, args.epochs, args.save_path)
    elif args.model == "snn_mlp":
        train_snn_mlp(model, train_loader, val_loader, device, args.lr, args.epochs, args.save_path)
    elif args.model == "branchy_mlp":
        train_branchy_mlp(model, train_loader, val_loader, device, args.epochs, args.save_path)
    elif args.model == "quantized_snn_mlp":
        train_quantized_snn_mlp(model, train_loader, val_loader, device, args.lr, args.epochs, args.save_path, args.qat)
    elif args.model == "branchy_quantized_snn_mlp":
        # Only create RL agent if no custom thresholds are set (matches LeNet/AlexNet logic)
        rl_agent = None
        if not hasattr(model, 'confidence_thresholds'):
            rl_agent = QLearningAgent()
        train_branchy_quantized_snn(model, train_loader, val_loader, device, args.lr, args.epochs, args.save_path, args.qat, rl_agent)
    
    print("Training completed!")

if __name__ == "__main__":
    main()