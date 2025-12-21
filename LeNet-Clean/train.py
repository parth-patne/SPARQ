import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import os
import time
from tqdm import tqdm
import numpy as np

from models.lenet import LeNet
from models.branchy_models import BranchyLeNet
from models.branchy_quantized_snn import BranchyQuantizedSNN
from models.lenet_snn import LeNetSNN
from models.quantized_snn_lenet import QuantizedSNNLeNet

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
    """Verify that model has been properly quantized."""
    quantized_layers = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.quantized.Conv2d):
            assert module.weight().dtype == torch.qint8, f"{name} not quantized"
            quantized_layers += 1
    print(f"Verified {quantized_layers} quantized Conv2d layers")

def get_device():
    """Get the best available device for training."""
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
    """Create model based on model_name."""
    if model_name == 'standard_lenet':
        return LeNet(num_classes=num_classes)
    elif model_name == 'branchy_lenet':
        return BranchyLeNet(num_classes=num_classes)
    elif model_name == 'branchy_quantized_snn':
        return BranchyQuantizedSNN(num_classes=num_classes, 
                                  time_window=kwargs.get('time_window', 25), 
                                  beta=kwargs.get('beta', 0.9))
    elif model_name == 'lenet_snn':
        return LeNetSNN(num_classes=num_classes, 
                       beta=kwargs.get('beta', 0.9))
    elif model_name == 'quantized_snn_lenet':
        return QuantizedSNNLeNet(num_classes=num_classes, 
                               beta=kwargs.get('beta', 0.9))
    else:
        raise ValueError(f"Unknown model: {model_name}")

def train_branchy_quantized_snn(model, train_loader, val_loader, device, lr, num_epochs=100, save_path=None, qat=False, rl_agent=None):
    """Train a branchy quantized SNN model."""
    import torch.ao.quantization as quantization
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    if qat:
        from torch.ao.quantization import QConfig, MinMaxObserver, PerChannelMinMaxObserver
        model.qconfig = QConfig(
            activation=MinMaxObserver.with_args(dtype=torch.quint8, qscheme=torch.per_tensor_affine),
            weight=PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric),
        )
        import snntorch as snn
        from models.branchy_quantized_snn import ExitClassifier
        for name, module in model.named_modules():
            if isinstance(module, snn.Leaky) or isinstance(module, ExitClassifier) or isinstance(module, nn.BatchNorm2d):
                module.qconfig = None
                print(f"Excluded {name} from quantization")
        model.to('cpu')
        quantization.prepare_qat(model, inplace=True)
        for name, module in model.named_modules():
            if isinstance(module, snn.Leaky):
                module.threshold.data.fill_(0.75)
                print(f"Set {name} threshold to 0.75")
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
            
            time_steps = config['num_steps']
            spike_data = images.unsqueeze(0).repeat(time_steps, 1, 1, 1, 1)
            
            if rl_agent is not None:
                model.eval()
                with torch.no_grad():
                    result_rl = model(spike_data)
                    exit_outputs_rl, final_output_rl = result_rl if isinstance(result_rl, tuple) else (result_rl, None)
                    if exit_outputs_rl[0].dim() == 3:
                        exit_outputs_rl = [out.sum(dim=0) for out in exit_outputs_rl]
                    if final_output_rl.dim() == 3:
                        final_output_rl = final_output_rl.sum(dim=0)
                    
                    for i in range(labels.size(0)):
                        out1 = exit_outputs_rl[0][i]
                        conf1 = F.softmax(out1, dim=0).max()
                        state1 = rl_agent.get_state(0, conf1.item())
                        action1 = rl_agent.select_action(state1)
                        if action1 == 0:
                            pred1 = out1.argmax().item()
                            reward1 = 1 if pred1 == labels[i].item() else -1
                            rl_agent.update(state1, action1, reward1, done=True)
                        else:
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
            
            mixed_images, labels_a, labels_b, lam = mixup_data(images, labels, alpha=config.get('mixup_alpha', 0.4))
            mixed_spike_data = mixed_images.unsqueeze(0).repeat(time_steps, 1, 1, 1, 1)
            result = model(mixed_spike_data)
            
            if isinstance(result, tuple):
                exit_outputs, final_output = result
                if exit_outputs[0].dim() == 3:
                    exit_outputs = [out.sum(dim=0) for out in exit_outputs]
                if final_output.dim() == 3:
                    final_output = final_output.sum(dim=0)
                outputs = exit_outputs + [final_output]
            else:
                outputs = result
            
            exit_loss_weights = model.exit_loss_weights if hasattr(model, 'exit_loss_weights') else [1.0/len(outputs)] * len(outputs)
            
            loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam, exit_loss_weights)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs[-1], 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
        
        train_acc = correct / total
        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {running_loss/total:.4f} | Train Acc: {train_acc:.4f}")
        
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                
                val_spike_data = images.unsqueeze(0).repeat(time_steps, 1, 1, 1, 1)
                result = model(val_spike_data)
                if isinstance(result, tuple):
                    exit_outputs, final_output = result
                    if final_output.dim() == 3:
                        final_output = final_output.sum(dim=0)
                    outputs = final_output
                else:
                    outputs = result[-1] if isinstance(result, list) else result
                
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)
        
        val_acc = val_correct / val_total
        print(f"Epoch {epoch+1}/{num_epochs} | Val Loss: {val_loss/val_total:.4f} | Val Acc: {val_acc:.4f}")
        
        scheduler.step()
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                fp32_path = save_path.replace('.pth', '_fp32.pth')
                torch.save(model.state_dict(), fp32_path)
                print(f"FP32 model saved to {fp32_path}")
                torch.save(model.state_dict(), save_path)
                print(f"Model saved to {save_path}")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config["early_stopping_patience"]:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
    
    if save_path and qat:
        torch.save(model.state_dict(), save_path)
        print(f"Model saved to {save_path}")
        
        calib_loader = get_calibration_loader(num_batches=50)
        print("Calibrating QAT observers for INT8 conversion...")
        model.eval()
        with torch.no_grad():
            for images, _ in calib_loader:
                model(images.to(torch.device('cpu')))
        
        model.eval()
        model.to(torch.device('cpu'))
        
        from models.branchy_quantized_snn import ExitClassifier
        for name, module in model.named_modules():
            if isinstance(module, ExitClassifier):
                in_features = module.fc.in_features
                out_features = module.fc.out_features
                bias = module.fc.bias is not None
                module.fc = nn.Linear(in_features, out_features, bias=bias)
        
        quantization.convert(model, inplace=True)
        quantized_model = model
        
        verify_quantization(quantized_model)
        
        int8_state_dict_path = save_path.replace('.pth', '_int8.pth')
        torch.save(quantized_model.state_dict(), int8_state_dict_path)
        print(f"Quantized INT8 state_dict saved to {int8_state_dict_path}")

def train_snn_lenet(model, train_loader, val_loader, device, lr, num_epochs=100, save_path=None):
    """Train SNN LeNet models."""
    print(f"Using learning rate: {lr:.6f}")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for inputs, labels in train_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            time_steps = config['num_steps']
            spike_data = inputs.unsqueeze(0).repeat(time_steps, 1, 1, 1, 1)
            
            optimizer.zero_grad()
            outputs = model(spike_data)
            
            if isinstance(outputs, tuple):
                exit_outputs, final_output = outputs
                if isinstance(exit_outputs, list):
                    exit_outputs = [out.sum(dim=0) if out.dim() == 3 else out for out in exit_outputs]
                if final_output.dim() == 3:
                    final_output = final_output.sum(dim=0)
                
                all_outputs = exit_outputs + [final_output]
                exit_weights = [0.3, 0.3, 0.4]
                loss = sum(w * criterion(out, labels) for w, out in zip(exit_weights, all_outputs))
                _, predicted = torch.max(final_output.data, 1)
            else:
                if outputs.dim() == 3:
                    outputs = outputs.sum(dim=0)
                
                loss = criterion(outputs, labels)
                _, predicted = torch.max(outputs.data, 1)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            train_bar.set_postfix({
                'loss': running_loss / (train_bar.n + 1),
                'acc': 100. * correct / total
            })
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct / total
        
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validation"):
                inputs, labels = inputs.to(device), labels.to(device)
                
                val_spike_data = inputs.unsqueeze(0).repeat(time_steps, 1, 1, 1, 1)
                outputs = model(val_spike_data)
                
                if isinstance(outputs, tuple):
                    exit_outputs, final_output = outputs
                    if final_output.dim() == 3:
                        final_output = final_output.sum(dim=0)
                    outputs = final_output
                else:
                    if outputs.dim() == 3:
                        outputs = outputs.sum(dim=0)
                
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        scheduler.step()
        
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

def train_standard_lenet(model, train_loader, val_loader, device, lr, num_epochs=100, save_path=None):
    """Train standard LeNet or branchy model."""
    print(f"Using learning rate: {lr:.6f}")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for inputs, labels in train_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()

            model_out = model(inputs)
            if isinstance(model_out, tuple):
                outputs, _ = model_out
            else:
                outputs = model_out
            
            if isinstance(outputs, list):
                exit_loss_weights = model.exit_loss_weights if hasattr(model, 'exit_loss_weights') else [1.0/len(outputs)] * len(outputs)
                loss = sum(w * criterion(o, labels) for w, o in zip(exit_loss_weights, outputs))
                _, predicted = torch.max(outputs[-1].data, 1)
            else:
                loss = criterion(outputs, labels)
                _, predicted = torch.max(outputs.data, 1)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            train_bar.set_postfix({
                'loss': running_loss / (train_bar.n + 1),
                'acc': 100. * correct / total
            })
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct / total
        
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Validation"):
                inputs, labels = inputs.to(device), labels.to(device)
                
                model_out = model(inputs)
                if isinstance(model_out, tuple):
                    outputs, _ = model_out
                else:
                    outputs = model_out
                
                if isinstance(outputs, list):
                    outputs = outputs[-1]
                
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        scheduler.step()
        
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

def main():
    parser = argparse.ArgumentParser(description='Train LeNet models')
    parser.add_argument('--model', type=str, required=True, 
                        choices=['standard_lenet', 'branchy_lenet', 'branchy_quantized_snn', 'lenet_snn', 'quantized_snn_lenet'],
                        help='Model type to train')
    parser.add_argument('--epochs', type=int, default=config['epochs'],
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=config['batch_size'],
                        help='Batch size for training')
    parser.add_argument('--lr', type=float, default=config['learning_rate'],
                        help='Learning rate')
    parser.add_argument('--output_model', type=str, default='results/model.pth',
                        help='Path to save the trained model')
    parser.add_argument('--qat', action='store_true',
                        help='Enable Quantization-Aware Training (for supported models)')
    parser.add_argument('--time_window', type=int, default=config['num_steps'],
                        help='Time window for SNN models')
    parser.add_argument('--beta', type=float, default=config['snn']['beta'],
                        help='Beta value for SNN models')
    parser.add_argument('--agent_path', type=str, default=None,
                        help='Path to save/load RL agent')
    
    args = parser.parse_args()
    
    config['batch_size'] = args.batch_size
    config['epochs'] = args.epochs
    config['learning_rate'] = args.lr
    
    device = get_device()
    
    train_loader, test_loader = get_data_loaders()
    val_loader = test_loader
    
    model = get_model(args.model, config['num_classes'], 
                     time_window=args.time_window, beta=args.beta)
    model.to(device)
    print(f"Created {args.model} model with {sum(p.numel() for p in model.parameters())} parameters")
    
    rl_agent = None
    if 'branchy' in args.model and args.agent_path:
        rl_agent = QLearningAgent(n_exits=2)
        if os.path.exists(args.agent_path):
            rl_agent.load(args.agent_path)
            print(f"Loaded RL agent from {args.agent_path}")
        model.rl_agent = rl_agent
    
    if args.model == 'branchy_quantized_snn':
        train_snn_lenet(model, train_loader, val_loader, device, 
                       args.lr, args.epochs, args.output_model)
    elif args.model in ['lenet_snn', 'quantized_snn_lenet']:
        train_snn_lenet(model, train_loader, val_loader, device, 
                       args.lr, args.epochs, args.output_model)
    else:
        train_standard_lenet(model, train_loader, val_loader, device, 
                            args.lr, args.epochs, args.output_model)
    
    if rl_agent is not None and args.agent_path:
        os.makedirs(os.path.dirname(args.agent_path), exist_ok=True)
        rl_agent.save(args.agent_path)
        print(f"Saved RL agent to {args.agent_path}")
    
    print("Training completed!")

if __name__ == '__main__':
    main()