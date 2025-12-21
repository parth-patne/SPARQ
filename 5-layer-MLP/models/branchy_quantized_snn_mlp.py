import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.ao.quantization import QuantStub, DeQuantStub
import snntorch as snn
from snntorch import surrogate

# Import RL agent for dynamic inference
from models.rl_environment import QLearningAgent

# Define the surrogate gradient function (arctan as specified)
spike_grad = surrogate.atan()

class ExitClassifier(nn.Module):
    """Simple early exit classifier for MLP - FP32 only."""
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)
        self.fc.qconfig = None  # Keep exit classifiers in FP32

    def forward(self, x):
        return self.fc(x)

class BranchyQuantizedSNNMLP(nn.Module):
    """
    Simplified Branchy Quantized SNN MLP with proper architecture.
    Follows AlexNet pattern for consistency.
    """
    def __init__(self, num_classes=10, time_window=32, beta=0.95, input_size=784):
        super(BranchyQuantizedSNNMLP, self).__init__()
        self.num_classes = num_classes
        self.input_size = input_size
        self.beta = beta
        self.time_window = time_window
        self.exit_loss_weights = [0.3, 0.3, 0.4]  # Match AlexNet weights
        self.n_exits = 2
        
        # RL agent and thresholds - default to None like AlexNet
        self.rl_agent = None
        self.confidence_thresholds = [0.7, 0.7]  # Default thresholds
        
        # Temperature scaling parameters for early exits
        self.temperature1 = nn.Parameter(torch.ones(1))
        self.temperature2 = nn.Parameter(torch.ones(1))
        
        # Quantization stubs
        self.quant = QuantStub()
        self.dequant_exit1 = DeQuantStub()
        self.dequant_exit2 = DeQuantStub()
        self.dequant_final = DeQuantStub()
        
        # Simplified 5-layer architecture with early exits
        # Layer 1 (input → 512) + Exit 1
        self.fc1 = nn.Linear(input_size, 512, bias=True)
        self.bn1 = nn.BatchNorm1d(512)
        self.dropout1 = nn.Dropout(0.25)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=False)
        self.exit1 = ExitClassifier(512, num_classes)
        
        # Layer 2 (512 → 256) + Exit 2
        self.fc2 = nn.Linear(512, 256, bias=True)
        self.bn2 = nn.BatchNorm1d(256)
        self.dropout2 = nn.Dropout(0.25)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=False)
        self.exit2 = ExitClassifier(256, num_classes)
        
        # Final layers (256 → 128 → 64 → 10)
        self.fc3 = nn.Linear(256, 128, bias=True)
        self.bn3 = nn.BatchNorm1d(128)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=False)
        
        self.fc4 = nn.Linear(128, 64, bias=True)
        self.bn4 = nn.BatchNorm1d(64)
        self.lif4 = snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=False)
        
        self.fc5 = nn.Linear(64, num_classes, bias=True)
        
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Initialize weights using Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def fuse_bn(self):
        """Fuse Linear+BN layers for QAT."""
        import torch.ao.quantization
        original_mode = self.training
        self.eval()
        try:
            torch.ao.quantization.fuse_modules(self, [
                ['fc1', 'bn1'], ['fc2', 'bn2'], ['fc3', 'bn3'], ['fc4', 'bn4']
            ], inplace=True)
            print("Successfully fused Linear+BN layers")
        except Exception as e:
            print(f"Error during fusion: {e}")
        finally:
            self.train(original_mode)

    def forward(self, x):
        """Forward pass with spike train input."""
        # Handle input format - expect spike train [time_steps, batch_size, features]
        if x.dim() == 2:  # Regular input [batch_size, features]
            batch_size = x.size(0)
            x = x.view(batch_size, -1)
            # Convert to proper spike train using Poisson encoding
            spike_train = self._encode_poisson(x, self.time_window)
        else:  # Already spike train format
            spike_train = x
            
        # Quantize input
        spike_train = self.quant(spike_train)
        
        # Use model's training flag instead of separate training_mode
        if self.training:
            return self._forward_training(spike_train)
        else:
            return self._forward_inference(spike_train)

    def _encode_poisson(self, x, num_steps, gain=2.0):
        """Proper Poisson encoding matching AlexNet pattern."""
        # Normalize to [0, 1]
        x_norm = torch.clamp(x, 0, 1)
        x_scaled = x_norm * gain
        
        # Generate Poisson spike trains
        spike_trains = []
        for step in range(num_steps):
            # Poisson process: P(spike) = rate * dt (where dt = 1/num_steps)
            spike_prob = x_scaled / num_steps
            spikes = torch.rand_like(x_scaled) < spike_prob
            spike_trains.append(spikes.float())
        
        return torch.stack(spike_trains, dim=0)  # [time_steps, batch_size, features]

    def _forward_training(self, spike_train):
        """Training forward pass - returns all exit outputs."""
        time_steps, batch_size, features = spike_train.shape
        device = spike_train.device
        
        # Initialize membrane potentials
        mem1 = mem2 = mem3 = mem4 = None
        
        # Accumulate outputs over time
        exit1_acc = torch.zeros(batch_size, self.num_classes, device=device)
        exit2_acc = torch.zeros(batch_size, self.num_classes, device=device)
        final_acc = torch.zeros(batch_size, self.num_classes, device=device)
        
        decay_factor = 0.9
        
        for t in range(time_steps):
            x_t = spike_train[t]  # [batch_size, features]
            
            # Layer 1 + Exit 1
            x_t = self.fc1(x_t)
            x_t = self.bn1(x_t) if hasattr(self, 'bn1') else x_t
            if mem1 is None or mem1.size(0) != batch_size:
                mem1 = torch.zeros_like(x_t, device=device)
            spk1, mem1 = self.lif1(x_t, mem1)
            spk1 = self.dropout1(spk1)
            
            exit1_out = self.exit1(spk1)
            exit1_acc = exit1_acc * decay_factor + exit1_out
            
            # Layer 2 + Exit 2
            x_t = self.fc2(spk1)
            x_t = self.bn2(x_t) if hasattr(self, 'bn2') else x_t
            if mem2 is None or mem2.size(0) != batch_size:
                mem2 = torch.zeros_like(x_t, device=device)
            spk2, mem2 = self.lif2(x_t, mem2)
            spk2 = self.dropout2(spk2)
            
            exit2_out = self.exit2(spk2)
            exit2_acc = exit2_acc * decay_factor + exit2_out
            
            # Final layers
            x_t = self.fc3(spk2)
            x_t = self.bn3(x_t) if hasattr(self, 'bn3') else x_t
            if mem3 is None or mem3.size(0) != batch_size:
                mem3 = torch.zeros_like(x_t, device=device)
            spk3, mem3 = self.lif3(x_t, mem3)
            
            x_t = self.fc4(spk3)
            x_t = self.bn4(x_t) if hasattr(self, 'bn4') else x_t
            if mem4 is None or mem4.size(0) != batch_size:
                mem4 = torch.zeros_like(x_t, device=device)
            spk4, mem4 = self.lif4(x_t, mem4)
            
            final_out = self.fc5(spk4)
            final_acc = final_acc * decay_factor + final_out
        
        # Dequantize outputs
        exit1_final = self.dequant_exit1(exit1_acc)
        exit2_final = self.dequant_exit2(exit2_acc)
        final_final = self.dequant_final(final_acc)
        
        # Return in the expected format: exit_outputs (list), final_output, exit_points
        exit_outputs = [exit1_final, exit2_final]
        return exit_outputs, final_final, None

    def _forward_inference(self, spike_train):
        """Inference forward pass with early exits."""
        time_steps, batch_size, features = spike_train.shape
        device = spike_train.device
        
        # Initialize states
        mem1 = mem2 = mem3 = mem4 = None
        exit1_acc = torch.zeros(batch_size, self.num_classes, device=device)
        exit2_acc = torch.zeros(batch_size, self.num_classes, device=device)
        final_acc = torch.zeros(batch_size, self.num_classes, device=device)
        
        # Track active samples
        active_samples = torch.ones(batch_size, dtype=torch.bool, device=device)
        exit_points = torch.full((batch_size,), fill_value=3, dtype=torch.long, device=device)
        
        decay_factor = 0.9
        
        for t in range(time_steps):
            if not active_samples.any():
                break
                
            x_t = spike_train[t]
            
            # Layer 1 + Exit 1
            x_t = self.fc1(x_t)
            x_t = self.bn1(x_t) if hasattr(self, 'bn1') else x_t
            if mem1 is None or mem1.size(0) != batch_size:
                mem1 = torch.zeros_like(x_t, device=device)
            spk1, mem1 = self.lif1(x_t, mem1)
            spk1 = self.dropout1(spk1)
            
            exit1_out = self.exit1(spk1)
            broadcast_mask = active_samples.unsqueeze(1).expand_as(exit1_acc)
            update_exit1 = exit1_acc * decay_factor + exit1_out
            exit1_acc = torch.where(broadcast_mask, update_exit1, exit1_acc)
            
            # Check Exit 1
            scaled_exit1 = exit1_out / self.temperature1
            conf1 = torch.softmax(scaled_exit1, dim=1).max(dim=1)[0]
            exit_mask1 = (conf1 > self.confidence_thresholds[0]) & active_samples
            active_samples = active_samples & ~exit_mask1
            exit_points[exit_mask1] = 1
            
            if not active_samples.any():
                break
            
            # Layer 2 + Exit 2
            x_t = self.fc2(spk1)
            x_t = self.bn2(x_t) if hasattr(self, 'bn2') else x_t
            if mem2 is None or mem2.size(0) != batch_size:
                mem2 = torch.zeros_like(x_t, device=device)
            spk2, mem2 = self.lif2(x_t, mem2)
            spk2 = self.dropout2(spk2)
            
            exit2_out = self.exit2(spk2)
            broadcast_mask = active_samples.unsqueeze(1).expand_as(exit2_acc)
            update_exit2 = exit2_acc * decay_factor + exit2_out
            exit2_acc = torch.where(broadcast_mask, update_exit2, exit2_acc)
            
            # Check Exit 2
            scaled_exit2 = exit2_out / self.temperature2
            conf2 = torch.softmax(scaled_exit2, dim=1).max(dim=1)[0]
            exit_mask2 = (conf2 > self.confidence_thresholds[1]) & active_samples
            active_samples = active_samples & ~exit_mask2
            exit_points[exit_mask2] = 2
            
            if not active_samples.any():
                break
            
            # Final layers for remaining samples
            x_t = self.fc3(spk2)
            x_t = self.bn3(x_t) if hasattr(self, 'bn3') else x_t
            if mem3 is None or mem3.size(0) != batch_size:
                mem3 = torch.zeros_like(x_t, device=device)
            spk3, mem3 = self.lif3(x_t, mem3)
            
            x_t = self.fc4(spk3)
            x_t = self.bn4(x_t) if hasattr(self, 'bn4') else x_t
            if mem4 is None or mem4.size(0) != batch_size:
                mem4 = torch.zeros_like(x_t, device=device)
            spk4, mem4 = self.lif4(x_t, mem4)
            
            final_out = self.fc5(spk4)
            broadcast_mask = active_samples.unsqueeze(1).expand_as(final_acc)
            update_final = final_acc * decay_factor + final_out
            final_acc = torch.where(broadcast_mask, update_final, final_acc)
        
        # Dequantize outputs
        exit1_final = self.dequant_exit1(exit1_acc)
        exit2_final = self.dequant_exit2(exit2_acc)
        final_final = self.dequant_final(final_acc)
        
        exit_outputs = [exit1_final, exit2_final]
        return exit_outputs, final_final, exit_points.cpu()

    def prepare_for_inference(self, confidence_thresholds=None, rl_agent=None):
        """Prepare model for inference with given thresholds or RL agent."""
        if confidence_thresholds is not None:
            self.confidence_thresholds = confidence_thresholds
            self.rl_agent = None  # Use fixed thresholds
        elif rl_agent is not None:
            self.rl_agent = rl_agent
            # RL agent will override thresholds during inference
