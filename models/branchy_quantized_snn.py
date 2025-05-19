import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate
from torch.ao.quantization import QuantStub, DeQuantStub

class ExitClassifier(nn.Module):
    """Classifier head for early exits in SNN/quantized models."""
    def __init__(self, in_channels, num_classes=10):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(in_channels, num_classes)
        self.fc.qconfig = None  # Explicitly disable quantization for exit classifier (keep FP32)

    def forward(self, x):
        x_pool = self.pool(x)
        x_flat = self.flatten(x_pool)
        return self.fc(x_flat.reshape(x_flat.size(0), -1))

class BranchyQuantizedSNN(nn.Module):
    """
    Dynamic SNN AlexNet with early exits and quantization-aware training support.
    Two early exits and a final exit; supports QAT via QuantStub/DeQuantStub.

    Call self.fuse_bn() before quantization-aware training or torch.ao.quantization.prepare/convert.
    """
    def __init__(self, num_classes=10, time_window=25, beta=0.9, encode_type='rate', threshold=1.0, reset_mechanism='subtract', quantize_spikes=False, debug_print=False):
        super(BranchyQuantizedSNN, self).__init__()
        self.num_classes = num_classes
        self.time_window = time_window
        self.beta = beta
        self.encode_type = encode_type
        self.quantize_spikes = quantize_spikes
        self.debug_print = debug_print
        self.n_exits = 2  # Two early exits
        self.exit_loss_weights = [0.3, 0.3, 0.4]  # Example weights [exit1, exit2, final_exit]

        # Default confidence thresholds for early exits (can be overridden)
        self.confidence_thresholds = [0.7, 0.7]  # Example: [exit1_thresh, exit2_thresh]

        # RL Agent (optional, can be set later)
        self.rl_agent = None # QLearningAgent(n_exits=self.n_exits, n_confidence_bins=10) # Example initialization
        self.training_mode = True # For switching between training and inference behavior

        spike_grad = surrogate.atan()
        # Temperature scaling parameters for early exits
        self.temperature1 = nn.Parameter(torch.ones(1))
        self.temperature2 = nn.Parameter(torch.ones(1))
        # Quantization stubs
        self.quant = QuantStub()
        self.dequant_conv1 = DeQuantStub()
        self.dequant_conv2 = DeQuantStub()
        self.dequant_fc1 = DeQuantStub()
        self.dequant_fc2 = DeQuantStub()
        self.dequant_exit1 = DeQuantStub()
        self.dequant_exit2 = DeQuantStub()
        self.dequant_final = DeQuantStub()
        # First conv block, BatchNorm, Dropout and exit (quantized)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(64)
        self.dropout1 = nn.Dropout(p=0.2)
        # SNN neuron (FP32)
        self.lif1 = snn.Leaky(beta=self.beta, spike_grad=spike_grad)
        self.exit1 = ExitClassifier(64, num_classes)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(64, 192, kernel_size=3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(192)
        self.dropout2 = nn.Dropout(p=0.2)
        self.lif2 = snn.Leaky(beta=self.beta, spike_grad=spike_grad)
        self.exit2 = ExitClassifier(192, num_classes)
        self.pool2 = nn.MaxPool2d(2, 2)
        final_flat_features = 192 * 8 * 8
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(final_flat_features, 512, bias=True)
        self.dropout_fc = nn.Dropout(p=0.2)
        self.lif_fc1 = snn.Leaky(beta=self.beta, spike_grad=spike_grad)
        self.fc2 = nn.Linear(512, num_classes, bias=True)
        self.lif_fc2 = snn.Leaky(beta=self.beta, spike_grad=spike_grad, output=True)

    def fuse_bn(self):
        """Fuses Conv+BN layers for QAT. Ensures model is in eval mode."""
        import torch.ao.quantization
        # Remember the original training mode
        original_mode = self.training
        # Switch to eval mode for fusion
        self.eval()
        try:
            # Perform fusion
            torch.ao.quantization.fuse_modules(self, [['conv1', 'bn1'], ['conv2', 'bn2']], inplace=True)
            print("Successfully fused Conv+BN layers: conv1+bn1, conv2+bn2")
        except Exception as e:
            print(f"Error during fusion: {e}")
        finally:
            # Restore the original training mode
            self.train(original_mode)

    def forward(self, x):
        x = self.quant(x)
        batch_size = x.size(0)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem_fc1 = self.lif_fc1.init_leaky()
        mem_fc2 = self.lif_fc2.init_leaky()
        decay_factor = 0.9
        # Output accumulators for exponential decay
        decayed_exit1 = torch.zeros(batch_size, self.num_classes, device=x.device)
        decayed_exit2 = torch.zeros(batch_size, self.num_classes, device=x.device)
        decayed_final = torch.zeros(batch_size, self.num_classes, device=x.device)
        # Track which samples are still active
        active_samples = torch.ones(batch_size, dtype=torch.bool, device=x.device)
        exit_points = torch.full((batch_size,), fill_value=self.time_window, dtype=torch.long, device=x.device)
        for step in range(self.time_window):
            if not active_samples.any():
                break
            # Optionally adaptive decay: uncomment to enable
            # decay_factor = 0.9 * (1 - step / self.time_window)

            # Conv1 (quantized)
            cur1 = self.conv1(x)
            cur1 = self.dequant_conv1(cur1)
            spk1, mem1 = self.lif1(cur1, mem1)
            try:
                bn1_out = self.bn1(spk1)
            except Exception:
                bn1_out = spk1
            dp1 = self.dropout1(bn1_out)
            exit1_out = self.exit1(dp1)
            # Conv2 (quantized)
            spk1_pooled = self.pool1(spk1)
            q2 = self.quant(spk1_pooled)
            cur2 = self.conv2(q2)
            cur2 = self.dequant_conv2(cur2)
            spk2, mem2 = self.lif2(cur2, mem2)
            try:
                bn2_out = self.bn2(spk2)
            except Exception:
                bn2_out = spk2
            dp2 = self.dropout2(bn2_out)
            exit2_out = self.exit2(dp2)
            # FC branch
            spk2_pooled = self.pool2(spk2)
            flat_spk = self.flatten(spk2_pooled)
            dp_flat = self.dropout_fc(flat_spk)
            q_fc1 = self.quant(dp_flat)
            cur_fc1 = self.fc1(q_fc1)
            cur_fc1 = self.dequant_fc1(cur_fc1)
            spk_fc1, mem_fc1 = self.lif_fc1(cur_fc1, mem_fc1)
            q_fc2 = self.quant(spk_fc1)
            cur_fc2 = self.fc2(q_fc2)
            cur_fc2 = self.dequant_fc2(cur_fc2)
            # --- Apply Exponential Decay Accumulation using torch.where (Out-of-Place) ---
            broadcast_mask = active_samples.unsqueeze(1).expand_as(decayed_exit1)
            update_exit1 = decayed_exit1 * decay_factor + exit1_out
            update_exit2 = decayed_exit2 * decay_factor + exit2_out
            update_final = decayed_final * decay_factor + cur_fc2
            decayed_exit1 = torch.where(broadcast_mask, update_exit1, decayed_exit1)
            decayed_exit2 = torch.where(broadcast_mask, update_exit2, decayed_exit2)
            decayed_final = torch.where(broadcast_mask, update_final, decayed_final)
            # --- End Correction ---

            # --- Modified confidence-based early exit logic to avoid inplace op on autograd-tracked tensors ---
            # Use the model's own confidence_thresholds attribute, which can be set by CLI or defaults.
            current_thresholds = self.confidence_thresholds 
            
            # Clone active_samples for safe inplace modification
            active_samples_for_exit = active_samples.clone()
            # Exit 1
            scaled_exit1_out = exit1_out / self.temperature1
            conf1 = torch.softmax(scaled_exit1_out, dim=1).max(dim=1)[0]
            exit_mask1 = (conf1 > current_thresholds[0]) & active_samples_for_exit
            active_samples_for_exit[exit_mask1] = False
            exit_points[exit_mask1] = 1  # Exit index 1
            # Exit 2 (for samples still active)
            scaled_exit2_out = exit2_out / self.temperature2
            conf2 = torch.softmax(scaled_exit2_out, dim=1).max(dim=1)[0]
            exit_mask2 = (conf2 > current_thresholds[1]) & active_samples_for_exit
            active_samples_for_exit[exit_mask2] = False
            exit_points[exit_mask2] = 2  # Exit index 2
            # Update active_samples for next iteration only after all uses in this iteration are done
            active_samples = active_samples_for_exit

        # Dequantize outputs
        dequant_exit1 = self.dequant_exit1(decayed_exit1)
        dequant_exit2 = self.dequant_exit2(decayed_exit2)
        dequant_final = self.dequant_final(decayed_final)
        exit_outputs = [dequant_exit1, dequant_exit2]
        return exit_outputs, dequant_final, exit_points.cpu()