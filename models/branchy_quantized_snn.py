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

    def forward(self, x):
        x_pool = self.pool(x)
        x_flat = self.flatten(x_pool)
        return self.fc(x_flat.reshape(x_flat.size(0), -1))

class BranchyQuantizedSNN(nn.Module):
    """
    Dynamic SNN AlexNet with early exits and quantization-aware training support.
    Two early exits and a final exit; supports QAT via QuantStub/DeQuantStub.
    """
    def __init__(self, num_classes=10, time_window=25, beta=0.9):
        super().__init__()
        self.num_classes = num_classes
        self.time_window = time_window
        self.beta = beta
        # Number of early exits
        self.n_exits = 2
        spike_grad = surrogate.atan()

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

    def forward(self, x):
        x = self.quant(x)
        batch_size = x.size(0)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem_fc1 = self.lif_fc1.init_leaky()
        mem_fc2 = self.lif_fc2.init_leaky()
        exit1_outputs_over_time = []
        exit2_outputs_over_time = []
        final_logits_over_time = []  # collect FC2 logits
        for step in range(self.time_window):
            # Conv1 (quantized)
            cur1 = self.conv1(x)
            cur1 = self.dequant_conv1(cur1)
            # SNN neuron (FP32)
            spk1, mem1 = self.lif1(cur1, mem1)
            # Apply BatchNorm + Dropout before early exit 1 (skip if quantized BN unsupported)
            try:
                bn1_out = self.bn1(spk1)
            except Exception:
                bn1_out = spk1
            dp1 = self.dropout1(bn1_out)
            exit1_out = self.exit1(dp1)
            exit1_outputs_over_time.append(exit1_out)
            spk1_pooled = self.pool1(spk1)
            # Conv2 (quantized)
            q2 = self.quant(spk1_pooled)
            cur2 = self.conv2(q2)
            cur2 = self.dequant_conv2(cur2)
            spk2, mem2 = self.lif2(cur2, mem2)
            # Apply BatchNorm + Dropout before early exit 2 (skip if quantized BN unsupported)
            try:
                bn2_out = self.bn2(spk2)
            except Exception:
                bn2_out = spk2
            dp2 = self.dropout2(bn2_out)
            exit2_out = self.exit2(dp2)
            exit2_outputs_over_time.append(exit2_out)
            spk2_pooled = self.pool2(spk2)
            flat_spk = self.flatten(spk2_pooled)
            # Apply Dropout before FC1
            dp_flat = self.dropout_fc(flat_spk)
            # FC1 (quantized) on dropped-out features
            q_fc1 = self.quant(dp_flat)
            cur_fc1 = self.fc1(q_fc1)
            cur_fc1 = self.dequant_fc1(cur_fc1)
            spk_fc1, mem_fc1 = self.lif_fc1(cur_fc1, mem_fc1)
            # FC2 (quantized)
            q_fc2 = self.quant(spk_fc1)
            cur_fc2 = self.fc2(q_fc2)
            cur_fc2 = self.dequant_fc2(cur_fc2)
            # Record raw logits for final classification
            final_logits_over_time.append(cur_fc2)
            lif_fc2_out = self.lif_fc2(cur_fc2, mem_fc2)
            mem_fc2 = lif_fc2_out[1] if isinstance(lif_fc2_out, tuple) else lif_fc2_out
        # Average over time
        avg_exit1_output = torch.mean(torch.stack(exit1_outputs_over_time, dim=0), dim=0)
        avg_exit2_output = torch.mean(torch.stack(exit2_outputs_over_time, dim=0), dim=0)
        avg_fc2_logits = torch.mean(torch.stack(final_logits_over_time, dim=0), dim=0)
        # Dequantize outputs
        dequant_exit1 = self.dequant_exit1(avg_exit1_output)
        dequant_exit2 = self.dequant_exit2(avg_exit2_output)
        dequant_final = self.dequant_final(avg_fc2_logits)
        exit_outputs = [dequant_exit1, dequant_exit2]
        return exit_outputs, dequant_final
