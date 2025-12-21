import torch
import torch.nn as nn
from torch.ao.quantization import QuantStub, DeQuantStub, get_default_qat_qconfig, prepare_qat, convert
import snntorch as snn
from snntorch import surrogate

# Import the original SNN LeNet
from models.lenet_snn import LeNetSNN

class QuantizedSNNLeNet(nn.Module):
    """
    Hybrid Quantized SNN LeNet: Conv/Linear layers quantized to INT8, LIF spiking layers in FP32.
    Supports QAT and threshold recalibration.
    Uses explicit state management for all LIF layers (init_hidden=False).
    """
    def __init__(self, num_classes=10, beta=0.95, thresholds=None, time_steps=8):
        super().__init__()
        self.beta = beta
        self.thresholds = thresholds
        self.time_steps = time_steps
        spike_grad = surrogate.atan()
        self.quant = QuantStub()
        self.dequant = DeQuantStub()
        
        # --- Features as ModuleList for explicit state ---
        self.features_seq = nn.ModuleList([
            nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=2),    # 0
            nn.BatchNorm2d(6),                                      # 1
            snn.Leaky(beta=beta, threshold=(thresholds.get('features.2', 1.0) if thresholds else 1.0), 
                     spike_grad=spike_grad, init_hidden=False, reset_mechanism='subtract'), # 2
            nn.AvgPool2d(2, 2),                                     # 3
            nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0),   # 4
            nn.BatchNorm2d(16),                                     # 5
            snn.Leaky(beta=beta, threshold=(thresholds.get('features.6', 1.0) if thresholds else 1.0), 
                     spike_grad=spike_grad, init_hidden=False, reset_mechanism='subtract'), # 6
            nn.AvgPool2d(2, 2),                                     # 7
        ])
        
        self.classifier_seq = nn.ModuleList([
            nn.Flatten(),                                           # 0
            nn.Linear(16 * 5 * 5, 120),                             # 1
            nn.BatchNorm1d(120),                                    # 2
            snn.Leaky(beta=beta, threshold=(thresholds.get('classifier.3', 1.0) if thresholds else 1.0), 
                     spike_grad=spike_grad, init_hidden=False, reset_mechanism='subtract'), # 3
            nn.Linear(120, 84),                                     # 4
            nn.BatchNorm1d(84),                                     # 5
            snn.Leaky(beta=beta, threshold=(thresholds.get('classifier.6', 1.0) if thresholds else 1.0), 
                     spike_grad=spike_grad, init_hidden=False, reset_mechanism='subtract'), # 6
            nn.Linear(84, num_classes),                             # 7
        ])

    def forward(self, spike_train):
        # Explicitly initialize membrane states for all LIF layers
        mem = []
        for idx, layer in enumerate(self.features_seq):
            if isinstance(layer, snn.Leaky):
                mem.append(layer.init_leaky())
            else:
                mem.append(None)
        
        mem_cls = []
        for idx, layer in enumerate(self.classifier_seq):
            if isinstance(layer, snn.Leaky):
                mem_cls.append(layer.init_leaky())
            else:
                mem_cls.append(None)
        
        mem_out_rec = []
        for t in range(self.time_steps):
            x = spike_train[t]
            x = self.quant(x)
            
            for i, layer in enumerate(self.features_seq):
                if isinstance(layer, snn.Leaky):
                    x, mem[i] = layer(x, mem[i])
                else:
                    x = layer(x)
            
            for i, layer in enumerate(self.classifier_seq):
                if isinstance(layer, snn.Leaky):
                    x, mem_cls[i] = layer(x, mem_cls[i])
                else:
                    x = layer(x)
            
            mem_out_rec.append(x)
        
        mem_out = torch.stack(mem_out_rec, dim=0)
        mem_out = self.dequant(mem_out)
        return mem_out


# --- QAT Preparation Example ---
def prepare_quantized_snn_lenet_for_qat(model):
    """
    Prepares the Quantized SNN LeNet for quantization-aware training (QAT).
    """
    model.qconfig = get_default_qat_qconfig('fbgemm')
    prepare_qat(model, inplace=True)
    return model

# --- Conversion Example ---
def convert_quantized_snn_lenet(model):
    """
    Converts the QAT-trained Quantized SNN LeNet to a quantized model for inference.
    """
    convert(model.eval(), inplace=True)
    return model