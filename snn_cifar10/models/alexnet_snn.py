import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

class AlexNetSNN(nn.Module):
    """
    Spiking version of AlexNet for CIFAR-10 using Leaky IF neurons.
    Thresholds dict maps string module names to float thresholds.
    """
    def __init__(self, thresholds, beta=0.95, time_steps=4):
        super(AlexNetSNN, self).__init__()
        self.time_steps = time_steps
        spike_grad = surrogate.atan()
        # Feature extraction layers: Conv -> BN -> LIF -> AvgPool
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            snn.Leaky(beta=beta, threshold=thresholds.get('features.1', 1.0), spike_grad=spike_grad, init_hidden=True, reset_mechanism='subtract'),
            nn.AvgPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            snn.Leaky(beta=beta, threshold=thresholds.get('features.4', 1.0), spike_grad=spike_grad, init_hidden=True, reset_mechanism='subtract'),
            nn.AvgPool2d(kernel_size=2, stride=2),

            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.BatchNorm2d(384),
            snn.Leaky(beta=beta, threshold=thresholds.get('features.7', 1.0), spike_grad=spike_grad, init_hidden=True, reset_mechanism='subtract'),

            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            snn.Leaky(beta=beta, threshold=thresholds.get('features.9', 1.0), spike_grad=spike_grad, init_hidden=True, reset_mechanism='subtract'),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            snn.Leaky(beta=beta, threshold=thresholds.get('features.11', 1.0), spike_grad=spike_grad, init_hidden=True, reset_mechanism='subtract'),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        # Classifier: Flatten -> (Dropout)-> Linear -> LIF -> ... -> Linear
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.5),
            nn.Linear(256 * 4 * 4, 4096),
            snn.Leaky(beta=beta, threshold=thresholds.get('classifier.2', 1.0), spike_grad=spike_grad, init_hidden=True, reset_mechanism='subtract'),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            snn.Leaky(beta=beta, threshold=thresholds.get('classifier.5', 1.0), spike_grad=spike_grad, init_hidden=True, reset_mechanism='subtract'),
            nn.Linear(4096, 10),  # num_classes=10
        )

    def forward(self, spike_train):
        """Simulate over time steps and return membrane potentials per step."""
        device = spike_train.device
        mem_out = []
        for t in range(self.time_steps):
            x = spike_train[t].to(device)
            x = self.features(x)
            x = self.classifier(x)
            mem_out.append(x)
        # [time, batch, classes]
        mem_out = torch.stack(mem_out, dim=0)
        return mem_out
