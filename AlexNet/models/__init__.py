"""
AlexNet Models for SPARQ Framework

This module contains all AlexNet model variants:
- AlexNet: Standard ANN baseline
- AlexNetSNN: Spiking Neural Network version
- QuantizedSNNAlexNet: Quantized SNN with INT8 weights
- BranchyAlexNet: Early-exit architecture
- BranchyQuantizedSNNAlexNet: Full QDSNN with RL-guided exits
"""

from .alexnet import AlexNet
from .alexnet_snn import AlexNetSNN
from .alexnet_qcfs import AlexNetQCFS
from .quantized_snn_alexnet import QuantizedSNNAlexNet
from .branchy_models import BranchyAlexNet
from .branchy_quantized_snn import BranchyQuantizedSNNAlexNet
from .rl_environment import RLEnvironment

__all__ = [
    'AlexNet',
    'AlexNetSNN',
    'AlexNetQCFS',
    'QuantizedSNNAlexNet',
    'BranchyAlexNet',
    'BranchyQuantizedSNNAlexNet',
    'RLEnvironment',
]
