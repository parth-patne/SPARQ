
import numpy as np

E_MEM_J_PER_BYTE_DDR3_45NM = 4e-12  # 4 pJ/Byte 

E_MAC_32BIT_J = 4.6e-12  # Energy for a 32-bit floating-point Multiply-Accumulate
E_MAC_8BIT_J = 0.2e-12   # Energy for an 8-bit integer Multiply-Accumulate  
E_AC_8BIT_J = 0.03e-12   # Energy for an 8-bit integer Accumulate 

E_MEM_J_PER_BYTE = E_MEM_J_PER_BYTE_DDR3_45NM

E_AC_NEUROMORPHIC_J = 0.01e-12     # 0.01 pJ per AC
E_MEM_NEUROMORPHIC_J_PER_BYTE = 2e-12  # 2 pJ per Byte 

config = {
    "dataset": "MNIST",
    "num_classes": 10,
    "image_size": (1, 28, 28),  
    "batch_size": 128,
    "test_batch_size": 1000,
    
    "epochs": 20,
    "learning_rate": 0.001,
    "weight_decay": 1e-4,
    "momentum": 0.9,
    "early_stopping_patience": 10,
    
    "snn": {
        "beta": 0.95,           
        "threshold": 1.0,       
        "spike_grad": "ATan",   
        "reset_mechanism": "subtract"
    },
    
    "conversion": {
        "calibration_samples": 1000,
        "momentum": 1.0,
        "mode": "99.9%"
    },
    
    "num_steps": 32,   
    
    "quantization": {
        "bits": 8,
        "backend": "fbgemm",  
        "calibration_batches": 10,
        "qconfig_strategy": "default"
    },
    
    "hardware_constants": {
        "a100": {
            "energy_per_mac": E_MAC_32BIT_J,  # 4.6 pJ per MAC
            "energy_per_spike": 0.1e-12,      # 0.1 pJ per spike
            "energy_per_ac": E_AC_8BIT_J,     # 0.03 pJ per AC
            "energy_per_mem_access": E_MEM_J_PER_BYTE,  # 4 pJ per Byte
            "gpu_flops": 312e12  # 312 TFLOPS (FP32)
        },
        "v100": {
            "energy_per_mac": E_MAC_32BIT_J,  # 4.6 pJ per MAC
            "energy_per_spike": 0.1e-12,      # 0.1 pJ per spike
            "energy_per_ac": E_AC_8BIT_J,     # 0.03 pJ per AC
            "energy_per_mem_access": E_MEM_J_PER_BYTE,  # 4 pJ per Byte
            "gpu_flops": 125e12  # 125 TFLOPS (FP32)
        },
        "rtx3090": {
            "energy_per_mac": E_MAC_32BIT_J,  # 4.6 pJ per MAC
            "energy_per_spike": 0.1e-12,      # 0.1 pJ per spike
            "energy_per_ac": E_AC_8BIT_J,     # 0.03 pJ per AC
            "energy_per_mem_access": E_MEM_J_PER_BYTE,  # 4 pJ per Byte
            "gpu_flops": 35.6e12  # 35.6 TFLOPS (FP32)
        },
        "neuromorphic": {
            "energy_per_mac": 10.0e-12, # 10 pJ per MAC 
            "energy_per_spike": 0.01e-12, # 0.01 pJ per spike 
            "energy_per_ac": 0.01e-12,    # 0.01 pJ per AC 
            "energy_per_mem_access": 2e-12, # 2 pJ per Byte 
            "gpu_flops": 5e12  # 5 TFLOPS (less relevant)
        }
    },
    
    "hardware_profile": "a100",
    
    "early_exit": {
        "threshold_1": 0.9,   # Confidence threshold for first exit
        "threshold_2": 0.8,   # Confidence threshold for second exit
        "use_temperature_scaling": True,
        "temperature_1": 1.0,
        "temperature_2": 1.0
    },
    
    "rl": {
        "n_confidence_bins": 10,
        "learning_rate": 0.1,
        "epsilon": 0.1,
        "gamma": 0.95,
        "episodes": 1000
    },
    
    "data_path": "./data",
    "results_path": "./results",
    "logs_path": "./results/logs",
    "plots_path": "./results/plots",
    
    "models": {
        "lenet": {
            "type": "LeNet",
            "input_size": (1, 28, 28),
            "num_classes": 10
        },
        "snn_lenet": {
            "type": "SNNLeNet", 
            "input_size": (1, 28, 28),
            "num_classes": 10,
            "time_steps": 32
        },
        "branchy_lenet": {
            "type": "BranchyLeNet",
            "input_size": (1, 28, 28),
            "num_classes": 10,
            "num_exits": 2
        }
    },
    
    "visualization": {
        "dpi": 300,
        "figsize": (12, 8),
        "style": "seaborn-v0_8",
        "colors": {
            "standard": "#1f77b4",
            "snn": "#ff7f0e", 
            "quantized": "#2ca02c",
            "branchy": "#d62728",
            "dynamic": "#9467bd"
        }
    },
    
    "logging": {
        "level": "INFO",
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        "file": "lenet_experiments.log"
    }
}