"""
Configuration settings for the AlexNet project.
"""

config = {
    # Data settings
    "data_dir": "data",
    "input_size": (3, 32, 32),  # CIFAR-10 image size
    "num_classes": 10,
    
    # Training settings
    "batch_size": 128,
    "test_batch_size": 128,
    "learning_rate": 0.005,   # Moderately reduced LR for stability
    "weight_decay": 1e-4,
    "num_epochs": 30,        # Extended pretrain epochs
    "mixup_alpha": 0.0,      # Disable MixUp for SNN baseline
    "early_stopping_patience": 10,
    
    # SNN settings
    "num_steps": 150,  # Increased time window for stronger temporal integration
    "beta": 0.85,     # Slower decay to improve spike accumulation
    "thresholds": [0.4, 0.8],  # Updated RL early-exit thresholds
    
    # RL agent settings
    "rl_agent_type": "q_learning",  # Switch to Q-learning
    "rl_learning_rate": 0.005,       # Increased RL learning rate
    "rl_discount_factor": 0.95,      # Moderate discounting
    "rl_exploration_rate": 0.5,      # Increased exploration
    "rl_exploration_decay": 0.995,
    "rl_min_exploration_rate": 0.01,
    "rl_memory_size": 10000,
    "rl_batch_size": 64,
    "rl_target_update_freq": 10,
    "rl_reward_weights": {
        "accuracy": 3.0,      # Stronger accuracy signal
        "energy_saved": 0.3,
        "penalty_incorrect": -2.0
    },
    
    # Quantization settings
    "qat_learning_rate": 5e-05,  # Lower QAT LR
    "qat_num_epochs": 30,        # Extended QAT epochs
    "ptq_calibration_batches": 100,  # Increased from 20
    
    # Hardware constants for different profiles
    "hardware_profile": "nvidia_a100",  # Default hardware profile
    "hardware_constants": {
        "default": {
            "energy_per_mac": 4.6e-12,  # 4.6 pJ per MAC
            "energy_per_spike": 1.2e-12,  # 1.2 pJ per spike
            "gpu_flops": 10e12  # 10 TFLOPS
        },
        "nvidia_a100": {
            "energy_per_mac": 2.5e-12,  # 2.5 pJ per MAC
            "energy_per_spike": 0.8e-12,  # 0.8 pJ per spike
            "gpu_flops": 19.5e12  # 19.5 TFLOPS
        },
        "neuromorphic": {
            "energy_per_mac": 10.0e-12,  # 10 pJ per MAC
            "energy_per_spike": 0.1e-12,  # 0.1 pJ per spike
            "gpu_flops": 5e12  # 5 TFLOPS
        }
    }
}
