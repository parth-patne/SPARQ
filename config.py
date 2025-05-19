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
            "energy_per_mac": 10.0e-12, # 10 pJ per MAC (less relevant for SNNs)
            "energy_per_spike": 0.1e-12, # 0.1 pJ per spike (0.1e-12 J)
            "energy_per_ac": 0.1e-12,    # 0.1 pJ per AC (0.1e-12 J) - Added
            "energy_per_mem_access": 0.2e-12, # 0.2 pJ per Byte Access (0.2e-12 J) - Added, placeholder
            "gpu_flops": 5e12  # 5 TFLOPS (less relevant)
        }
    },
    "E_AC_PAPER_J": 0.1e-12,  # 0.1 pJ, Energy per AC from DDECS paper (TABLE I, INT ADD/ACC)

    # Training SNN configurations
    "snn_train_batch_size": 128
}

# Hardware-specific energy constants (example values)
# These are illustrative and should be based on actual hardware specs or literature.
# Values from Horowitz, M. (2014). ISSCC. (Table I in the DDECS paper refers to this for MAC/AC)
# Energy in Joules (pJ = 1e-12 J)
# For 45nm CMOS technology (as per Table I of the DDECS paper & Horowitz ref [17])
E_INT_ADD_45NM_J = 0.1e-12  # Integer ADD operation
E_INT_MUL_45NM_J = 3.1e-12  # Integer MUL operation
E_INT_MAC_45NM_J = 3.2e-12  # Integer MAC (MUL + ADD) operation

E_FP_ADD_45NM_J = 0.9e-12   # Floating Point ADD operation
E_FP_MUL_45NM_J = 3.7e-12   # Floating Point MUL operation
E_FP_MAC_45NM_J = 4.6e-12   # Floating Point MAC (MUL + ADD) operation

# Memory access energy (example, highly dependent on memory type, hierarchy, and access patterns)
# Let's use a value from a common reference or make it configurable
# From Han et al., "EIE: Efficient Inference Engine on Compressed Deep Neural Network" (for 45nm, DDR3)
# Access energy for 32-bit word (4 Bytes) can be ~5 pJ for DRAM.
# Or from "Learning both Weights and Connections for Efficient Neural Networks" - SRAM access is much lower.
# The DDECS paper mentions (640e-12 J) / 4.0 for ANN memory access.
E_MEM_J_PER_BYTE_DDR3_45NM = (640e-12) / 4.0 # This is 160 pJ/Byte

# Configuration dictionary for hardware constants for easier access
hardware_constants = {
    "45nm_cmos": {
        "E_INT_ADD_J": E_INT_ADD_45NM_J,
        "E_INT_MUL_J": E_INT_MUL_45NM_J,
        "E_INT_MAC_J": E_INT_MAC_45NM_J,
        "E_FP_ADD_J": E_FP_ADD_45NM_J,
        "E_FP_MUL_J": E_FP_MUL_45NM_J,
        "E_FP_MAC_J": E_FP_MAC_45NM_J,
        "E_MEM_J_PER_BYTE": E_MEM_J_PER_BYTE_DDR3_45NM,
        "E_AC_SNN_PAPER_J": 0.1e-12 # Explicitly mirroring for paper's SNN AC cost
    },
    "neuromorphic_generic": { # Example for a hypothetical low-power neuromorphic chip
        "energy_per_spike_J": 0.1e-12, # Example: 0.1 pJ per spike event (computation + communication)
        "energy_per_synaptic_op_J": 0.01e-12, # If synaptic ops are separate
        "energy_per_mem_access_J": 0.2e-12 # Example: very low energy for local memory access
    }
}

# Add hardware_constants to the main config dictionary
config["hardware_constants"] = hardware_constants

# You can then access these like: config["hardware_constants"]["45nm_cmos"]["E_INT_MAC_J"]
# Or directly: config["E_AC_PAPER_J"]

# Ensure all existing keys in the original config dictionary are preserved.
# The edit assumes 'config = {' is the main dictionary.
# If it's structured differently, the edit needs to be adjusted.
