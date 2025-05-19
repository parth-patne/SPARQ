# AlexNet-QDSNN Project Structure & Workflow (Comprehensive Guide)

This document explains the **entire project structure**, workflow, and key decisions made during the development of the AlexNet-QDSNN codebase. It is intended to ensure nothing is forgotten and to serve as a reference for future work, thesis writing, or onboarding collaborators.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Directory Structure](#directory-structure)
3. [Model Types Implemented](#model-types-implemented)
4. [Training & Quantization Pipelines](#training--quantization-pipelines)
5. [Evaluation & Logging](#evaluation--logging)
6. [Visualization](#visualization)
7. [Key Implementation Details](#key-implementation-details)
8. [Major Fixes, Blockers, and Solutions](#major-fixes-blockers-and-solutions)
9. [How to Reproduce Results](#how-to-reproduce-results)
10. [References & Further Reading](#references--further-reading)

---

## 1. Project Overview
- **Goal:**
    - Develop, quantize, and evaluate Spiking Neural Networks (SNNs), Artificial Neural Networks (ANNs), and Dynamic/Early-Exit models based on AlexNet for CIFAR-10.
    - Enable fair, robust comparison of accuracy, energy, and operation counts for all model types.
    - Support quantization-aware training (QAT) for both ANN and SNN models.
    - Provide clear CSV logs and publication-quality visualizations for all metrics.

---

## 2. Directory Structure
```
AlexNet-Clean/
├── models/                  # All model definitions (ANN, SNN, quantized, branchy)
│   ├── alexnet.py           # Standard ANN AlexNet
│   ├── alexnet_snn.py       # Spiking AlexNet (SNN)
│   ├── branchy_models.py    # Early-exit/dynamic models
│   ├── branchy_quantized_snn.py # Quantized dynamic SNN (branchy)
│   ├── quantized_snn_alexnet.py # 8-bit quantized SNN AlexNet (QAT)
│   └── ...
├── snn_cifar10/             # SNN-specific scripts and models for CIFAR-10
├── results/
│   ├── logs/                # CSV logs for all evaluations
│   └── plots/               # Generated plots (energy, accuracy, etc.)
├── data/                    # CIFAR-10 data (not tracked in git)
├── train.py                 # General training script for most models
├── train_quantized_snn_alexnet.py # QAT training script for quantized SNN
├── evaluate.py              # General evaluation script
├── evaluate_quantized_snn.py      # Evaluation for quantized SNN AlexNet
├── visualize.py             # Plotting and visualization script
├── utils.py                 # Utility functions (MAC/AC counting, energy, etc.)
├── config.py                # Configuration settings
├── requirements.txt         # Python dependencies
├── README.md                # Main project README
└── PROJECT_STRUCTURE.md     # This comprehensive structure & workflow guide
```

---

## 3. Model Types Implemented
- **Standard AlexNet (ANN):** Baseline model for comparison.
- **Branchy/Dynamic AlexNet:** Early-exit model using Q-learning for dynamic inference.
- **SNN AlexNet:** Spiking version using snnTorch, with custom thresholds and surrogate gradients.
- **Quantized Dynamic SNN (BranchyQuantizedSNN):** Dynamic SNN supporting quantization-aware training and early exits.
- **Quantized SNN AlexNet:** 8-bit quantized SNN AlexNet using PyTorch QAT (added in latest work).

---

## 4. Training & Quantization Pipelines

### A. Standard/Branchy/ANN Models
- Use `train.py` with appropriate `--model` argument.
- Early-exit models use a Q-learning agent to learn confidence thresholds for exits.

### B. SNN AlexNet
- Trained using SNN-specific scripts (`train_fp32_snn_alexnet.py`, etc.).
- Uses snnTorch LIF neurons and surrogate gradients.

### C. Quantized Models (QAT)
- **Quantized Dynamic SNN:** Trained with QAT via `train.py` and `run_two_phase_train.sh`.
- **Quantized SNN AlexNet:**
    - Implemented in `models/quantized_snn_alexnet.py`.
    - Training script: `train_quantized_snn_alexnet.py`.
    - Uses `QuantStub`/`DeQuantStub`, PyTorch QAT hooks, and direct spike encoding.
    - Handles tuple outputs from SNN layers for compatibility.

---

## 5. Evaluation & Logging
- **General evaluation:** `evaluate.py` for most models.
- **SNN/Quantized SNN evaluation:** `evaluate_snn.py` and `evaluate_quantized_snn.py`.
- **Metrics logged:**
    - Accuracy
    - Inference time
    - Operation counts (MACs for ANN/Quantized, ACs for SNN)
    - Memory accesses
    - Theoretical and measured energy
    - Projected neuromorphic energy
- **CSV logs:** Saved in `results/logs/`, one per model (e.g., `snn_standard_alexnet_eval.csv`, `snn_quantized_alexnet_eval.csv`)

---

## 6. Visualization
- **Script:** `visualize.py`
- **Plots generated:**
    - Accuracy vs. inference time
    - Energy consumption (measured/theoretical)
    - Operation counts (MACs/ACs)
    - Memory accesses
    - Power consumption
    - Projected neuromorphic energy
    - SyOps (spike operations)
- **All plots saved in:** `results/plots/`

---

## 7. Key Implementation Details
- **Operation Counting:**
    - `count_mac_operations` and `count_ac_operations` in `utils.py`.
    - Ensures fair comparison between MAC-based and spike-based models.
- **Energy Calculation:**
    - `calculate_theoretical_energy` uses operation counts and memory accesses.
    - Projected neuromorphic energy is also computed for SNNs.
- **Q-Learning for Early Exits:**
    - Q-learning agent learns optimal thresholds for dynamic/branchy models.
    - Thresholds are saved and loaded as part of the evaluation pipeline.
- **Quantization:**
    - QAT implemented for both dynamic and static SNNs.
    - Handles tuple outputs in SNNs for quantization compatibility.
- **Data Handling:**
    - Uses torchvision datasets (CIFAR-10).
    - Large data files are excluded from git and handled via `.gitignore`.

---

## 8. Major Fixes, Blockers, and Solutions
- **Large file push errors:**
    - Resolved by removing large files (e.g., CIFAR-10 archive, agent checkpoints) from git history.
- **Operation counting bugs:**
    - Fixed batch size handling and ensured robust counting for all model types.
- **Energy metric issues:**
    - Corrected theoretical energy calculations for quantized models.
- **Tuple output errors in SNN quantization:**
    - Added recursive unwrapping logic to handle tuple outputs in quantized SNN forward passes.
- **Backward graph errors:**
    - Ensured correct placement of loss, backward, and optimizer steps to avoid PyTorch graph reuse errors.
- **Visualization bugs:**
    - Patched CSV loading and plotting logic for correct model categorization and metric display.

---

## 9. How to Reproduce Results

### **A. Train Models**
```bash
# Train standard AlexNet
python train.py --model standard_alexnet --epochs 100 --batch_size 128 --lr 0.01 --output_model results/standard_alexnet.pth

# Train SNN AlexNet (FP32)
python train_fp32_snn_alexnet.py

# Train quantized SNN AlexNet (QAT)
python train_quantized_snn_alexnet.py
```

### **B. Evaluate Models**
```bash
# Evaluate standard AlexNet
python evaluate.py --model standard_alexnet --model_path results/standard_alexnet.pth

# Evaluate SNN AlexNet
python evaluate_snn.py --weights results/snn_alexnet_fp32.pth

# Evaluate quantized SNN AlexNet
python evaluate_quantized_snn.py

# Evaluate Quantized Dynamic SNN (QDSNN)
python3 evaluate.py --model branchy_quantized_snn --model_path branchy_quantized_snn_int8_rl_int8.pth --agent_path results/rl_agent.pkl

# Evaluate SNN with SpikingJelly conversion
python snn_cifar10/convert_with_spikingjelly.py --ann_checkpoint results/standard_alexnet.pth --time_steps 200 --batch_size 128 --calib_batch_size 128 --mode '99.9%' --momentum 1.0
```

**Notes:**
- The `branchy_quantized_snn` evaluation uses a trained RL agent for dynamic early-exit decisions and the quantized model checkpoint.
- The SpikingJelly conversion script converts an ANN checkpoint to an SNN using advanced calibration and can be used for further SNN experiments or benchmarking.


### **C. Generate Visualizations**
```bash
python visualize.py
```

All results and plots will be in `results/logs/` and `results/plots/`.

---

## 10. Key Formulas Used in This Project

This section summarizes the main formulas implemented and used throughout the codebase for evaluation, comparison, and reporting of results. All formulas are written in plain text for clarity.

### **1. Accuracy**
- **Top-1 Accuracy:**

  Accuracy = (Number of correct predictions) / (Total number of samples)

### **2. MACs and ACs (Operation Counts)**
- **Multiply-Accumulate Operations (MACs):**
  - For convolutional layers:

    MACs = Input Channels × Output Channels × Kernel Height × Kernel Width × Output Height × Output Width

  - For fully connected layers:

    MACs = Input Features × Output Features

- **Accumulate Operations (ACs, for SNNs):**
  - Typically counted as one addition per synaptic event (spike received).
  - For spike-based layers:

    ACs = Number of spikes × Fan-in

### **3. Memory Accesses**
- **Total Memory Accesses:**

  Memory Accesses = Number of Reads + Number of Writes

- Counted per layer, summed over all layers.

### **4. Theoretical Energy Consumption**
- **General Formula:**

  E_total = (E_MAC × MACs) + (E_AC × ACs) + (E_mem × Memory Accesses)

  Where:
    - E_MAC = Energy per MAC operation (e.g., 3.1 pJ for 45nm CMOS)
    - E_AC = Energy per AC operation (e.g., 0.1 pJ)
    - E_mem = Energy per memory access (e.g., 640 fJ)

### **5. Inference Time**
- **Average Inference Time per Sample:**

  Mean Inference Time = Total Inference Time / Number of Samples

### **6. Q-Learning (Dynamic/Early-Exit Models)**
- **Q-Value Update:**

  Q(s, a) = Q(s, a) + α × [r + γ × max_a' Q(s', a') - Q(s, a)]

  Where:
    - α = learning rate
    - γ = discount factor
    - r = reward

### **7. Spike Encoding (Direct Encoding)**
- **Direct Encoding:**
  - For T time steps, input image x is repeated T times:

    spike_train[t] = x    for all t in [0, T-1]

---

## 11. References & Further Reading
- [PyTorch Quantization Documentation](https://pytorch.org/docs/stable/quantization.html)
- [snnTorch Documentation](https://snntorch.readthedocs.io/)
- [Original AlexNet Paper](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)
- [Dynamic/Early-Exit Neural Networks](https://arxiv.org/abs/1709.05373)

---

**This document should be updated as new features, fixes, or workflows are added!**
