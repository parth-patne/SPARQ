# Quantization Gotchas & Lessons Learned (BranchyQuantizedSNN)

This file summarizes the key pitfalls, bugs, and lessons learned so far in developing, quantizing, and evaluating the BranchyQuantizedSNN codebase. Follow these to avoid repeating common mistakes!

---

## 1. Quantization Configuration Must Match Backend
- **FBGEMM (default for x86/CPU, often used for CUDA quantized ops) expects activations as `quint8` (unsigned, affine), NOT `qint8` (signed, symmetric).**
    - Using `qint8` for activations causes runtime errors: `Expected activation data type QUInt8 but got QInt8`.
    - Always set activation observer to `dtype=torch.quint8, qscheme=torch.per_tensor_affine` in both training and evaluation.

## 2. QAT Must Start from a Well-Trained FP32 Model
- **Never run QAT (Quantization-Aware Training) from scratch/random weights.**
    - Always pretrain the model in FP32 for sufficient epochs first.
    - QAT should load the pretrained FP32 weights as its starting point.

## 3. QAT Requires Sufficient Epochs
- **1-epoch QAT is NOT enough.**
    - Low accuracy and no early exits are signs of insufficient adaptation to quantization noise.
    - Use at least 20–50 epochs for QAT; more for harder datasets/models.

## 4. INT8 Model Loading Order Matters
- **Do not dequantize INT8 models for evaluation.**
    - Prepare and convert the model structure for quantization BEFORE loading the quantized state_dict.
    - Loading quantized weights into a non-quantized model or vice versa causes errors or bad accuracy.

## 5. Segfaults on CUDA, Not CPU
- **If you hit a segmentation fault running INT8 inference on GPU, test on CPU.**
    - If CPU works but CUDA segfaults, the issue is likely with PyTorch quantized CUDA kernels (sometimes triggered by bad quantization stats from insufficient QAT).
    - Proper QAT and correct quantization config usually resolve this.

## 6. Always Match QConfig in Training and Evaluation
- **The quantization config (QConfig) in `train.py` and `evaluate.py` must be identical.**
    - Mismatched configs will cause loading errors or silent accuracy loss.

## 7. Early Exit Thresholds Depend on Model Confidence
- **If all samples exit at the final exit, confidence thresholds are too high or the model is poorly trained.**
    - Recalibrate thresholds after QAT, and ensure the model is well adapted to INT8.

## 8. Watch for PyTorch/CUDA Version Compatibility
- **Some quantized kernels are only stable in certain PyTorch/CUDA versions.**
    - If segfaults persist after proper QAT and config, try a different PyTorch version or file a bug report.

---

**Summary Table:**
| Problem                           | Symptom/Error                          | Solution/Prevention                      |
|------------------------------------|----------------------------------------|------------------------------------------|
| Wrong activation dtype             | RuntimeError: Expected QUInt8...       | Use `quint8`/affine for activations      |
| QAT from scratch                   | Low accuracy, no early exits           | Always pretrain FP32 first               |
| Too few QAT epochs                 | Low accuracy, no early exits           | Use 20–50+ QAT epochs                    |
| Wrong model load order             | State_dict errors, bad accuracy        | Convert model structure before loading   |
| CUDA segfault, CPU works           | Segmentation fault on GPU              | Fix QAT/config, test on CPU, upgrade PyTorch |
| Mismatched QConfig                 | Load errors, silent accuracy drop      | Match QConfig in train/eval              |
| Early exits never used             | All exit at final exit                 | Recalibrate thresholds, improve training |

---

**Always refer to this file before changing quantization, training, or evaluation logic!**
