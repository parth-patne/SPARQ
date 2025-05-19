"""
Evaluate a quantized SNN AlexNet model.
- Loads a state_dict saved from QAT.
- Performs inference on the CPU.
- Logs evaluation results to a CSV file.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models.quantized_snn_alexnet import QuantizedSNNAlexNet, prepare_quantized_snn_alexnet_for_qat
import pandas as pd
import os
from datetime import datetime
import numpy as np # Add missing import
import argparse # Added: For command-line arguments
from utils import (
    count_ac_operations, 
    count_memory_access, 
    calculate_fair_theoretical_energy_from_dict, # Use centralized function
    E_MAC_32BIT_J, E_MAC_8BIT_J, E_AC_8BIT_J, E_MEM_J_PER_BYTE # Import constants if needed directly (though calc fn uses them)
)

# --- Configuration ---
# batch_size = 128 # Moved to argparse
# Ensure time_steps is defined, as it's crucial for SNNs
# DEFAULT_TIME_STEPS = 4 # Moved to argparse
# time_steps = DEFAULT_TIME_STEPS # Will be set by argparse
model_path = 'quantized_snn_alexnet_qat.pth'
# For now, we'll hardcode the model name. You'll change this when evaluating different models.
current_model_name = "Quantized SNN AlexNet (QSNN)" 
csv_results_path = "results/logs/snn_quantized_alexnet_eval.csv"

device = torch.device('cpu')

# Placeholder for average synaptic density for SyOps calculation
# TODO: Research or estimate a more accurate average synaptic density for AlexNet layers for precise SyOps.
# Current value of 1.0 implies SyOps = AC_Ops.
AVG_SYNAPTIC_DENSITY = 1.0 

# Attempt to load energy constants from config.py for projected neuromorphic energy
E_MEM_NEUROMORPHIC_J_DEFAULT = 0.2e-12 # Default if not in config
try:
    from config import config as project_config
    E_SPIKE_NEUROMORPHIC_J = project_config.get("hardware_constants", {}).get("neuromorphic", {}).get("energy_per_spike", 0.1e-12) # J per spike
    E_AC_NEUROMORPHIC_J = project_config.get("hardware_constants", {}).get("neuromorphic", {}).get("energy_per_ac", E_SPIKE_NEUROMORPHIC_J) # J per AC
    E_MEM_NEUROMORPHIC_J = project_config.get("hardware_constants", {}).get("neuromorphic", {}).get("energy_per_mem_access", E_MEM_NEUROMORPHIC_J_DEFAULT) # J per Byte Access
except ImportError:
    print("Warning: config.py not found. Using default neuromorphic energy constants.")
    E_SPIKE_NEUROMORPHIC_J = 0.1e-12 # J
    E_AC_NEUROMORPHIC_J = 0.1e-12 # J
    E_MEM_NEUROMORPHIC_J = E_MEM_NEUROMORPHIC_J_DEFAULT # J

# --- Ensure results directory exists ---
os.makedirs(os.path.dirname(csv_results_path), exist_ok=True)

# --- Argument Parser ---
parser = argparse.ArgumentParser(description="Evaluate Quantized SNN AlexNet")
parser.add_argument('--model_path', type=str, default='quantized_snn_alexnet_qat.pth', help='Path to the quantized SNN model state_dict')
parser.add_argument('--time_steps', type=int, default=4, help='Number of time steps for SNN evaluation')
parser.add_argument('--batch_size', type=int, default=128, help='Batch size for evaluation')
args = parser.parse_args()

# Update configuration from args
model_path = args.model_path
time_steps = args.time_steps
batch_size = args.batch_size
# csv_results_path will use the default for now, but could be an arg

# --- Data ---
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)


# --- Model Instantiation and Preparation ---
num_classes = 10
beta = 0.95 # Assuming this is a fixed hyperparameter for this model type
thresholds = None # Assuming no specific thresholds are loaded/set here
time_steps_param = time_steps # Use time_steps from args

print(f"Instantiating base model structure: {current_model_name} with T={time_steps_param}")
model = QuantizedSNNAlexNet(num_classes=num_classes, beta=beta, thresholds=thresholds, time_steps=time_steps_param)
model.to(device)

print("Preparing model for QAT to match saved model structure...")
model = prepare_quantized_snn_alexnet_for_qat(model)

print("Converting model to quantized inference structure...")
model.eval()
model = torch.ao.quantization.convert(model, inplace=False) 
print("Model structure prepared and converted.")


# --- Load the Saved State Dictionary ---
print(f"Loading model state_dict from: {model_path}")
try:
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    print("Model state_dict loaded successfully.")
except FileNotFoundError:
    print(f"ERROR: Model file not found at {model_path}.")
    exit()
except RuntimeError as e:
    print(f"ERROR: Could not load state_dict: {e}")
    exit()
except Exception as e:
    print(f"An unexpected error occurred: {e}")
    exit()

model.eval()

# --- Spike Encoding Function ---
def encode_direct(x, num_steps):
    return x.unsqueeze(0).repeat(num_steps, 1, 1, 1, 1)

# --- Evaluation Loop ---
print(f"--- Evaluating quantized model on {device} ---")
correct = 0
total = 0

eval_start_time = datetime.now()

with torch.no_grad():
    for i, (images, labels) in enumerate(test_loader):
        images, labels = images.to(device), labels.to(device)
        try:
            spike_train = encode_direct(images, time_steps)
            outputs = model(spike_train)
            if outputs.dim() == 3 and outputs.size(0) == time_steps:
                outputs_avg = outputs.mean(dim=0)
            elif outputs.dim() == 2:
                outputs_avg = outputs
            else:
                print(f"Warning: Unexpected output dimensions: {outputs.shape}. Skipping batch.")
                continue
            _, predicted = torch.max(outputs_avg.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            if (i + 1) % 50 == 0:
                print(f"  Batch {i+1}/{len(test_loader)}, Correct: {(predicted == labels).sum().item()}/{labels.size(0)}")
        except Exception as e:
            print(f"Error during inference on batch {i+1}: {e}")
            break

eval_end_time = datetime.now()
eval_duration_seconds = (eval_end_time - eval_start_time).total_seconds()

accuracy = 0.0
if total > 0:
    accuracy = 100. * correct / total
    avg_inference_time_total = eval_duration_seconds / total
    avg_inference_time_per_step = avg_inference_time_total / time_steps if time_steps > 0 else 0

    print(f"Quantized SNN AlexNet Test Accuracy ({device}, T={time_steps}): {accuracy:.2f}% ({correct}/{total})")
    print(f"Evaluation took {eval_duration_seconds:.2f} seconds.")
    print(f"Average total inference time per sample: {avg_inference_time_total*1000:.3f} ms")
    print(f"Average inference time per step: {avg_inference_time_per_step*1000:.3f} ms/step")
else:
    print("No samples were processed correctly. Accuracy cannot be calculated.")
    avg_inference_time_total = 0
    avg_inference_time_per_step = 0

print("Evaluation finished.")

# --- Detailed Metric Calculation (after eval loop) ---
print("Calculating detailed metrics...")

dummy_input_for_ops = torch.randn(1, 3, 32, 32).to(device) # Single sample, 3 channels, 32x32

# Initialize metrics to ensure they exist
mac_ops_final = 0
ac_ops_final = 0
total_spike_count_final = 0
syops_final = 0 # SyOps might not be directly calculated by count_ac_operations
ann_mem_access_final = 0
snn_mem_access_final = 0
fair_theoretical_energy_j = 0.0
projected_neuromorphic_energy_j = 0.0 # Initialize
energy_model_type = "QuantizedSNN" # Default for this script

# 1. Operation Counts
try:
    # count_ac_operations from utils.py returns (ac_ops, spike_ops)
    returned_ac_ops, returned_spike_ops = count_ac_operations(model, dummy_input_for_ops, time_steps=time_steps)
    ac_ops_final = returned_ac_ops
    total_spike_count_final = returned_spike_ops
    # Calculate SyOps
    syops_final = ac_ops_final * AVG_SYNAPTIC_DENSITY
    print(f"Calculated AC Ops: {ac_ops_final}, Spike Count: {total_spike_count_final}, SyOps: {syops_final}")
except Exception as e:
    print(f"Warning: Could not calculate AC operations or spike counts. Error Type: {type(e).__name__}, Message: {e}")
    # ac_ops_final, total_spike_count_final remain 0

# MAC ops for Quantized SNN: typically considered 0 unless there's a non-spiking initial layer.
# The current QuantizedSNNAlexNet design has spiking neurons after every conv/linear layer that processes features.
# The very first conv might be FP32 before quantization in some generic SNNs, but here it's quantized.
# For simplicity and consistency with how SNNs are often evaluated, we'll assume MACs are negligible for the core SNN part.
# If there was a dedicated non-spiking pre-processing block whose MACs are significant, one would count them.
mac_ops_final = 0 # Primarily AC-based

# 2. Memory Accesses
# Ensure these are initialized before the (now bypassed) try-except block
ann_mem_access_final = 0.0 # SNNs don't have ANN memory access
snn_mem_access_final = 0.0 # Initialize
try:
    print(f"[Eval QSNN] Counting Memory Accesses (is_snn=True, time_steps={time_steps})...")
    # Call the centralized function from utils.py
    # Pass the dummy tensor and specify it's an SNN with its time_steps
    snn_mem_access_final = count_memory_access(model, dummy_input_for_ops, is_snn=True, time_steps_from_caller=time_steps)
    print(f"[Eval QSNN] SNN Memory Accesses counted: {snn_mem_access_final}")
except Exception as e_mem:
    print(f"[Eval QSNN Error] Failed to count Memory Accesses: {e_mem}")
    snn_mem_access_final = np.nan # Indicate failure

# 3. Fair Theoretical Energy Calculation (Using Centralized Function)
fair_theoretical_energy_j = np.nan
calc_source = "Not Calculated"
temp_res_dict_snn = {
    'macs': mac_ops_final, # Should be 0
    'ac_ops': ac_ops_final,
    'ann_mem_accesses': ann_mem_access_final, # Should be 0.0
    'snn_mem_accesses': snn_mem_access_final,
    'precision': 'INT8' # Explicitly state precision for QSNN
}
try:
    print(f"[Eval QSNN] Calculating Fair Theoretical Energy...")
    fair_theoretical_energy_j, calc_source = calculate_fair_theoretical_energy_from_dict(temp_res_dict_snn, "snn_quantized_alexnet")
    if pd.notna(fair_theoretical_energy_j):
        print(f"[Eval QSNN] Fair Theoretical Energy calculated: {fair_theoretical_energy_j:.4g} J (Source: {calc_source})")
    else:
        print(f"[Eval QSNN Warning] Fair Theoretical Energy calculation failed. Reason: {calc_source}")
except Exception as e_fair_eng:
    print(f"[Eval QSNN Error] Exception during Fair Theoretical Energy calculation: {e_fair_eng}")
    fair_theoretical_energy_j = np.nan
    calc_source = "Calculation Exception"

# 4. Projected Neuromorphic Energy (still calculated locally, depends on AC ops and SNN mem)
projected_neuromorphic_energy_j = np.nan
try:
    if pd.notna(ac_ops_final) and pd.notna(snn_mem_access_final):
        # Use constants loaded from config or defaults earlier
        neuromorphic_ac_energy = ac_ops_final * E_AC_NEUROMORPHIC_J
        neuromorphic_mem_energy = snn_mem_access_final * E_MEM_NEUROMORPHIC_J # Assumes E_MEM_NEUROMORPHIC_J is per-byte
        projected_neuromorphic_energy_j = neuromorphic_ac_energy + neuromorphic_mem_energy
        print(f"[Eval QSNN] Projected Neuromorphic Energy calculated: {projected_neuromorphic_energy_j:.4g} J")
    else:
        print("[Eval QSNN Warning] Cannot calculate projected neuromorphic energy due to missing AC ops or SNN memory access data.")
except Exception as e_neuro_eng:
    print(f"[Eval QSNN Error] Exception during Projected Neuromorphic Energy calculation: {e_neuro_eng}")
    projected_neuromorphic_energy_j = np.nan

print("Detailed metric calculation finished.")

# --- Storing Results ---
# ... (rest of the script for CSV saving)
# Ensure these calculated values are included in the results_data dictionary for CSV
# result_data needs: 'mac_operations', 'ac_operations', 'spike_count', 'syops', 
#                    'ann_memory_access', 'snn_memory_access', 'fair_theoretical_energy_j',
#                    'energy_model_type' 
# ...

# --- Storing Results ---
results_data = {
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "model_name": current_model_name,
    "model_path": model_path,
    "batch_size": batch_size,
    "time_steps": time_steps,
    "accuracy_percent": accuracy,
    "total_correct": correct,
    "total_samples": total,
    "eval_duration_seconds": eval_duration_seconds,
    "inference_time_per_sample": avg_inference_time_total, # Use calculated total time
    "inference_time_per_step_ms": avg_inference_time_per_step * 1000 if time_steps > 0 else 0, # Added
    # New detailed metrics
    "mac_operations": mac_ops_final,
    "ac_operations": ac_ops_final,
    "spike_count": total_spike_count_final,
    "syops": syops_final,
    "ann_mem_accesses": ann_mem_access_final,
    "snn_mem_accesses": snn_mem_access_final if pd.notna(snn_mem_access_final) else 0.0,
    "fair_theoretical_energy_j": fair_theoretical_energy_j if pd.notna(fair_theoretical_energy_j) else np.nan,
    "projected_neuromorphic_energy": projected_neuromorphic_energy_j if pd.notna(projected_neuromorphic_energy_j) else np.nan,
    "energy_calculation_source": calc_source,
    "energy_model_type": energy_model_type # e.g., "SNN", "ANN", "QuantizedSNN"
}

df_new = pd.DataFrame([results_data])
if os.path.exists(csv_results_path):
    df_existing = pd.read_csv(csv_results_path)
    df_combined = pd.concat([df_existing, df_new], ignore_index=True)
else:
    df_combined = df_new

# Ensure all columns from results_data are present, adding missing ones with NaN
for col in results_data.keys():
    if col not in df_combined.columns:
        df_combined[col] = np.nan # Add column if it's missing from existing file
        # Ensure the new data is placed in the last row for the new column
        if df_combined.index.size > 0: # Check if DataFrame is not empty
             df_combined.iloc[-1, df_combined.columns.get_loc(col)] = results_data[col]

df_combined.to_csv(csv_results_path, index=False)
print(f"Appended results to {csv_results_path}")

# Added main guard for direct execution
if __name__ == '__main__':
    # This script is typically run directly, so the argument parsing and main logic execute.
    # No explicit main() function needed unless preferred for structure.
    pass
