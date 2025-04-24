import argparse
import torch
import time
import os
import csv
import numpy as np
from tqdm import tqdm
import threading
import subprocess

from models.alexnet import AlexNet
from models.branchy_models import BranchyAlexNet
from models.rl_environment import QLearningAgent
from config import config
from data_loader import get_data_loaders
from utils import calculate_energy, calculate_inference_time, calculate_power, count_mac_operations, count_memory_access, calculate_theoretical_energy

# Energy measurement setup
USE_NVML = False
if torch.cuda.is_available():
    try:
        import pynvml
        pynvml.nvmlInit()
        gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        USE_NVML = True
    except Exception as e:
        print(f"Warning: NVML init failed: {e}")
else:
    print("Warning: CUDA unavailable; energy measurement disabled.")

def get_device():
    """
    Check for available GPU devices and return the appropriate device.
    Priority: CUDA > MPS > CPU
    """
    # Check for CUDA (NVIDIA GPU)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA device count: {torch.cuda.device_count()}")
    # Check for MPS (Apple Silicon)
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS device")
    # Fallback to CPU
    else:
        device = torch.device("cpu")
        print("No GPU available, using CPU")
    
    return device

def evaluate_model(model, model_name, test_loader, device, q_agent=None):
    """
    Evaluate a model on the test set.
    
    Args:
        model: The model to evaluate
        model_name: Name of the model for logging
        test_loader: DataLoader for test data
        device: Device to run evaluation on
        q_agent: Optional Q-learning agent for dynamic models
    
    Returns:
        Dictionary with evaluation metrics
    """
    # Only call eval() for non-quantized models
    if not getattr(model, 'is_quantized', False):
        model.eval()
    
    # For quantized models, run native INT8 inference on specified device
    if getattr(model, 'is_quantized', False):
        print(f"[INFO] Quantized model running natively on {device}")
        model.to(device)
    
    # Set lower confidence thresholds for dynamic models to enable early exits
    if model_name == "dynamic_alexnet" and hasattr(model, 'confidence_thresholds'):
        # Set well-balanced confidence thresholds for optimal early exiting
        print("Setting optimized confidence thresholds for dynamic model: [0.3, 0.5]")
        model.confidence_thresholds = [0.3, 0.5]
        
        # Make sure the model knows it's in inference mode
        if hasattr(model, 'training_mode'):
            model.training_mode = False
            
        # Disable debug mode during benchmarking to avoid overhead
        model.debug_confidence = False
    
    # Perform warmup passes for all models to ensure fair timing comparison
    print(f"Performing warmup inference passes for {model_name}...")
    dummy_input = torch.randn(8, 3, 32, 32, device=device)  # Batch of 8 CIFAR-10 sized images
    with torch.no_grad():
        for _ in range(5):  # 5 warmup passes
            _ = model(dummy_input)
    
    torch.cuda.synchronize() if torch.cuda.is_available() else None  # Ensure GPU operations complete
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        torch.mps.synchronize()  # Ensure MPS operations complete
            
    total_correct = 0
    total_samples = 0
    total_time = 0
    
    # Track exit distribution for dynamic models
    exit_counts = {}
    if hasattr(model, 'n_exits'):
        num_exit_paths = model.n_exits + 1
        exit_counts = {i: 0 for i in range(num_exit_paths)}
    
    print(f"Evaluating {model_name}...")
    
    # For pure quantized dynamic SNN, compute and save all fair-comparison metrics
    if model_name == "quantized_dynamic_snn":
        print(f"[Quantized] Evaluating {model_name} on CPU (simple inference only)")
        total_correct = 0
        total_samples = 0
        import pandas as pd
        mac_count = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                model_out = model(images)
                outputs = model_out[-1] if isinstance(model_out, (tuple, list)) else model_out
                preds = outputs.argmax(dim=1)
                total_correct += (preds == labels).sum().item()
                total_samples += labels.size(0)
                if mac_count == 0:
                    mac_count = count_mac_operations(model, images)
        acc = total_correct / total_samples if total_samples > 0 else 0.0
        dummy_sample = torch.randn(1, 3, 32, 32, device=images.device)
        ann_mem_accesses = count_memory_access(model, dummy_sample, is_snn=False)
        _, ann_theoretical_energy = calculate_theoretical_energy(mac_count, 0, 0, 0, ann_mem_accesses)
        projected_neuromorphic_energy = 0.0
        # For fair comparison, try to estimate spike_count and projected_inference_time if possible
        spike_count = 0  # Set to 0 or calculate if available for quantized_dynamic_snn
        # If you have a spike counting utility, use it here; otherwise leave as 0 or 'N/A'
        try:
            from utils import count_ac_operations
            spike_count = count_ac_operations(model, dummy_sample, time_steps=1)[1]  # [1] is spike_count
            # For quantized SNNs, scale by typical number of time steps if known, or leave as is
            projected_inference_time = spike_count * 1e-6 if isinstance(spike_count, (int, float)) else 'N/A'
        except Exception as e:
            spike_count = 'N/A'
            projected_inference_time = 'N/A'
        results_dict = {
            "model_name": [model_name],
            "device": [str(images.device)],
            "accuracy": [acc],
            # Compute theoretical energy for quantized SNN (ANN logic, since MACs dominate)
            "energy": [ann_theoretical_energy],
            "inference_time": [0.0],
            "power": [0.0],
            "macs": [mac_count],
            "ann_mem_accesses": [ann_mem_accesses],
            "ann_theoretical_energy": [ann_theoretical_energy],
            "projected_neuromorphic_energy": [projected_neuromorphic_energy],
            "spike_count": [spike_count],
            "projected_inference_time": [projected_inference_time],
        }
        print(f"[DEBUG] MAC count: {mac_count}")
        print(f"[DEBUG] ANN theoretical energy: {ann_theoretical_energy}")
        print(f"[DEBUG] Projected neuromorphic energy: {projected_neuromorphic_energy}")
        print(f"[DEBUG] Spike count: {spike_count}")
        print(f"[DEBUG] Projected inference time: {projected_inference_time}")
        log_path = f"results/logs/{model_name}_eval.csv"
        df = pd.DataFrame(results_dict)
        print("Saving DataFrame with columns:", df.columns.tolist())
        print(df.head())
        df.to_csv(log_path, index=False)
        print(f"[Quantized] Results saved to {log_path}")
        return {"accuracy": acc, "total_samples": total_samples}
    
    # Use NVML total-energy API and CUDA events for energy/time measurement
    if USE_NVML:
        # Sync and record start energy/time
        torch.cuda.synchronize()
        start_energy = pynvml.nvmlDeviceGetTotalEnergyConsumption(gpu_handle)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            batch_size = images.size(0)
            
            # Ensure GPU/MPS operations from previous iterations are complete
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                torch.mps.synchronize()
            
            # Start timing
            start_time = time.time()
            
            # Set model to inference mode if applicable
            if hasattr(model, 'training_mode'):
                model.training_mode = False
            
            # Run inference
            model_output = model(images)
            
            # Ensure GPU/MPS operations are complete before stopping timer
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                torch.mps.synchronize()
                
            end_time = time.time()
            
            # BranchyQuantizedSNN RL inference: use exit logits with thresholds
            if model_name == "branchy_quantized_snn" and hasattr(model, 'rl_agent'):
                exit_logits_list, final_logits = model_output
                # Exit1
                probs1 = torch.softmax(exit_logits_list[0], dim=1)
                conf1, pred1 = probs1.max(dim=1)
                # Exit2
                probs2 = torch.softmax(exit_logits_list[1], dim=1)
                conf2, pred2 = probs2.max(dim=1)
                # Final exit
                final_pred = final_logits.argmax(dim=1)
                # Decision masks
                mask1 = conf1 >= model.rl_agent.get_confidence_thresholds()[0]
                mask2 = ~mask1 & (conf2 >= model.rl_agent.get_confidence_thresholds()[1])
                mask3 = ~(mask1 | mask2)
                # Combine predictions
                preds = torch.empty_like(final_pred)
                preds[mask1] = pred1[mask1]
                preds[mask2] = pred2[mask2]
                preds[mask3] = final_pred[mask3]
                total_correct += (preds == labels).sum().item()
                total_samples += batch_size
                # Record exits
                exit_counts[0] += mask1.sum().item()
                exit_counts[1] += mask2.sum().item()
                exit_counts[2] += mask3.sum().item()
                continue
            # Process other models
            # Process different output formats
            if isinstance(model_output, tuple) and len(model_output) == 2:
                first, second = model_output
                if isinstance(first, (list, tuple)):
                    outputs = second
                    exit_points = None
                else:
                    outputs, exit_points = model_output
            elif isinstance(model_output, list):
                outputs = model_output[-1]
                exit_points = None
            else:
                outputs = model_output
                exit_points = None
            
            # Calculate accuracy
            _, predicted = torch.max(outputs, 1)
            total_correct += (predicted == labels).sum().item()
            total_samples += batch_size
            
            # Record exit points for dynamic models
            if exit_points is not None:
                for i in range(batch_size):
                    # exit_points are 1-based (1, 2, 3 for final)
                    exit_idx = exit_points[i].item() - 1  # Convert to 0-based
                    if exit_idx in exit_counts:
                        exit_counts[exit_idx] += 1
            
            # Accumulate metrics
            hw_time = end_time - start_time
            total_time += hw_time
    
    # Record end energy/time if using NVML events
    if USE_NVML:
        end_event.record()
        torch.cuda.synchronize()
        end_energy = pynvml.nvmlDeviceGetTotalEnergyConsumption(gpu_handle)
        # Elapsed GPU time in milliseconds
        total_time_ms = start_event.elapsed_time(end_event)
        # Energy in Joules (mJ to J)
        energy_j = (end_energy - start_energy) / 1000.0
        # Compute per-sample averages
        avg_energy = energy_j / total_samples if total_samples > 0 else 0.0
        avg_time = (total_time_ms / 1000.0) / total_samples if total_samples > 0 else 0.0
        avg_power = energy_j / (total_time_ms / 1000.0) if total_time_ms > 0 else 0.0
        # Calculate average accuracy
        avg_acc = total_correct / total_samples if total_samples > 0 else 0.0
    else:
        # Calculate average metrics when NVML not available
        avg_acc = total_correct / total_samples if total_samples > 0 else 0.0
        avg_energy = 0.0
        avg_time = total_time / total_samples if total_samples > 0 else 0.0
        avg_power = 0.0
    
    print(f"Model: {model_name}")
    print(f"  Accuracy: {avg_acc:.4f}")
    print(f"  Energy: {avg_energy:.6e} J")
    # Raw inference time before dynamic adjustment
    print(f"  Raw inference time: {avg_time:.6f} s")
    print(f"  Power: {avg_power:.4f} W")
    
    # Theoretical energy and operation counting for ANN
    mac_count = count_mac_operations(model, config['input_size'])
    ann_mem = count_memory_access(model, dummy_input, is_snn=False)
    ann_theo_energy, _ = calculate_theoretical_energy(mac_count, 0, 0, ann_mem, 0)
    
    # Print exit distribution for dynamic models
    if exit_counts:
        print("Exit distribution:")
        exit_percentages = {}
        total_exits = sum(exit_counts.values())
        
        for k in exit_counts:
            percent = 100 * exit_counts[k] / total_exits if total_exits > 0 else 0
            exit_percentages[k] = percent / 100.0  # Store as fraction for calculations
            exit_label = f"Exit {k+1}" if k < len(exit_counts) - 1 else "Final Exit"
            print(f"  {exit_label}: {percent:.2f}%")
        
        # Recompute avg_time using calibrated per-exit timings for dynamic models
        if model_name in ["dynamic_alexnet", "branchy_alexnet"]:
            print("Calibrating per-exit timings...")
            t1, t2, t3 = calibrate_exit_times(model, device, test_loader)
            p1 = exit_percentages.get(0, 0)
            p2 = exit_percentages.get(1, 0)
            p3 = exit_percentages.get(2, 0)
            # Weighted average using cumulative exit times: t1=to exit1, t2=to exit2, t3=to exit3
            dynamic_avg = p1*t1 + p2*t2 + p3*t3
            print(f"  Measured t1: {t1:.6f}s, t2: {t2:.6f}s, t3: {t3:.6f}s")
            print(f"  Exit fractions: p1={p1:.2f}, p2={p2:.2f}, p3={p3:.2f}")
            print(f"  Adjusted inference time: {dynamic_avg:.6f} s")
            avg_time = dynamic_avg
    
    # Save results to CSV (using pandas for consistency)
    import pandas as pd
    # Fair-comparison metrics
    dummy_sample = torch.randn(1, 3, 32, 32, device=device)
    ann_mem_accesses = count_memory_access(model, dummy_sample, is_snn=False)
    _, ann_theoretical_energy = calculate_theoretical_energy(mac_count, 0, 0, 0, ann_mem_accesses)
    projected_neuromorphic_energy = 0.0  # Not applicable to ANN/quantized

    results_dict = {
        "model_name": [model_name],
        "device": [str(device)],
        "accuracy": [avg_acc],
        "energy": [avg_energy],
        "inference_time": [avg_time],
        "power": [avg_power],
        "macs": [mac_count],
        "ann_mem_accesses": [ann_mem_accesses],
        "ann_theoretical_energy": [ann_theoretical_energy],
        "projected_neuromorphic_energy": [projected_neuromorphic_energy],
    }
    if exit_counts:
        for k, v in exit_counts.items():
            results_dict[f"exit_{k}_count"] = [v]
    log_path = f"results/logs/{model_name}_eval.csv"
    df = pd.DataFrame(results_dict)
    df.to_csv(log_path, index=False)
    print(f"Results saved to {log_path}")
    
    # Return metrics dictionary
    return {
        "accuracy": avg_acc,
        "energy": avg_energy,
        "inference_time": avg_time,
        "power": avg_power,
        "exit_distribution": exit_counts if exit_counts else None
    }

def calibrate_exit_times(model, device, loader, n_batches=5):
    """Measure cumulative per-exit times (s) via CUDA events."""
    import itertools, torch
    model.training_mode = False
    model.eval()
    t1_tot = t2_tot = t3_tot = 0.0
    count = 0
    for images, _ in itertools.islice(loader, n_batches):
        images = images.to(device)
        # Setup CUDA timing events
        start = torch.cuda.Event(enable_timing=True)
        exit1_evt = torch.cuda.Event(enable_timing=True)
        exit2_evt = torch.cuda.Event(enable_timing=True)
        exit3_evt = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        # Exit 1
        x1 = model.features1(images)
        _ = model.exit1(x1)
        exit1_evt.record()
        # Exit 2
        x2 = model.features2(x1)
        _ = model.exit2(x2)
        exit2_evt.record()
        # Final exit
        x3 = model.final_features(x2)
        x3 = model.adaptive_pool(x3).view(x3.size(0), -1)
        _ = model.output_layer(x3)
        exit3_evt.record()
        torch.cuda.synchronize()
        bsz = images.size(0)
        t1_tot += (start.elapsed_time(exit1_evt) / 1000.0) / bsz
        t2_tot += (start.elapsed_time(exit2_evt) / 1000.0) / bsz
        t3_tot += (start.elapsed_time(exit3_evt) / 1000.0) / bsz
        count += 1
    return t1_tot / count, t2_tot / count, t3_tot / count

def load_model(model_name, model_path, device):
    """
    Load a model from a checkpoint file.
    
    Args:
        model_name: Name of the model to load
        model_path: Path to the model checkpoint
        device: Device to load the model on
    
    Returns:
        Loaded model
    """
    if model_name == "standard_alexnet":
        model = AlexNet(num_classes=config["num_classes"]).to(device)
    elif model_name == "branchy_alexnet" or model_name == "dynamic_alexnet":
        model = BranchyAlexNet(num_classes=config["num_classes"]).to(device)
    elif model_name == "quantized_dynamic_snn" or (model_name == "branchy_quantized_snn" and "int8" in os.path.basename(model_path)):
        # Load INT8 quantized model for native inference
        print(f"[INFO] Loading INT8 quantized model: {os.path.basename(model_path)}")
        from models.branchy_quantized_snn import BranchyQuantizedSNN, ExitClassifier
        import snntorch as snn
        import torch.nn as nn
        from torch.ao.quantization import QConfig, MinMaxObserver, PerChannelMinMaxObserver, prepare_qat, convert

        # 1. Initialize FP32 model structure
        model = BranchyQuantizedSNN(
            num_classes=config['num_classes'],
            time_window=config.get('num_steps', 25),
            beta=config.get('beta', 0.9)
        )
        # 2. Apply QConfig matching QAT
        model.qconfig = QConfig(
            activation=MinMaxObserver.with_args(dtype=torch.quint8, qscheme=torch.per_tensor_affine),
            weight=PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric),
        )
        # 3. Exclude FP32-only modules
        for name, module in model.named_modules():
            if isinstance(module, snn.Leaky) or isinstance(module, ExitClassifier) or isinstance(module, nn.BatchNorm2d):
                module.qconfig = None

        # 4. Prepare and convert to quantized modules
        model.train()  # switch to train mode for QAT preparation
        prepare_qat(model, inplace=True)
        model.eval()   # back to eval mode before conversion
        convert(model, inplace=True)

        # 5. Load quantized weights
        state_dict = torch.load(model_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=False)

        # 6. Finalize model
        model.to(device)
        model.is_quantized = True
        model.eval()
        return model
    elif model_name == "branchy_quantized_snn":
        # Load FP32 RL model checkpoint
        from models.branchy_quantized_snn import BranchyQuantizedSNN
        model = BranchyQuantizedSNN(num_classes=config['num_classes'], time_window=config.get('num_steps'), beta=config.get('beta')).to(device)
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
        print(f"[INFO] Loaded FP32 BranchyQuantizedSNN from {model_path}")
        # Mark as not quantized
        model.is_quantized = False
        model.eval()
        return model
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Load model weights
    if model_path:
        try:
            state_dict = torch.load(model_path, map_location=device)
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                print(f"[Warning] Missing keys: {missing}, Unexpected keys: {unexpected}")
            print(f"Loaded model weights from {model_path}")
        except Exception as e:
            print(f"[ERROR] Could not load model weights. This is likely due to a mismatch between the model definition and the checkpoint.\nError: {e}\nIf you saved the model using torch.save(model.state_dict()), make sure to load it into a model that has already been initialized with the same architecture.")
            raise e

    return model

def load_agent(agent_path, n_exits, device, agent_type="q_learning"):
    """
    Load a Q-learning agent from a checkpoint file.
    
    Args:
        agent_path: Path to the agent checkpoint
        n_exits: Number of early exits
        device: Device to load the agent on
        agent_type: Type of RL agent (only 'q_learning' supported)
    
    Returns:
        Loaded RL agent
    """
    agent = QLearningAgent(n_exits=n_exits)
    
    # Load agent weights
    if agent_path:
        agent.load(agent_path)
        print(f"Loaded agent from {agent_path}")
    
    return agent

def main():
    parser = argparse.ArgumentParser(description="Evaluate neural network models")
    parser.add_argument("--model", type=str, default="all", 
                        help="Model to evaluate (standard_alexnet, dynamic_alexnet, all)")
    parser.add_argument("--model_path", type=str, default=None, 
                        help="Path to model checkpoint")
    parser.add_argument("--agent_path", type=str, default=None, 
                        help="Path to RL agent checkpoint (for dynamic models)")
    parser.add_argument("--agent_type", type=str, default="q_learning", 
                        choices=["q_learning"],
                        help="Type of RL agent")
    parser.add_argument("--batch_size", type=int, default=config["test_batch_size"], 
                        help="Batch size for evaluation")
    args = parser.parse_args()
    
    # Set device
    device = get_device()
    print(f"Using device: {device}")
    
    # Get data loaders
    _, _, test_loader, _ = get_data_loaders(distributed=False, augment=False)
    
    # Force INT8 evaluation to CPU to debug segfaults
    if args.model == "branchy_quantized_snn" and args.model_path and "int8" in args.model_path:
        eval_device = torch.device('cpu')
        print(f"[DEBUG] Forcing INT8 evaluation onto CPU for debugging.")
    else:
        eval_device = device

    # Evaluate models
    if args.model == "all":
        # Evaluate all models
        models_to_evaluate = ["standard_alexnet", "dynamic_alexnet"]
        
        for model_name in models_to_evaluate:
            # Determine the specific model path for each model
            if model_name == "standard_alexnet":
                specific_model_path = args.model_path or "results/standard_alexnet.pth"
            elif model_name == "dynamic_alexnet":
                specific_model_path = args.model_path or "results/branchy_alexnet.pth"
            else:
                specific_model_path = args.model_path
            
            # Load model with appropriate weights
            model = load_model(model_name, specific_model_path, device)
            
            # Load RL agent for dynamic models
            if model_name in ("dynamic_alexnet", "branchy_quantized_snn"):
                agent_path = args.agent_path or "results/rl_agent.pkl"
                if os.path.exists(agent_path):
                    agent = load_agent(agent_path, model.n_exits, device, args.agent_type)
                    model.rl_agent = agent
                else:
                    print(f"Warning: Agent path {agent_path} not found. Using default confidence thresholds.")
            
            # Evaluate model
            evaluate_model(model, model_name, test_loader, device)
    else:
        # Evaluate single model
        # Determine the specific model path
        if args.model == "standard_alexnet":
            specific_model_path = args.model_path or "results/standard_alexnet.pth"
        elif args.model == "dynamic_alexnet":
            specific_model_path = args.model_path or "results/branchy_alexnet.pth"
        else:
            specific_model_path = args.model_path
        
        # Load model
        model = load_model(args.model, specific_model_path, device)
        
        # Load RL agent for dynamic models
        if args.model in ("dynamic_alexnet", "branchy_quantized_snn"):
            agent_path = args.agent_path or "results/rl_agent.pkl"
            if os.path.exists(agent_path):
                agent = load_agent(agent_path, model.n_exits, device, args.agent_type)
                model.rl_agent = agent
            else:
                print(f"Warning: Agent path {agent_path} not found. Using default confidence thresholds.")
        
        # Evaluate model
        evaluate_model(model, args.model, test_loader, eval_device)

if __name__ == "__main__":
    main()
