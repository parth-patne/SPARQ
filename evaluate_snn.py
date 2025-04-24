import torch
import argparse
import time
import pandas as pd
import os
import numpy as np
import snntorch as snn # Import snntorch

# Project specific imports
import data_loader
import utils
from utils import encode_rate, calculate_energy, calculate_power, count_ac_operations, count_memory_access, calculate_theoretical_energy # Import the encoding function and energy/power calculation functions
from models.alexnet_snn import AlexNetSNN # Import the SNN model definition
from config import config # To get num_classes if needed


def get_device():
    """Gets the appropriate device (CUDA, MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

# --- Spike Counting Function ---
def count_spikes(model, spike_train, num_steps):
    """Run inference and count spikes in each Leaky layer."""
    device = next(model.parameters()).device
    spike_counts = {name: 0 for name, m in model.named_modules()
                   if isinstance(m, snn.Leaky)}
    total_neurons = {name: 0 for name in spike_counts}

    # Register hooks to count spikes
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, snn.Leaky):
            # Define hook_fn within the loop to capture the correct 'name'
            def hook_fn(module, input, output, layer_name=name):
                # For snnTorch Leaky, output is (mem, spk)
                spk = output[1] # Get the spike tensor
                # Ensure spk is on CPU for numpy operations if needed, or sum directly
                spike_counts[layer_name] += torch.sum(spk).item()
                # total_neurons calculation needs care: spk shape is [time, batch, *features]
                # We want total possible spikes over the *whole simulation* for the batch
                # spk.numel() gives elements (neurons * batch_size) per time step.
                # The hook runs num_steps times, so summing spk.numel() across steps
                # gives the total potential spikes: batch_size * num_neurons * num_steps.
                total_neurons[layer_name] += spk.numel()

            hooks.append(module.register_forward_hook(hook_fn))

    # Run model (ensure spike_train is on the correct device)
    model.eval()
    with torch.no_grad():
        _ = model(spike_train.to(device))

    # Remove hooks
    for h in hooks:
        h.remove()

    # Calculate spike rates (average spikes per neuron per time step)
    spike_rates = {}
    for name, count in spike_counts.items():
        # total_neurons[name] is now total possible spikes over all steps and batch
        # Rate = total actual spikes / total possible spikes
        if total_neurons[name] > 0:
            spike_rates[name] = count / total_neurons[name]
        else:
            spike_rates[name] = 0

    return spike_rates

# Add beta parameter
from models.alexnet_qcfs import AlexNetQCFS # Import QCFS model for lambda extraction

def load_snn_model(qcfs_weights_path, num_classes=10, device='cpu', beta=0.95):
    """
    Loads the AlexNetSNN model, transfers weights from a trained QCFS model,
    and sets SNN thresholds based on the learned lambda values from the QCFS model.
    """
    snn_thresholds = {}
    qcfs_state_dict = None

    if qcfs_weights_path and os.path.exists(qcfs_weights_path):
        print(f"Loading QCFS weights and lambdas from: {qcfs_weights_path}")
        # Load the state dict from the trained QCFS model
        # Use weights_only=False initially to get lambda parameters, handle potential security implications if needed.
        # Consider saving lambdas separately if weights_only=True is strictly required.
        try:
            # Try loading without weights_only first to access potential non-tensor lambda params
            qcfs_state_dict = torch.load(qcfs_weights_path, map_location='cpu')
        except Exception as e:
            print(f"Error loading QCFS state_dict: {e}")
            qcfs_state_dict = None

        if qcfs_state_dict:
            print("Extracting lambda values (thresholds) from QCFS state dict...")
            # Map QCFS layer names/indices containing lambda to SNN Leaky layer names/indices
            # QCFS activation index -> SNN Leaky layer index
            lambda_map = {
                'features.2': 'features.2',   # QCFS Act 2 -> SNN Leaky 2
                'features.6': 'features.6',   # QCFS Act 6 -> SNN Leaky 6
                'features.10': 'features.10', # QCFS Act 10 -> SNN Leaky 10
                'features.13': 'features.13', # QCFS Act 13 -> SNN Leaky 13
                'features.16': 'features.16', # QCFS Act 16 -> SNN Leaky 16
                'classifier.4': 'classifier.4', # QCFS Act 4 -> SNN Leaky 4
                'classifier.8': 'classifier.8', # QCFS Act 8 -> SNN Leaky 8
                # Final SNN layer 'classifier.10' handled separately or uses default
            }
            for qcfs_name, snn_name in lambda_map.items():
                lambda_param_name = f"{qcfs_name}.lambda_param" # Assuming lambda is stored like this
                if lambda_param_name in qcfs_state_dict:
                    lambda_val = qcfs_state_dict[lambda_param_name]
                    # Ensure lambda is positive and convert to float
                    raw = lambda_val.item() if isinstance(lambda_val, torch.Tensor) else float(lambda_val)
                    threshold = max(raw, 1e-6)
                    snn_thresholds[snn_name] = threshold
                    print(f"  Extracted lambda for {qcfs_name} -> SNN threshold {snn_name}: {threshold:.4f}")
                else:
                    print(f"  Warning: Lambda parameter '{lambda_param_name}' not found in QCFS state dict for layer {qcfs_name}. Using default for {snn_name}.")
            # Add default for final layer if not extracted
            if 'classifier.10' not in snn_thresholds:
                 snn_thresholds['classifier.10'] = 1.0  # Default for final layer
                 print(f"  Using default threshold for final SNN layer classifier.10: 1.0000")

    else:
        print("Warning: No QCFS weights path provided or path does not exist. Using default thresholds in SNN model.")
        qcfs_state_dict = None # Ensure it's None if loading failed

    # Instantiate SNN model with extracted or default thresholds
    model = AlexNetSNN(num_classes=num_classes, beta=beta, thresholds=snn_thresholds)
    snn_state_dict = model.state_dict()

    # Transfer weights if QCFS state dict was loaded successfully
    if qcfs_state_dict:
        print("Transferring weights from QCFS model to SNN model (with explicit mapping)...")
        loaded_params = set()

        # --- Explicit Weight Mapping Logic (remains similar) ---
        # Map features (Conv layers and BatchNorm) - Indices match here
        for i in [0, 1, 4, 5, 8, 9, 11, 12, 14, 15]: # Indices of Conv/BN in features
             qcfs_prefix = f"features.{i}"
             snn_prefix = f"features.{i}"
             for suffix in ["weight", "bias", "running_mean", "running_var", "num_batches_tracked"]:
                 qcfs_name = f"{qcfs_prefix}.{suffix}"
                 snn_name = f"{snn_prefix}.{suffix}"
                 if qcfs_name in qcfs_state_dict and snn_name in snn_state_dict:
                     if snn_state_dict[snn_name].shape == qcfs_state_dict[qcfs_name].shape:
                         snn_state_dict[snn_name].copy_(qcfs_state_dict[qcfs_name])
                         loaded_params.add(snn_name)
                     else:
                         print(f"Shape mismatch for {snn_name}: QCFS={qcfs_state_dict[qcfs_name].shape}, SNN={snn_state_dict[snn_name].shape}")

        # Map classifier layers (Indices differ: QCFS vs SNN)
        # QCFS Layer Index -> SNN Layer Index
        classifier_map = {
            '2': '2', # QCFS Linear (idx 2) -> SNN Linear (idx 2)
            '3': '3', # QCFS BatchNorm1d (idx 3) -> SNN BatchNorm1d (idx 3)
            '6': '6', # QCFS Linear (idx 6) -> SNN Linear (idx 6)
            '7': '7', # QCFS BatchNorm1d (idx 7) -> SNN BatchNorm1d (idx 7)
            '9': '9'  # QCFS Linear (idx 9, Output) -> SNN Linear (idx 9, Output)
        }
        for qcfs_idx, snn_idx in classifier_map.items():
            qcfs_prefix = f"classifier.{qcfs_idx}"
            snn_prefix = f"classifier.{snn_idx}"
            for suffix in ["weight", "bias", "running_mean", "running_var", "num_batches_tracked"]:
                 qcfs_name = f"{qcfs_prefix}.{suffix}"
                 snn_name = f"{snn_prefix}.{suffix}"
                 if qcfs_name in qcfs_state_dict and snn_name in snn_state_dict:
                     if snn_state_dict[snn_name].shape == qcfs_state_dict[qcfs_name].shape:
                         snn_state_dict[snn_name].copy_(qcfs_state_dict[qcfs_name])
                         loaded_params.add(snn_name)
                     else:
                          print(f"Shape mismatch for {snn_name}: QCFS={qcfs_state_dict[qcfs_name].shape}, SNN={snn_state_dict[snn_name].shape}")


        # Load the updated state dictionary into the SNN model
        # Set strict=False because SNN has layers (Leaky) QCFS doesn't, and vice-versa (QCFS alpha)
        missing_keys, unexpected_keys = model.load_state_dict(snn_state_dict, strict=False)

        print(f"Weight transfer complete.")
        print(f"  Loaded {len(loaded_params)} parameter tensors via explicit mapping.")
        if missing_keys:
             print(f"  SNN Keys missing from loaded state (expected for SNN-specific layers): {missing_keys}")
        if unexpected_keys:
             print(f"  Loaded state keys unexpected in SNN (expected for QCFS-specific params): {unexpected_keys}")

        # Verify all expected SNN params were loaded
        expected_snn_params = {name for name, _ in model.named_parameters()}
        missing_in_snn = expected_snn_params - loaded_params
        if missing_in_snn:
            print(f"  Warning: The following SNN parameters were NOT loaded: {missing_in_snn}")


    else:
        # This case is handled earlier if qcfs_weights_path is invalid
        print("Warning: Using randomly initialized SNN (weights or lambdas could not be loaded).")

    model.to(device)
    model.eval() # Set model to evaluation mode
    return model

# Make args accessible in evaluate function or pass necessary values
# Add debug flag and debug_threshold option
def evaluate(model, test_loader, num_steps, device, encode_gain, debug=False, debug_threshold=None):
    """Evaluates the SNN model on the test dataset. Includes optional debug mode."""
    # Set model to evaluation mode (disable dropout, use running BN stats)
    model.eval()

    if debug:
        print("\n--- RUNNING IN DEBUG MODE --- ")
        # Optionally override thresholds for debugging
        if debug_threshold is not None:
            print(f"  Overriding thresholds with fixed value: {debug_threshold}")
            for name, module in model.named_modules():
                if isinstance(module, snn.Leaky):
                    # Ensure the assigned value is a tensor with the correct device and dtype
                    module.threshold = torch.tensor(debug_threshold, device=module.threshold.device, dtype=module.threshold.dtype)
                    print(f"    Set threshold for {name} to {module.threshold.item()}") # Use .item() for printing

        # Take a single batch for debugging
        print("  Processing one batch for spike analysis...")
        for images, labels in test_loader:
            debug_images = images[:5].to(device)  # Use 5 images
            labels = labels[:5].to(device)

            # De-normalize and encode to spike trains
            mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1,3,1,1)
            std = torch.tensor([0.2023, 0.1994, 0.2010], device=device).view(1,3,1,1)
            images_denorm = debug_images * std + mean
            images_rescaled = torch.clamp(images_denorm, 0.0, 1.0)
            spike_train = encode_rate(images_rescaled, num_steps=num_steps, gain=encode_gain)

            # Monitor activity after each layer
            print("\n--- DEBUG: Input Spike Statistics ---")
            input_spike_rate = spike_train.float().mean().item()
            print(f"Input encoding spike rate: {input_spike_rate:.6f} (using gain={encode_gain})")

            # Check spike propagation through each layer
            spike_rates = count_spikes(model, spike_train, num_steps)

            print("\n--- DEBUG: Layer Spike Rates (Avg Spikes/Neuron/Timestep) ---")
            if not spike_rates:
                print("  No Leaky layers found to monitor.")
            for name, rate in spike_rates.items():
                status = "DEAD LAYER" if rate < 0.0001 else "LOW ACTIVITY" if rate < 0.01 else "ACTIVE" if rate < 0.1 else "HIGH ACTIVITY"
                print(f"  {name}: {rate:.6f} ({status})")

            # Exit after debugging the first batch
            print("\n--- DEBUG MODE FINISHED --- \n")
            return 0, 0 # Return dummy values as full evaluation is skipped

    # --- Standard Evaluation Logic --- (if not debug)
    total_correct = 0
    total_samples = 0
    total_time = 0
    total_batches = 0

    print(f"Starting SNN evaluation with num_steps = {num_steps}...")
    with torch.no_grad():
        for i, (images, labels) in enumerate(test_loader):
            images = images.to(device) # Input images assumed to be normalized by DataLoader
            labels = labels.to(device)

            # De-normalize and encode to spike trains
            mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1,3,1,1)
            std = torch.tensor([0.2023, 0.1994, 0.2010], device=device).view(1,3,1,1)
            images_denorm = images * std + mean
            images_rescaled = torch.clamp(images_denorm, 0.0, 1.0)
            spike_train = encode_rate(images_rescaled, num_steps=num_steps, gain=encode_gain)

            start_time = time.time()
            # --- Run SNN forward pass with spike train ---
            output_mem = model(spike_train) # Shape: [num_steps, batch_size, num_classes]
            end_time = time.time()

            batch_time = end_time - start_time
            total_time += batch_time

            # Decode output by summing membrane potentials over time dimension
            scores = torch.sum(output_mem, dim=0) # Shape: [batch_size, num_classes]

            # Calculate accuracy for the batch
            _, predicted = torch.max(scores.data, 1)
            batch_correct = (predicted == labels).sum().item()
            total_correct += batch_correct
            total_samples += labels.size(0)
            total_batches += 1

            if (i + 1) % 20 == 0: # Print progress every 20 batches
                print(f"  Batch {i+1}/{len(test_loader)}: "
                      f"Accuracy: {100 * batch_correct / labels.size(0):.2f}%, "
                      f"Time: {batch_time:.4f}s")

    avg_accuracy = 100 * total_correct / total_samples if total_samples > 0 else 0
    avg_time = total_time / total_batches if total_batches > 0 else 0 # Average time per batch
    avg_time_per_sample = total_time / total_samples if total_samples > 0 else 0

    print("-" * 30)
    print(f"Evaluation Complete:")
    print(f"  Average Accuracy: {avg_accuracy:.2f}%")
    print(f"  Average Time per Batch: {avg_time:.4f}s")
    print(f"  Average Time per Sample: {avg_time_per_sample:.6f}s")
    print(f"  Total Samples: {total_samples}")
    print("-" * 30)

    return avg_accuracy, avg_time_per_sample

def main():
    parser = argparse.ArgumentParser(description="Evaluate a Spiking AlexNet model.")
    parser.add_argument('--weights', type=str, default=None, # e.g., 'results/alexnet_qcfs_normalized.pth'
                        help='Path to the trained and normalized QCFS model weights.')
    parser.add_argument('--thresholds', type=str, default=None, # e.g., 'results/snn_thresholds.pth'
                       help='Path to the saved SNN thresholds file.')
    parser.add_argument('--num_steps', type=int, default=20,
                        help='Number of time steps for SNN simulation.')
    parser.add_argument('--beta', type=float, default=0.95,
                        help='Membrane potential decay rate (beta) for LIF neurons.')
    parser.add_argument('--encode_gain', type=float, default=1.0,
                        help='Gain factor for rate encoding.')
    parser.add_argument('--results_dir', type=str, default='results/logs',
                        help='Directory to save evaluation results.')
    parser.add_argument('--model_name', type=str, default='snn_standard_alexnet',
                        help='Name for saving the results CSV file.')
    # Add debug flag
    parser.add_argument('--debug', action='store_true',
                        help='Run in debug mode (process one batch and print spike rates).')
    parser.add_argument('--debug_threshold', type=float, default=None,
                        help='(Optional, requires --debug) Override loaded thresholds with this fixed value.')

    args = parser.parse_args()

    # Validate debug_threshold usage
    if args.debug_threshold is not None and not args.debug:
        parser.error('--debug_threshold requires --debug to be set.')

    device = get_device()
    print(f"Using device: {device}")

    # Load dataset
    # Load test data using the function from data_loader
    # get_data_loaders reads config internally for path and batch size
    _, _, test_loader, _ = data_loader.get_data_loaders(augment=False) # We only need test_loader
    num_classes = config.get('num_classes', 10)

    # Load SNN model
    model = load_snn_model(
        qcfs_weights_path=args.weights, # Corrected argument name
        num_classes=num_classes,
        device=device,
        beta=args.beta
    )

    # Evaluate model
    avg_accuracy, avg_time_per_sample = evaluate(
        model=model,
        test_loader=test_loader,
        num_steps=args.num_steps,
        device=device,
        encode_gain=args.encode_gain,
        debug=args.debug, # Pass debug flag
        debug_threshold=args.debug_threshold # Pass debug threshold override
    )

    # Save results only if not in debug mode
    if not args.debug:
        # Ensure results directory exists
        os.makedirs(args.results_dir, exist_ok=True)
        results_file = os.path.join(args.results_dir, f"{args.model_name}_eval.csv")

        # Compute energy and power (skip if MAC-based energy fails for SNN)
        try:
            energy = calculate_energy(model, config['input_size'])
            inference_time = avg_time_per_sample
            power = calculate_power(energy, inference_time)
        except Exception as e:
            print(f"Warning: energy computation skipped: {e}")
            energy = 0.0
            inference_time = avg_time_per_sample
            power = 0.0

        # Use a real batch from the test set for fair operation counting
        batch_images, _ = next(iter(test_loader))
        batch_images = batch_images.to(device)
        # De-normalize and encode to spike trains
        mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1,3,1,1)
        std = torch.tensor([0.2023, 0.1994, 0.2010], device=device).view(1,3,1,1)
        images_denorm = batch_images * std + mean
        images_rescaled = torch.clamp(images_denorm, 0.0, 1.0)
        spike_train = encode_rate(images_rescaled, num_steps=args.num_steps, gain=args.encode_gain)
        # Count ops using real encoded input
        ac_count, spike_count = count_ac_operations(model, spike_train, args.num_steps)
        try:
            syops = count_syops(model, spike_train, args.num_steps)
        except Exception:
            syops = 0
        snn_mem_accesses = count_memory_access(model, spike_train, is_snn=True)
        _, snn_theo_energy = calculate_theoretical_energy(0, ac_count, spike_count, 0, snn_mem_accesses)
        projected_neuromorphic_energy = 0.1 * snn_theo_energy

        # Create DataFrame (include device for consistency)
        results_df = pd.DataFrame({
            'model_name': [args.model_name],
            'device': [str(device)],
            'weights': [args.weights if args.weights else 'Random Init'],
            'thresholds': [args.thresholds if args.thresholds else 'Default'],
            'num_steps': [args.num_steps],
            'beta': [args.beta],
            'encode_gain': [args.encode_gain],
            'accuracy': [avg_accuracy],
            'inference_time': [inference_time],
            'energy': [energy],
            'power': [power],
            'ac_ops': [ac_count],
            'syops': [syops],
            'spike_count': [spike_count],
            'snn_mem_accesses': [snn_mem_accesses],
            'snn_theoretical_energy': [snn_theo_energy],
            'projected_neuromorphic_energy': [projected_neuromorphic_energy]
        })

        # Save to CSV
        results_df.to_csv(results_file, index=False)
        print(f"Evaluation results saved to {results_file}")
    else:
        print("Debug mode active, skipping results saving.")

if __name__ == '__main__':
    main()