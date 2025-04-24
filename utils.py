import torch
import torch.nn as nn
import numpy as np
import time
from config import config

def compute_accuracy(outputs, labels):
    """Compute accuracy from model outputs and labels."""
    _, predicted = torch.max(outputs.data, 1)
    total = labels.size(0)
    correct = (predicted == labels).sum().item()
    return correct / total

def calibrate_input_gain(model, calib_loader, device):
    """Dynamic gain based on 99th percentile of input activations."""
    activations = []
    for x, _ in calib_loader:
        # x: batch of images
        activations.append(x.abs().max().item())
    if activations:
        perc = np.percentile(activations, 99)
        gain = 1.5 / perc if perc > 0 else 1.0
    else:
        gain = 1.0
    return gain

def count_mac_operations(model, input_data):
    """Count MAC operations for a model during a forward pass."""
    # Check if input_data is a tuple (like input_size) or a tensor
    if isinstance(input_data, tuple):
        input_size = (1, *input_data)  # Add batch dimension
        device = next(model.parameters()).device
        dummy_input = torch.randn(*input_size, device=device)
    elif isinstance(input_data, torch.Tensor):
        dummy_input = input_data
        if dummy_input.dim() == 3:  # Add batch dim if missing
            dummy_input = dummy_input.unsqueeze(0)
    else:
        raise TypeError("input_data must be a tuple (C, H, W) or a torch.Tensor")

    # Initialize counter
    macs = 0
    hooks = []

    # Define hook functions
    def conv_hook(module, input, output):
        # Get input dimensions robustly (handle 3D and 4D tensors)
        sz = input[0].size()
        if len(sz) == 4:
            batch_size, in_channels, in_h, in_w = sz
        elif len(sz) == 3:
            # Assume missing batch dimension (batch_size=1)
            in_channels, in_h, in_w = sz
            batch_size = 1
        else:
            raise ValueError(f"Unexpected input shape for Conv2d: {sz}")
        # Get output dimensions
        out_channels, out_h, out_w = output.size()[1:]
        
        # Kernel dimensions
        kernel_h, kernel_w = module.kernel_size
        
        # Calculate MACs for this conv layer
        # Each output element requires kernel_h * kernel_w * in_channels MACs
        macs_per_output_element = kernel_h * kernel_w * in_channels
        # Total MACs is macs_per_output_element * number of output elements
        macs_layer = macs_per_output_element * out_channels * out_h * out_w
        
        nonlocal macs
        macs += macs_layer

    def linear_hook(module, input, output):
        # Simpler MAC count for Linear
        macs_layer = module.in_features * module.out_features
        macs_layer *= input[0].size(0)  # Multiply by batch size
        nonlocal macs
        macs += macs_layer

    # Register hooks
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    # Run model to trigger hooks
    model.eval()
    with torch.no_grad():
        _ = model(dummy_input)

    # Remove hooks
    for h in hooks:
        h.remove()

    return int(macs)  # Return integer MACs

def calculate_energy(model, input_data, hardware_profile=None):
    """
    Calculate energy consumption based on model type and hardware profile.
    
    For CNNs, energy is calculated based on MAC operations.
    """
    # Use hardware profile from config or default values
    if hardware_profile is None:
        hardware_profile = config.get("hardware_profile", "default")

    # Get hardware-specific energy constants from config
    if hardware_profile in config.get("hardware_constants", {}):
        energy_per_mac = config["hardware_constants"][hardware_profile]["energy_per_mac"]
    else:
        # Fallback to default values
        energy_per_mac = 4.6e-12  # 4.6 pJ per MAC

    # Calculate energy based on MAC operations
    macs = count_mac_operations(model, input_data)
    energy = macs * energy_per_mac
    print(f"CNN detected. MACs: {macs}, Energy: {energy:.4e} J (using {energy_per_mac:.2e} J/MAC)")

    return energy

def calculate_inference_time(model, input_data, hardware_profile=None, warmup=5, repeats=10):
    """
    Calculate inference time for a model.
    
    Args:
        model: The model to evaluate
        input_data: Input data or shape
        hardware_profile: Hardware profile to use
        warmup: Number of warmup runs
        repeats: Number of timed runs
    
    Returns:
        Inference time in seconds
    """
    # Use hardware profile from config or default values
    if hardware_profile is None:
        hardware_profile = config.get("hardware_profile", "default")

    # Get hardware-specific constants
    if hardware_profile in config.get("hardware_constants", {}):
        gpu_flops = config["hardware_constants"][hardware_profile]["gpu_flops"]
    else:
        # Fallback to default
        gpu_flops = 10e12  # 10 TFLOPS default

    # Prepare input tensor
    if isinstance(input_data, tuple):
        input_size = (1, *input_data)  # Add batch dimension
        device = next(model.parameters()).device
        input_tensor = torch.randn(*input_size, device=device)
    else:
        input_tensor = input_data
        if input_tensor.dim() == 3:  # Add batch dim if missing
            input_tensor = input_tensor.unsqueeze(0)

    # Calculate theoretical time
    macs = count_mac_operations(model, input_data)
    flops = macs * 2  # Approximate FLOPS as 2 * MACs
    theoretical_time = flops / gpu_flops if gpu_flops > 0 else 0

    # Measure actual inference time
    model.eval()

    # Warmup runs
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_tensor)

    # Measure inference time
    if torch.cuda.is_available():
        # Use CUDA events for more accurate GPU timing
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        with torch.no_grad():
            start_event.record()
            for _ in range(repeats):
                _ = model(input_tensor)
            end_event.record()

        # Synchronize and get time in seconds
        torch.cuda.synchronize()
        measured_time = start_event.elapsed_time(end_event) / (1000 * repeats)  # Convert ms to seconds
    else:
        # Fallback to CPU timing
        with torch.no_grad():
            start_time = time.time()
            for _ in range(repeats):
                _ = model(input_tensor)
            measured_time = (time.time() - start_time) / repeats

    print(f"CNN detected. MACs: {macs}, Measured Time: {measured_time:.4e} s, Theoretical: {theoretical_time:.4e} s")
    return measured_time  # Return measured time

def calculate_power(energy, inference_time):
    """Calculate power consumption (Energy / Time)."""
    if inference_time is None or inference_time == 0:
        print("Warning: Cannot calculate power due to zero or None inference time.")
        return 0
    power = energy / inference_time
    print(f"Power: {power:.4f} W")
    return power

# --- Theoretical Energy and Operation Counting for Fair Comparison ---
def count_ac_operations(model, input_data, time_steps):
    """
    Count AC operations and spike events for an SNN over given time steps.
    """
    # Prepare sample input
    if isinstance(input_data, tuple):
        input_size = (1, *input_data)
        device = next(model.parameters()).device
        sample = torch.randn(*input_size, device=device)
    elif isinstance(input_data, torch.Tensor):
        sample = input_data.to(next(model.parameters()).device)
        if sample.dim() == 3:
            sample = sample.unsqueeze(0)
    else:
        raise TypeError("input_data must be tuple or torch.Tensor")

    ac_ops = 0
    spike_ops = 0

    # Hook to count spikes (assumes out>0 indicates spike)
    spike_counts = []
    def hook_fn(module, inp, out):
        spike_counts.append(int((out > 0).sum().item()))

    hooks = []
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(hook_fn))

    model.eval()
    with torch.no_grad():
        for _ in range(time_steps):
            spike_counts.clear()
            _ = model(sample)
            frame_spikes = sum(spike_counts)
            ac_ops += frame_spikes
            spike_ops += frame_spikes

    for h in hooks:
        h.remove()

    return ac_ops, spike_ops


def count_syops(model, input_data, time_steps):
    """
    Count spike-triggered synaptic operations (SyOps) for an SNN over given time steps.
    SyOps = sum over all layers and time steps of (number of output spikes * fan-out for that layer)
    """
    # Prepare sample input
    if isinstance(input_data, tuple):
        input_size = (1, *input_data)
        device = next(model.parameters()).device
        sample = torch.randn(*input_size, device=device)
    elif isinstance(input_data, torch.Tensor):
        sample = input_data.to(next(model.parameters()).device)
        if sample.dim() == 3:
            sample = sample.unsqueeze(0)
    else:
        raise TypeError("input_data must be tuple or torch.Tensor")

    total_syops = 0
    layer_fanouts = []
    spike_counts_per_layer = []

    # Build list of layers to monitor (Conv2d, Linear)
    layers = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            # Fan-out: number of output channels * kernel size
            fan_out = m.out_channels * m.kernel_size[0] * m.kernel_size[1]
            layers.append((m, fan_out))
        elif isinstance(m, nn.Linear):
            fan_out = m.out_features
            layers.append((m, fan_out))

    # Register hooks to count spikes per layer
    spike_counts = [0 for _ in layers]
    def make_hook(idx):
        def hook(module, inp, out):
            # For snnTorch, output may be (mem, spk) or just spk
            spk = out[1] if isinstance(out, (tuple, list)) and len(out) > 1 else out
            spike_counts[idx] += int((spk > 0).sum().item())
        return hook
    hooks = []
    for i, (layer, _) in enumerate(layers):
        hooks.append(layer.register_forward_hook(make_hook(i)))

    model.eval()
    with torch.no_grad():
        for _ in range(time_steps):
            # Reset spike counts
            for i in range(len(spike_counts)):
                spike_counts[i] = 0
            _ = model(sample)
            # Sum SyOps for this timestep
            for i, (_, fan_out) in enumerate(layers):
                total_syops += spike_counts[i] * fan_out

    for h in hooks:
        h.remove()

    return total_syops

def count_memory_access(model, sample, is_snn=False):
    """
    Estimate memory access energy for model.
    """
    MEM_COST = {'DRAM': 2e-9, 'SRAM': 20e-12}
    mem_energy = 0.0
    # Get spatial dims
    if isinstance(sample, torch.Tensor):
        H, W = sample.shape[-2:]
    else:
        H = W = None

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            weight_elems = module.weight.numel()
            mem_energy += (weight_elems * 4 / 32) * MEM_COST['DRAM']
            if is_snn and H and W:
                act_bytes = H * W * module.out_channels / 8
            else:
                act_bytes = H * W * module.out_channels * 4
            mem_energy += (act_bytes / 32) * MEM_COST['SRAM']
        elif isinstance(module, nn.Linear):
            weight_elems = module.weight.numel()
            mem_energy += (weight_elems * 4 / 32) * MEM_COST['DRAM']
            if is_snn:
                act_bytes = module.out_features / 8
            else:
                act_bytes = module.out_features * 4
            mem_energy += (act_bytes / 32) * MEM_COST['SRAM']

    return mem_energy

def calculate_theoretical_energy(mac_count, ac_count, spike_count, ann_mem, snn_mem):
    """
    Calculate theoretical energy for ANN and SNN.
    """
    ann_energy = mac_count * 4.6e-12 + ann_mem
    snn_energy = ac_count * 0.9e-12 + spike_count * 0.1e-12 + snn_mem
    return ann_energy, snn_energy

# --- ANN-to-SNN Conversion Utilities ---

# --- Layer-wise Weight Normalization ---
def normalize_weights(model, calib_loader, time_steps=20):
    """
    Performs single-pass layer-wise weight normalization and calculates SNN thresholds.
    Weights of Conv/Linear layers are normalized based on the maximum activation
    of the subsequent activation layer (e.g., QCFS) observed during calibration.
    SNN thresholds are calculated based on these maximum activations.

    Args:
        model (nn.Module): The ANN model (e.g., AlexNetQCFS).
        calib_loader (DataLoader): DataLoader for calibration dataset.
        time_steps (int): Number of SNN simulation steps (T) for threshold scaling.

    Returns:
        dict: A dictionary mapping SNN layer names (corresponding to ANN activation
              layers) to their calculated thresholds.
    """
    print("Starting single-pass weight normalization and threshold calculation...")
    device = next(model.parameters()).device
    model.eval()

    # 1. Collect layer information and identify layers for normalization/hooking
    layers_info = [] # Stores tuples: (act_name, layer_to_normalize_module, activation_module)
    activation_layer_names = []
    module_list = list(model.named_modules())

    print("Identifying layers for normalization and activation hooking:")
    for i, (name, module) in enumerate(module_list):
        # Check if the current module is an activation layer (e.g., QCFS)
        if module.__class__.__name__.lower().startswith("qcfs"):
            activation_layer_names.append(name)
            print(f"  Found activation layer: {name}")
            # Find the preceding Conv2d or Linear layer to normalize
            preceding_layer_module = None
            preceding_layer_name = "None"
            for j in range(i - 1, -1, -1):
                prev_name, prev_module = module_list[j]
                if isinstance(prev_module, (nn.Conv2d, nn.Linear)):
                    preceding_layer_module = prev_module
                    preceding_layer_name = prev_name
                    print(f"    Found preceding layer to normalize: {preceding_layer_name}")
                    break # Found the closest preceding layer

            if preceding_layer_module:
                layers_info.append((name, preceding_layer_module, module))
            else:
                 print(f"    Warning: No preceding Conv/Linear layer found for {name}")

    if not layers_info:
        print("Warning: No activation layers with preceding Conv/Linear layers found.")
        return {}

    # 2. Collect max activations in a SINGLE pass without modifying weights
    max_activations = {}
    hooks = []

    # Hook function to record maximum activation
    def record_max_activation(name):
        def hook(module, input, output):
            # Detach, compute absolute max, move to CPU (if needed), get item
            current_max = output.detach().abs().max().item()
            if name not in max_activations or current_max > max_activations[name]:
                max_activations[name] = current_max
        return hook

    # Register hooks for activation layers identified in layers_info
    print("\nRegistering hooks for max activation recording...")
    for act_name, _, activation_module in layers_info:
        hooks.append(activation_module.register_forward_hook(record_max_activation(act_name)))
        print(f"  Registered hook on: {act_name}")

    # Run calibration pass to record max activations
    print(f"\nRunning calibration ({len(calib_loader)} batches) to record max activations (single pass)...")
    with torch.no_grad():
        for i, (x, _) in enumerate(calib_loader):
            x = x.to(device)
            _ = model(x) # Forward pass triggers hooks
            if (i + 1) % 10 == 0 or (i + 1) == len(calib_loader):
                 print(f"  Calibration batch {i+1}/{len(calib_loader)} processed.")

    # Remove hooks
    for h in hooks:
        h.remove()
    print("Hooks removed.")

    print("\nMax activations recorded (SINGLE PASS):")
    for name, max_val in max_activations.items():
        print(f"  {name}: {max_val:.6f}")

    # 3. Apply normalization in a single step using recorded max activations
    print("\nApplying normalization (single pass)...")
    normalized_count = 0
    skipped_layers = []
    epsilon = 1e-6 # Prevent division by zero

    for act_name, layer_to_normalize, _ in layers_info:
        layer_name = [name for name, mod in model.named_modules() if mod is layer_to_normalize][0]
        if act_name in max_activations:
            max_act = max_activations[act_name]
            if max_act > epsilon:
                # Normalize weights and bias by dividing by the max activation
                scale_factor = max_act
                layer_to_normalize.weight.data.div_(scale_factor)
                if layer_to_normalize.bias is not None:
                    layer_to_normalize.bias.data.div_(scale_factor)
                print(f"  Normalized layer '{layer_name}' weights/bias using max_act ({max_act:.4f}) from '{act_name}'")
                normalized_count += 1
            else:
                print(f"  Skipping normalization for layer '{layer_name}' (max activation from '{act_name}' is zero or too small: {max_act:.6f})")
                skipped_layers.append(layer_name)
        else:
            print(f"  Warning: No max activation recorded for '{act_name}'. Cannot normalize preceding layer '{layer_name}'.")
            skipped_layers.append(layer_name)

    print(f"\nSingle-pass weight normalization complete. Normalized {normalized_count} layers.")
    if skipped_layers:
        print(f"  Skipped normalization for layers: {list(set(skipped_layers))}") # Use set to avoid duplicates

    # 4. Calculate SNN thresholds using the same max activations
    print("\nCalculating SNN thresholds...")
    snn_thresholds = {}
    for act_name in activation_layer_names: # Iterate through all found activation layers
        if act_name in max_activations:
            max_act = max_activations[act_name]
            if max_act > epsilon:
                # Threshold = time_steps * max_activation (Correct formula)
                threshold = time_steps * max_act
                snn_thresholds[act_name] = threshold
                print(f"  Threshold for SNN layer corresponding to '{act_name}': {threshold:.6f} (max_act={max_act:.4f}, T={time_steps})")
            else:
                print(f"  Skipping threshold calculation for '{act_name}' (max activation zero or too small), setting threshold to 0.0")
                snn_thresholds[act_name] = 0.0 # Assign a default threshold
        else:
             # This case might happen if an activation layer didn't have a preceding layer in layers_info
             print(f"  Warning: No max activation recorded for '{act_name}', cannot calculate threshold. Setting threshold to 1.0")
             snn_thresholds[act_name] = 1.0 # Assign a default threshold

    print("SNN threshold calculation complete.")
    return snn_thresholds


def encode_direct(x, num_steps=16):
    """
    Encodes input tensor into spike trains using direct coding.
    Input values are normalized to [0, 1] and used as the probability
    of firing at each time step.

    Args:
        x (torch.Tensor): Input tensor (e.g., image batch).
        num_steps (int): Number of time steps for the SNN simulation.

    Returns:
        torch.Tensor: Spike train tensor with shape [num_steps, *x.shape].
    """
    if x.max() <= 0: # Avoid division by zero or negative max
        print("Warning: Input tensor max value is <= 0 in encode_direct. Returning zeros.")
        return torch.zeros(num_steps, *x.shape, device=x.device, dtype=torch.float)

    x_norm = x / x.max()  # Scale to [0,1]
    # Expand dimensions to [num_steps, batch, channels, height, width]
    # Compare with random numbers to generate spikes
    spike_train = (x_norm.unsqueeze(0).expand(num_steps, -1, -1, -1, -1) > torch.rand(num_steps, *x.shape, device=x.device)).float()
    return spike_train


# --- SNN Input Encoding ---
def encode_rate(x, num_steps, gain=1.0):
    """Rate encoding: Converts input tensor x into spike trains over num_steps."""
    x_scaled = x * gain
    # Generate spikes proportional to input intensity (allowing oversaturation)
    return (x_scaled.unsqueeze(0).expand(num_steps, *x.shape) > torch.rand(num_steps, *x.shape, device=x.device)).float()

    # Expand dimensions and compare with random numbers
    spike_train = (x_scaled.unsqueeze(0).expand(num_steps, -1, -1, -1, -1) > torch.rand(num_steps, *x.shape, device=x.device)).float()
    return spike_train
