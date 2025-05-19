import torch
import torch.nn as nn
import numpy as np
import time
from config import config
from torch.ao.quantization import DeQuantStub, QuantStub # For type checking if needed
# Import specific quantized module types
from torch.ao.nn.quantized.modules.conv import Conv2d as QuantizedConv2d
from torch.ao.nn.quantized.modules.linear import Linear as QuantizedLinear
import snntorch
import pandas as pd # Added for potential NaN checks

# --- Standard Theoretical Energy Constants (Placeholder - Update with cited values) ---
# TODO: Find and cite sources for these values (e.g., Horowitz 2014, Eyeriss paper, etc.)
# Values below are illustrative based on previous visualize.py values.
E_MAC_32BIT_J = 4.6e-12  # Energy for a 32-bit floating-point Multiply-Accumulate
E_MAC_8BIT_J = 0.2e-12   # Energy for an 8-bit integer Multiply-Accumulate
E_AC_8BIT_J = 0.03e-12  # Energy for an 8-bit integer Accumulate (Add) - typical for SNNs
E_MEM_J_PER_BYTE = (640e-12) / 4.0 # Energy for accessing one byte from DRAM (derived from 32-bit access)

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
    """Count MAC operations for a model during a forward pass.
    Handles standard and quantized Conv/Linear layers."""
    if isinstance(input_data, tuple):
        input_size = (1, *input_data)
        device = next(model.parameters()).device
        dummy_input = torch.randn(*input_size, device=device)
    elif isinstance(input_data, torch.Tensor):
        dummy_input = input_data
        if dummy_input.dim() == 3:
            dummy_input = dummy_input.unsqueeze(0)
        # If input is quantized, dequantize for models that might start with QuantStub
        # but internal layers might expect float if not fully converted/prepared.
        # However, for op counting, model(dummy_input) should work if model is already converted.
    else:
        raise TypeError("input_data must be a tuple (C, H, W) or a torch.Tensor")

    macs = 0
    hooks = []

    def conv_hook(module, input_val, output_val):
        nonlocal macs
        inp = input_val[0] # input is a tuple
        # For quantized conv, input might be quantized. Output is also quantized.
        # The .weight() method for quantized conv returns the dequantized weight for shape.
        # Or, module.weight is the qparam for the weight.
        
        # Dequantize input and output if they are quantized to get shapes if necessary,
        # but usually, .size() works on quantized tensors too.
        # inp_shape = inp.dequantize().size() if inp.is_quantized else inp.size()
        # output_shape = output_val.dequantize().size() if output_val.is_quantized else output_val.size()
        inp_shape = inp.size()
        output_shape = output_val.size()

        if len(inp_shape) == 4: # Batch, Cin, Hin, Win
            in_channels = inp_shape[1]
        elif len(inp_shape) == 3: # Cin, Hin, Win (Batch assumed 1)
            in_channels = inp_shape[0]
        else:
            # print(f"Skipping conv MAC count for input shape {inp_shape}")
            return

        out_channels = output_shape[1]
        output_height = output_shape[2]
        output_width = output_shape[3]
        
        kernel_h, kernel_w = module.kernel_size
        
        # MACs = Cin * Cout * K_h * K_w * H_out * W_out (This is total FLOPs for conv, MACs = FLOPs/2)
        # More precise: MACs = Cin * K_h * K_w * H_out * W_out * Cout (Number of output elements * ops per element)
        # Ops per output element = Cin * K_h * K_w
        # macs_layer = in_channels * kernel_h * kernel_w * output_height * output_width * out_channels # This is too high
        macs_layer = (in_channels * kernel_h * kernel_w) * (out_channels * output_height * output_width) # Ops per input channel * num output positions
        # Correct: (num_input_neurons_to_one_output_neuron) * (num_output_neurons)
        # For Conv: (C_in * K_h * K_w) * (C_out * H_out * W_out) -- This is total multiplications.
        # A MAC is one multiply and one accumulate.
        # Each output pixel in each output channel: C_in * K_h * K_w MACs
        macs_per_output_pixel = in_channels * kernel_h * kernel_w
        total_output_pixels = out_channels * output_height * output_width
        macs_layer = macs_per_output_pixel * total_output_pixels
        macs += macs_layer


    def linear_hook(module, input_val, output_val):
        nonlocal macs
        inp = input_val[0]
        # For QuantizedLinear, in_features and out_features are attributes.
        # module.weight() gives dequantized weight, module.bias() dequantized bias.
        macs_layer = module.in_features * module.out_features
        macs_layer *= inp.size(0) if inp.dim() > 1 else 1 # Batch size
        macs += macs_layer

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, QuantizedConv2d)):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, (nn.Linear, QuantizedLinear)):
            hooks.append(m.register_forward_hook(linear_hook))

    model.eval()
    with torch.no_grad():
        # If dummy_input is quantized and model starts with DeQuantStub, it might error.
        # The model passed here should be the final, evaluable model.
        # If model is from torch.ao.quantization.convert, it expects float input if it has QuantStub
        # or quantized input if it does not have QuantStub at the beginning.
        # The dummy_input for QuantizedSNNAlexNet should be float.
        _ = model(dummy_input)

    for h in hooks:
        h.remove()
    return int(macs)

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
    print("DEBUG_CM_AC_OPS: Entered count_ac_operations.")
    device = None
    try:
        params_list = list(model.parameters())
        device = params_list[0].device if params_list else torch.device('cpu') 
        print(f"DEBUG_CM_AC_OPS: Model device: {device}")
    except Exception as e:
        print(f"DEBUG_CM_AC_OPS: Error getting model device: {type(e).__name__}: {e}. Defaulting to CPU.")
        device = torch.device('cpu')

    if isinstance(input_data, tuple):
        input_size = (1, *input_data) 
        sample_input = torch.randn(*input_size, device=device)
        print(f"DEBUG_CM_AC_OPS: Created sample_input from tuple, shape: {sample_input.shape}")
    elif isinstance(input_data, torch.Tensor):
        sample_input = input_data.to(device)
        print(f"DEBUG_CM_AC_OPS: Using input_data tensor, shape: {sample_input.shape}, device: {sample_input.device}")
    else:
        raise TypeError("input_data must be tuple (C,H,W) or torch.Tensor (B,C,H,W or T,B,C,H,W)")

    if sample_input.dim() == 5:
        print(f"DEBUG_CM_AC_OPS: input_data was 5D (shape {sample_input.shape}), taking first frame for base sample_input.")
        sample_input = sample_input[0]
    elif sample_input.dim() != 4:
         raise ValueError(f"Sample input for count_ac_operations (after initial processing) must be 4D (B,C,H,W), got {sample_input.shape}")
    print(f"DEBUG_CM_AC_OPS: Final base sample_input shape for SNN sequence: {sample_input.shape}")

    observed_spikes_current_frame = []
    def spike_counting_hook(module, inp, out):
        spikes_in_frame = 0
        if isinstance(module, snntorch.Leaky):
            if isinstance(out, tuple) and len(out) == 2: # (mem, spk)
                spk = out[1]
                spikes_in_frame = (spk > 0).sum().item()
            # else: print(f"DEBUG Leaky hook: output not tuple or wrong len: {type(out)}")
        elif isinstance(module, (nn.Conv2d, QuantizedConv2d, nn.Linear, QuantizedLinear)):
            act_tensor = out.dequantize() if hasattr(out, 'is_quantized') and out.is_quantized else out
            spikes_in_frame = (act_tensor > 0).sum().item()
        # else: print(f"DEBUG hook: not Leaky or Conv/Linear: {type(module)}")
        
        if spikes_in_frame > 0:
            # print(f"DEBUG hook on {type(module).__name__}: observed {spikes_in_frame} spikes.")
            observed_spikes_current_frame.append(spikes_in_frame)
        # else: print(f"DEBUG hook on {type(module).__name__}: observed 0 spikes.")

    hooks = []
    try:
        print("DEBUG_CM_AC_OPS: Registering hooks...")
        has_snn_neurons = any(isinstance(m, snntorch.Leaky) for m in model.modules())
        if has_snn_neurons:
            print("DEBUG_CM_AC_OPS: SNN Leaky neurons found, hooking them.")
            for m_name, m in model.named_modules(): # Use named_modules for better debug
                if isinstance(m, snntorch.Leaky):
                    # print(f"DEBUG count_ac_ops: Hooking Leaky layer: {m_name}")
                    hooks.append(m.register_forward_hook(spike_counting_hook))
        else:
            print("DEBUG_CM_AC_OPS: No SNN Leaky neurons, hooking Conv/Linear.")
            for m_name, m in model.named_modules():
                if isinstance(m, (nn.Conv2d, QuantizedConv2d, nn.Linear, QuantizedLinear)):
                    # print(f"DEBUG count_ac_ops: Hooking Conv/Linear layer: {m_name}")
                    hooks.append(m.register_forward_hook(spike_counting_hook))
        print(f"DEBUG_CM_AC_OPS: Registered {len(hooks)} hooks.")
    except StopIteration:
        print("DEBUG_CM_AC_OPS: StopIteration during hook registration!")
        return 0,0
    except Exception as e:
        print(f"DEBUG_CM_AC_OPS: Exception during hook registration! Type: {type(e).__name__}, Error: {e}")
        return 0,0

    if not hooks:
        print("DEBUG_CM_AC_OPS: No hooks were registered. Returning 0, 0.")
        return 0, 0

    model.eval()
    total_ac_ops = 0
    total_spike_ops = 0
    with torch.no_grad():
        snn_model_input = None
        if sample_input.dim() == 4: # B, C, H, W
            # For snntorch models, repeat input for T steps
            # For SpikingJelly or other SNNs not using snntorch.Leaky for hooks,
            # we will loop and pass 4D input.
            snn_model_input = sample_input.unsqueeze(0).repeat(time_steps, 1, 1, 1, 1) # T, B, C, H, W
            print(f"DEBUG_CM_AC_OPS: Prepared base snn_model_input shape {snn_model_input.shape} for potential direct SNN model call.")
        else:
            print(f"DEBUG_CM_AC_OPS: ERROR - sample_input was not 4D before model call ({sample_input.shape}). This should not happen.")
            for h in hooks: h.remove()
            return 0,0
        
        try:
            observed_spikes_current_frame.clear() # Clear before model call(s)
            if has_snn_neurons: # Existing logic for snntorch.Leaky based models
                print(f"DEBUG_CM_AC_OPS: About to call snntorch-style model(snn_model_input) of type {type(model).__name__}")
                _ = model(snn_model_input) 
                print("DEBUG_CM_AC_OPS: snntorch-style model(snn_model_input) call completed.")
            else: # Logic for SpikingJelly or other SNNs where hooks are on Conv/Linear
                print(f"DEBUG_CM_AC_OPS: About to loop {time_steps} times for non-snntorch SNN model {type(model).__name__} with 4D input.")
                for t_step in range(time_steps):
                    # Pass the 4D sample_input (Batch, C, H, W)
                    _ = model(sample_input) 
                    if (t_step + 1) % 10 == 0 or (t_step + 1) == time_steps:
                        print(f"DEBUG_CM_AC_OPS: Looped model call, step {t_step + 1}/{time_steps} completed.")
                print("DEBUG_CM_AC_OPS: Looped model calls completed.")

        except StopIteration as si:
            print(f"DEBUG_CM_AC_OPS: StopIteration caught during model call! Error: {si}")
            for h in hooks: h.remove()
            return 0,0 
        except Exception as e:
            print(f"DEBUG_CM_AC_OPS: Exception caught during model call! Type: {type(e).__name__}, Error: {e}")
            # import traceback; traceback.print_exc() # For more detailed stack trace if needed
            for h in hooks: h.remove()
            return 0,0
            
        all_observed_spikes = list(observed_spikes_current_frame) 
        total_spike_ops = sum(all_observed_spikes)
        total_ac_ops = total_spike_ops # As per current definition
        print(f"DEBUG_CM_AC_OPS: Spikes collected: {len(all_observed_spikes)} entries, Sum: {total_spike_ops}.")
        
    for h in hooks:
        h.remove()
    print("DEBUG_CM_AC_OPS: Hooks removed.")
    
    print(f"DEBUG_CM_AC_OPS: Returning ac_ops={total_ac_ops}, spike_ops={total_spike_ops}, num_hooks_used={len(hooks)} (at return)")
    return total_ac_ops, total_spike_ops


def count_memory_access(model, sample_input_or_shape, is_snn=False, time_steps_from_caller=None, batch_size=1):
    print(f"DEBUG_CM_MEM: Entered count_memory_access. is_snn={is_snn}, batch_size_param={batch_size}")
    parameter_bytes = 0
    activation_bytes_list = []
    hooks = []
    
    try:
        model_params_iter = iter(model.parameters())
        first_param = next(model_params_iter)
        current_model_device = first_param.device
        print(f"DEBUG_CM_MEM: Model device successfully determined: {current_model_device}")
    except StopIteration:
        print("DEBUG_CM_MEM: Model has no parameters! Defaulting to CPU.")
        current_model_device = torch.device('cpu')
    except Exception as e_dev:
        print(f"DEBUG_CM_MEM: Error getting model device: {type(e_dev).__name__} - {e_dev}. Defaulting to CPU.")
        current_model_device = torch.device('cpu')

    model.eval()
    print(f"DEBUG_CM_MEM: model.eval() called.")

    # --- Determine input C, H, W ---
    C, H, W = -1, -1, -1 # Initialize to invalid values
    print(f"DEBUG_CM_MEM: sample_input_or_shape type: {type(sample_input_or_shape)}")
    if isinstance(sample_input_or_shape, torch.Tensor):
        s = sample_input_or_shape.shape
        print(f"DEBUG_CM_MEM: sample_input_or_shape is tensor with shape: {s}")
        if len(s) == 5: # (T,N,C,H,W)
            C, H, W = s[-3], s[-2], s[-1]
        elif len(s) == 4: # (N,C,H,W)
            C, H, W = s[1], s[2], s[3] 
        elif len(s) == 3: # (C,H,W)
             C, H, W = s[0], s[1], s[2]
        else:
            print(f"ERROR_CM_MEM: Unsupported tensor dimensions {len(s)} for shape {s}")
            raise ValueError(f"Unsupported sample_input_or_shape tensor dimensions: {len(s)}")
    elif isinstance(sample_input_or_shape, (list, tuple)) and len(sample_input_or_shape) >= 3:
        s_tuple = sample_input_or_shape
        print(f"DEBUG_CM_MEM: sample_input_or_shape is tuple/list: {s_tuple}")
        C, H, W = s_tuple[-3], s_tuple[-2], s_tuple[-1]
    else:
        print(f"ERROR_CM_MEM: Invalid sample_input_or_shape type/len: {sample_input_or_shape}")
        raise ValueError(f"Invalid sample_input_or_shape: {sample_input_or_shape}")
    print(f"DEBUG_CM_MEM: Determined C={C}, H={H}, W={W}")
    
    batch_size_for_calc = batch_size # Using the function parameter
    print(f"DEBUG_CM_MEM: batch_size_for_calc set to {batch_size_for_calc}")

    # --- Register hooks to capture activation sizes ---
    def hook_fn(module, input, output):
        try:
            # print(f"Hook triggered for {type(module).__name__}. Output type: {type(output)}") # Keep commented for now
            if isinstance(output, torch.Tensor):
                # print(f"  Output shape: {output.shape}, nelements: {output.nelement()}, el_size: {output.element_size()}") # Keep commented
                activation_bytes_list.append(output.nelement() * output.element_size())
            elif isinstance(output, tuple):
                # print(f"  Output is tuple, len: {len(output)}") # Keep commented
                for i, out_tensor in enumerate(output):
                    if isinstance(out_tensor, torch.Tensor):
                        # print(f"    Tuple element {i} shape: {out_tensor.shape}, nelements: {out_tensor.nelement()}, el_size: {out_tensor.element_size()}") # Keep commented
                        activation_bytes_list.append(out_tensor.nelement() * out_tensor.element_size())
                    # else:
                        # print(f"    Tuple element {i} is not a tensor: {type(out_tensor)}") # Keep commented
            # else:
                # print(f"  Output is not a Tensor or Tuple: {type(output)}") # Keep commented
        except Exception as e_hook:
            print(f"ERROR_CM_HOOK: Error in hook_fn for {type(module).__name__}: {e_hook}")
    
    print(f"DEBUG_CM_MEM: Starting parameter counting and hook registration loop.")
    module_counter = 0
    for module in model.modules():
        module_counter += 1
        # print(f"DEBUG_CM_MEM: Processing module {module_counter}: {type(module).__name__}")
        if not list(module.children()): # Leaf module
            # print(f"DEBUG_CM_MEM:   It's a leaf module. Registering hook.")
            try:
                hooks.append(module.register_forward_hook(hook_fn))
            except Exception as e_hook_reg:
                print(f"ERROR_CM_MEM: Failed to register hook for {type(module).__name__}: {e_hook_reg}")
            
            # Parameter counting
            try:
                for param_idx, param in enumerate(module.parameters()):
                    # print(f"DEBUG_CM_MEM:     Param {param_idx} shape {param.shape}")
                    parameter_bytes += param.nelement() * param.element_size()
            except Exception as e_param:
                 print(f"ERROR_CM_MEM: Failed to count parameters for {type(module).__name__}: {e_param}")
    print(f"DEBUG_CM_MEM: Finished parameter counting and hook registration. Total modules processed: {module_counter}, Hooks registered: {len(hooks)}")

    # --- Prepare input and run model ---
    # current_model_device already determined
    
    is_snn_model_with_internal_time_loop = hasattr(model, 'time_steps') and callable(getattr(model, 'forward', None))
    print(f"DEBUG_CM_MEM: is_snn_model_with_internal_time_loop: {is_snn_model_with_internal_time_loop}")

    current_input_shape = None
    T_for_model_avg_division = -1

    if is_snn_model_with_internal_time_loop:
        if is_snn:  
            T_internal = getattr(model, 'time_steps')
            current_input_shape = (T_internal, batch_size_for_calc, C, H, W)
            T_for_model_avg_division = T_internal 
        else:  
            current_input_shape = (1, batch_size_for_calc, C, H, W) 
            T_for_model_avg_division = getattr(model, 'time_steps', 1)
        
        print(f"DEBUG_CM_MEM: Path A1: current_input_shape={current_input_shape}, T_for_avg={T_for_model_avg_division}")
        sample_proper_input = torch.randn(current_input_shape, device=current_model_device)
        print(f"DEBUG_CM_MEM: Successfully created sample_proper_input of shape {sample_proper_input.shape} on {sample_proper_input.device}")

        print(f"DEBUG_CM_MEM: About to call model ({type(model).__name__}) with input of shape {sample_proper_input.shape}")
        model(sample_proper_input) 
        print(f"DEBUG_CM_MEM: Successfully called model ({type(model).__name__}). Activation list length: {len(activation_bytes_list)}")

    else: 
        if is_snn: 
            T_loop_external = time_steps_from_caller if time_steps_from_caller is not None else 1
            input_sequence_5d = torch.randn((T_loop_external, batch_size_for_calc, C, H, W), device=current_model_device)
            print(f"DEBUG_CM_MEM: Path B1: Successfully created input_sequence_5d of shape {input_sequence_5d.shape} for external SNN loop.")
            for t_step in range(T_loop_external):
                current_slice = input_sequence_5d[t_step, ...]
                print(f"DEBUG_CM_MEM: SNN Loop t={t_step}, calling model with slice shape {current_slice.shape}")
                model(current_slice)
                print(f"DEBUG_CM_MEM: SNN Loop t={t_step}, model call done. Activation list length: {len(activation_bytes_list)}")
            T_for_model_avg_division = T_loop_external 
        else: 
            current_input_shape = (batch_size_for_calc, C, H, W)
            print(f"DEBUG_CM_MEM: Path B2 (ANN): current_input_shape={current_input_shape}")
            sample_proper_input = torch.randn(current_input_shape, device=current_model_device)
            print(f"DEBUG_CM_MEM: Successfully created sample_proper_input of shape {sample_proper_input.shape} for ANN path.")
            print(f"DEBUG_CM_MEM: About to call model ({type(model).__name__}) with input of shape {sample_proper_input.shape} for ANN path.")
            model(sample_proper_input)
            print(f"DEBUG_CM_MEM: Successfully called model ({type(model).__name__}) for ANN path. Activation list length: {len(activation_bytes_list)}")
            T_for_model_avg_division = 1

    # --- Cleanup and calculation ---
    print(f"DEBUG_CM_MEM: Starting cleanup. Hooks to remove: {len(hooks)}")
    for hook_idx, hook in enumerate(hooks):
        try:
            hook.remove()
        except Exception as e_hook_rm:
            print(f"ERROR_CM_MEM: Failed to remove hook {hook_idx}: {e_hook_rm}")
    hooks.clear()
    print(f"DEBUG_CM_MEM: Hooks removed and cleared.")
    
    total_activation_bytes_summed = sum(activation_bytes_list)
    print(f"DEBUG_CM_MEM: total_activation_bytes_summed = {total_activation_bytes_summed}")

    avg_activation_bytes_per_pass = 0
    if T_for_model_avg_division > 0:
        avg_activation_bytes_per_pass = total_activation_bytes_summed / T_for_model_avg_division
    else:
        print(f"WARNING_CM_MEM: T_for_model_avg_division is {T_for_model_avg_division}, cannot average activations normally. Using raw sum.")
        avg_activation_bytes_per_pass = total_activation_bytes_summed
    print(f"DEBUG_CM_MEM: avg_activation_bytes_per_pass = {avg_activation_bytes_per_pass}")

    final_mem_access = parameter_bytes + avg_activation_bytes_per_pass
    print(f"DEBUG_CM_MEM: Final calculation before return -> "
          f"parameter_bytes={parameter_bytes:.2f}, "
          f"activation_bytes_summed_raw={total_activation_bytes_summed:.2f}, "
          f"T_for_model_avg_division={T_for_model_avg_division}, "
          f"avg_activation_bytes_per_pass={avg_activation_bytes_per_pass:.2f}, "
          f"is_snn_flag_param={is_snn}, "
          f"is_snn_model_with_internal_time_loop_detected={is_snn_model_with_internal_time_loop}, "
          f"RETURN_VALUE={final_mem_access:.2f}")

    return final_mem_access

def count_syops(model, input_data, time_steps):
    # This is a placeholder if it was removed. Ideally, it should call count_ac_operations
    # or have its own SyOps counting logic if different from AC ops.
    # For now, let's assume it's similar to AC ops for SNNs if it's being used.
    # ac_ops, _ = count_ac_operations(model, input_data, time_steps)
    # return ac_ops 
    # Reverting to a simple pass-through to count_ac_ops as per previous use cases if SyOps = AC_Ops
    # This function might need its own unique debug prints if it has complex logic.
    print(f"DEBUG_CM_SYOPS: count_syops called. Relaying to count_ac_operations.")
    return count_ac_operations(model, input_data, time_steps)[0] # Return only the first element (AC ops as SyOps)

def calculate_theoretical_energy(mac_count, ac_count, spike_count, ann_mem_bytes, snn_mem_bytes):
    print(f"DEBUG_CM_THEO_NRG: Calculating theoretical energy.")
    # Energy constants (ensure they are defined or loaded from config)
    E_MAC_J = 4.6e-12  # Example: 32-bit MAC
    E_AC_J = 0.9e-12   # Example: 32-bit AC
    # E_SPIKE_J = 0.1e-12 # Example, if spike energy is separate from AC for theoretical SNN
    E_MEM_J_PER_BYTE_ANN = (640e-12) / 4.0 # Example: 32-bit DDR access (4 bytes)
    E_MEM_J_PER_BYTE_SNN = (640e-12) / 4.0 # Example: 32-bit DDR access (4 bytes)

    ann_op_energy = mac_count * E_MAC_J
    ann_mem_energy = ann_mem_bytes * E_MEM_J_PER_BYTE_ANN
    ann_total_energy = ann_op_energy + ann_mem_energy

    snn_op_energy = ac_count * E_AC_J # Or combine with spike_count if E_SPIKE_J is used
    snn_mem_energy = snn_mem_bytes * E_MEM_J_PER_BYTE_SNN
    snn_total_energy = snn_op_energy + snn_mem_energy
    
    print(f"DEBUG_CM_THEO_NRG: ANN Energy (Op:{ann_op_energy:.2e}, Mem:{ann_mem_energy:.2e}) = {ann_total_energy:.2e} J")
    print(f"DEBUG_CM_THEO_NRG: SNN Energy (Op:{snn_op_energy:.2e}, Mem:{snn_mem_energy:.2e}) = {snn_total_energy:.2e} J")
    return ann_total_energy, snn_total_energy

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

def encode_temporal(x, num_steps=4):
    """
    Temporal contrast encoding for spike generation.
    Args:
        x (torch.Tensor): Input tensor (e.g., image batch) [B, C, H, W]
        num_steps (int): Number of time steps for the SNN simulation.
    Returns:
        torch.Tensor: Spike train tensor with shape [num_steps, B, C, H, W]
    """
    # Use cumsum along time, compare with random noise for stochastic spike generation
    x_expanded = x.unsqueeze(0).repeat(num_steps, 1, 1, 1, 1)  # [T, B, C, H, W]
    x_cum = torch.cumsum(x_expanded, dim=0)
    return (x_cum > torch.rand_like(x_cum)).float()

def calculate_snn_energy_paper_method(total_spikes_per_sample, e_ac_paper_j):
    """
    Calculates SNN energy based on the DDECS paper's formula: SpikeCount * E_AC.
    Args:
        total_spikes_per_sample (float): Average total spikes generated by the network
                                         for one input sample over all timesteps.
        e_ac_paper_j (float): Energy per Accumulate Operation in Joules, from the paper.
    Returns:
        float: Calculated theoretical SNN energy in Joules per sample.
    """
    if total_spikes_per_sample < 0:
        print("Warning: total_spikes_per_sample is negative. Setting to 0 for energy calculation.")
        total_spikes_per_sample = 0
    return total_spikes_per_sample * e_ac_paper_j

def calculate_fair_theoretical_energy_from_dict(res, model_key):
    """
    Calculate fair theoretical energy based on data available in a results dictionary.

    This function mirrors the calculation logic previously used during data loading
    in visualize.py, allowing fallback calculation if the energy wasn't pre-computed.

    Args:
        res (dict): Dictionary containing results for a model (e.g., loaded from CSV).
                    Expected keys include 'ac_ops', 'snn_mem_accesses', 'macs', 
                    'ann_mem_accesses', potentially 'ac_operations', 'syops', 'operation_count'.
        model_key (str): String identifier for the model (e.g., 'snn_quantized_alexnet').

    Returns:
        tuple[float, str]: A tuple containing:
            - energy_j (float): Calculated theoretical energy in Joules (NaN if calculation fails).
            - source (str): A string describing how the energy was calculated or why it failed.
    """
    energy_j = np.nan # Default to NaN
    ops_cost = 0
    mem_cost = 0
    source = "Not Calculated"

    is_snn_type = model_key.startswith('snn_') or model_key == 'branchy_quantized_snn'
    is_quantized = 'quant' in model_key

    try:
        if is_snn_type:
            # SNN Energy: AC Ops + Memory
            # Prioritize 'ac_ops', fallback to 'ac_operations'
            ac_ops = res.get('ac_ops', res.get('ac_operations', np.nan))
            # Prioritize 'snn_mem_accesses', fallback to 'snn_memory_access' (if exists)
            mem_accesses = res.get('snn_mem_accesses', res.get('snn_memory_access', np.nan))
            # Assume 8-bit AC cost for fair comparison across SNNs (quantized or not)
            # This assumption might need refinement based on specific model/hardware
            precision_cost = E_AC_8BIT_J 
            
            if pd.notna(ac_ops) and ac_ops > 0: # Ensure ops are positive
                ops_cost = float(ac_ops) * precision_cost
                source = "AC Ops"
            else:
                # If AC ops missing/zero, try SyOps as a proxy (use with caution)
                syops = res.get('syops', np.nan)
                if pd.notna(syops) and syops > 0:
                     ops_cost = float(syops) * precision_cost # Treat SyOp cost similar to AC
                     source = "SyOps (proxy for AC)"
                else:
                    # Cannot calculate ops_cost if both AC and SyOps are missing/zero
                    # We might still proceed if memory cost is available, but flag it.
                    # Let's return NaN for energy if ops are fundamentally missing.
                    print(f"[Calc FairEnergy WARN] {model_key}: Missing or zero primary SNN Ops (AC Ops/SyOps). Cannot calculate energy.")
                    return np.nan, "Missing SNN Ops"

            if pd.notna(mem_accesses) and mem_accesses > 0:
                mem_cost = float(mem_accesses) * E_MEM_J_PER_BYTE
                source += " + SNN Mem"
            else:
                # Allow calculation even if memory is missing, just use ops cost
                print(f"[Calc FairEnergy WARN] {model_key}: Missing SNN memory accesses. Energy based only on Ops.")
                source += " (Mem Missing)"
            
            energy_j = ops_cost + mem_cost
            
        else: # ANN models
            # ANN Energy: MAC Ops + Memory
            # Prioritize 'macs', fallback to 'operation_count'
            mac_ops = res.get('macs', res.get('operation_count', np.nan))
             # Prioritize 'ann_mem_accesses', fallback to 'ann_memory_access' (if exists)
            mem_accesses = res.get('ann_mem_accesses', res.get('ann_memory_access', np.nan))
            # Determine precision cost based on model key or potentially a 'precision' field
            # Defaulting to 32-bit if not explicitly quantized
            precision_field = res.get('precision', None)
            if precision_field and 'int8' in str(precision_field).lower():
                 is_quantized = True
            elif 'quant' in model_key: # Fallback check in name
                 is_quantized = True
            
            precision_cost = E_MAC_8BIT_J if is_quantized else E_MAC_32BIT_J
            precision_label = "INT8" if is_quantized else "FP32"

            if pd.notna(mac_ops) and mac_ops > 0:
                ops_cost = float(mac_ops) * precision_cost
                source = f"MAC Ops ({precision_label})"
            else:
                print(f"[Calc FairEnergy WARN] {model_key}: Missing or zero MAC Ops. Cannot calculate energy.")
                return np.nan, "Missing ANN Ops"

            if pd.notna(mem_accesses) and mem_accesses > 0:
                mem_cost = float(mem_accesses) * E_MEM_J_PER_BYTE
                source += " + ANN Mem"
            else:
                print(f"[Calc FairEnergy WARN] {model_key}: Missing ANN memory accesses. Energy based only on Ops.")
                source += " (Mem Missing)"

            energy_j = ops_cost + mem_cost

        # Final check for validity
        if pd.notna(energy_j) and energy_j >= 0: # Allow zero energy if calculated as such
            return energy_j, source
        else:
             # This path is taken if energy_j remains NaN or becomes negative
             print(f"[Calc FairEnergy WARN] {model_key}: Final energy calculation resulted in NaN or negative value.")
             return np.nan, "Calculation Failed"
            
    except Exception as e:
        import traceback
        print(f"[Calc FairEnergy ERROR] {model_key}: Error during calculation: {e}")
        # traceback.print_exc() # Optional: print full traceback for debugging
        return np.nan, "Calculation Error"
