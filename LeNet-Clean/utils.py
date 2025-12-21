import torch
import torch.nn as nn
import numpy as np
import time
from config import config
from torch.ao.quantization import DeQuantStub, QuantStub
from torch.ao.nn.quantized.modules.conv import Conv2d as QuantizedConv2d
from torch.ao.nn.quantized.modules.linear import Linear as QuantizedLinear
import snntorch
import pandas as pd # Added for potential NaN checks


E_MAC_32BIT_J = 4.6e-12  # Energy for a 32-bit floating-point Multiply-Accumulate
E_MAC_8BIT_J = 0.2e-12   # Energy for an 8-bit integer Multiply-Accumulate
E_AC_8BIT_J = 0.03e-12  # Energy for an 8-bit integer Accumulate (Add) - typical for SNNs
E_MEM_J_PER_BYTE = 4e-12 # Energy for accessing one byte from DRAM (4 pJ/Byte - DDR3 at 45nm)

def compute_accuracy(outputs, labels):
    """Compute accuracy from model outputs and labels."""
    _, predicted = torch.max(outputs.data, 1)
    total = labels.size(0)
    correct = (predicted == labels).sum().item()
    return correct / total

def calculate_power(energy, inference_time):
    """Calculate power consumption."""
    if inference_time <= 0:
        return 0.0
    return energy / inference_time

def count_mac_operations(model, input_data):
    """
    Count MAC operations by hooking layers during actual forward pass.
    Only counts layers that are actually executed, not just defined.
    """
    macs = 0
    hooks = []
    executed_layers = set()

    def conv_hook(module, input, output):
        sz = input[0].size()
        if len(sz) == 5:
            num_steps, batch_size, in_channels, in_h, in_w = sz
        elif len(sz) == 4:
            batch_size, in_channels, in_h, in_w = sz
            num_steps = 1
        elif len(sz) == 3:
            in_channels, in_h, in_w = sz
            batch_size = 1
            num_steps = 1
        else:
            raise ValueError(f"Unexpected input shape for Conv2d: {sz}")
        
        output_sz = output.size() if hasattr(output, 'size') else output[0].size() if isinstance(output, tuple) else None
        if output_sz is None:
            raise ValueError(f"Could not get output size in conv_hook")
            
        if len(output_sz) == 5:
            _, _, out_channels, out_h, out_w = output_sz
        elif len(output_sz) == 4:
            out_channels, out_h, out_w = output_sz[1:]
        elif len(output_sz) == 3:
            out_channels, out_h, out_w = output_sz
        else:
            raise ValueError(f"Unexpected output shape in conv_hook: {output_sz}")
        
        kernel_h, kernel_w = module.kernel_size
        
        macs_per_output_element = kernel_h * kernel_w * in_channels
        macs_layer = macs_per_output_element * out_channels * out_h * out_w
        
        nonlocal macs
        macs += macs_layer
        
        layer_id = id(module)
        executed_layers.add(layer_id)

    def linear_hook(module, input, output):
        input_sz = input[0].size()
        if len(input_sz) == 3:
            num_steps, batch_size, _ = input_sz
        elif len(input_sz) == 2:
            batch_size = input_sz[0]
            num_steps = 1
        else:
            batch_size = input_sz[0]
            num_steps = 1
            
        macs_layer = batch_size * module.in_features * module.out_features
        nonlocal macs
        macs += macs_layer
        
        layer_id = id(module)
        executed_layers.add(layer_id)

    if isinstance(input_data, tuple):
        dummy_input = torch.randn(1, *input_data)
    else:
        dummy_input = input_data
        if dummy_input.dim() == 3:
            dummy_input = dummy_input.unsqueeze(0)
    
    device = next(model.parameters()).device
    dummy_input = dummy_input.to(device)

    if hasattr(model, 'time_steps') or any('snn' in str(type(m)).lower() for m in model.modules()):
        if dummy_input.dim() == 4:
            mac_steps = getattr(model, 'mac_time_steps', getattr(model, 'time_steps', 32))
            dummy_input = dummy_input.unsqueeze(0).repeat(mac_steps, 1, 1, 1, 1)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    model.eval()
    with torch.no_grad():
        _ = model(dummy_input)

    for h in hooks:
        h.remove()

    print(f"MAC counting: {len(executed_layers)} layers executed out of {len([m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))])} total conv/linear layers")
    
    return int(macs)

def calculate_energy(model, input_data, hardware_profile=None):
    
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
   
    if hardware_profile is None:
        hardware_profile = config.get("hardware_profile", "default")

    if hardware_profile in config.get("hardware_constants", {}):
        gpu_flops = config["hardware_constants"][hardware_profile]["gpu_flops"]
    else:
        gpu_flops = 10e12

    if isinstance(input_data, tuple):
        input_size = (1, *input_data)
        device = next(model.parameters()).device
        input_tensor = torch.randn(*input_size, device=device)
    else:
        input_tensor = input_data
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)

    macs = count_mac_operations(model, input_data)
    flops = macs * 2
    theoretical_time = flops / gpu_flops if gpu_flops > 0 else 0

    model.eval()

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_tensor)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = time.time()
    with torch.no_grad():
        for _ in range(repeats):
            _ = model(input_tensor)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    end_time = time.time()
    actual_time = (end_time - start_time) / repeats

    print(f"Inference time - Theoretical: {theoretical_time:.6f} s, Actual: {actual_time:.6f} s")
    
    return actual_time

def count_ac_operations(model, input_data, time_steps, debug=False):
    
    if debug:
        print("DEBUG_CM_AC_OPS: Entered count_ac_operations.")
        
    device = next(model.parameters()).device
    if debug:
        print(f"DEBUG_CM_AC_OPS: Model device: {device}")

    if isinstance(input_data, torch.Tensor):
        input_tensor = input_data
        if debug:
            print(f"DEBUG_CM_AC_OPS: Using input_data tensor, shape: {input_tensor.shape}, device: {input_tensor.device}")
    else:
        input_tensor = torch.randn(1, *input_data, device=device)
        if debug:
            print(f"DEBUG_CM_AC_OPS: Created tensor from shape, device: {device}")

    if input_tensor.dim() == 3:
        input_tensor = input_tensor.unsqueeze(0)
        
    input_tensor = input_tensor.to(device)

    total_spikes = 0
    spike_counts_per_layer = {}
    hooks = []

    if debug:
        print(f"DEBUG_CM_AC_OPS: Final base sample_input shape: {input_tensor.shape}")

    def spike_hook(module, inp, out):
        nonlocal total_spikes
        if isinstance(module, (snntorch.LIF, snntorch.Leaky)):
            if isinstance(out, tuple):
                spikes = out[0]
            else:
                spikes = out
            
            spike_count = spikes.sum().item()
            total_spikes += spike_count
            
            layer_name = str(module)[:50]
            if layer_name not in spike_counts_per_layer:
                spike_counts_per_layer[layer_name] = 0
            spike_counts_per_layer[layer_name] += spike_count
            
            if debug:
                print(f"DEBUG_CM_AC_OPS: Layer {layer_name}: {spike_count} spikes")

    if debug:
        print("DEBUG_CM_AC_OPS: Registering hooks...")

    snn_layers_found = 0
    for name, module in model.named_modules():
        if isinstance(module, (snntorch.LIF, snntorch.Leaky)):
            hooks.append(module.register_forward_hook(spike_hook))
            snn_layers_found += 1

    if debug:
        print(f"DEBUG_CM_AC_OPS: Registered {len(hooks)} hooks on {snn_layers_found} SNN layers.")

    if len(hooks) == 0:
        if debug:
            print("DEBUG_CM_AC_OPS: No SNN layers found!")
        return 0, 0

    if input_tensor.dim() == 4:
        snn_input = input_tensor.unsqueeze(0).repeat(time_steps, 1, 1, 1, 1)
        if debug:
            print(f"DEBUG_CM_AC_OPS: Created 5D SNN input: {snn_input.shape}")
    else:
        snn_input = input_tensor
        if debug:
            print(f"DEBUG_CM_AC_OPS: Using existing input: {snn_input.shape}")

    model.eval()
    total_spikes = 0
    
    with torch.no_grad():
        try:
            _ = model(snn_input)
            if debug:
                print(f"DEBUG_CM_AC_OPS: Model executed successfully")
        except Exception as e:
            if debug:
                print(f"DEBUG_CM_AC_OPS: Model execution failed: {e}")
            for hook in hooks:
                hook.remove()
            return 0, 0

    if debug:
        print(f"DEBUG_CM_AC_OPS: Total spikes collected: {total_spikes}")
        print(f"DEBUG_CM_AC_OPS: Spikes per layer: {spike_counts_per_layer}")

    for hook in hooks:
        hook.remove()

    if debug:
        print("DEBUG_CM_AC_OPS: Hooks removed.")

    ac_ops = total_spikes
    spike_count = total_spikes

    if debug:
        print(f"DEBUG_CM_AC_OPS: Returning ac_ops={ac_ops}, spike_count={spike_count}")

    return ac_ops, spike_count

def count_syops(model, input_data, time_steps):
    
    ac_ops, spike_count = count_ac_operations(model, input_data, time_steps)
    
    avg_synaptic_density = 1.0
    syops = spike_count * avg_synaptic_density
    
    return int(syops)

def count_memory_access(model, sample, is_snn=False):
    
    print("DEBUG_CM_MEM: Entered count_memory_access. is_snn={}, batch_size_param={}".format(is_snn, 1))
    
    total_memory_bytes = 0
    hooks = []
    activation_sizes = []

    if isinstance(sample, torch.Tensor):
        if sample.dim() == 3:
            sample = sample.unsqueeze(0)
        batch_size_for_calc = sample.size(0)
        device = sample.device
    else:
        raise ValueError("sample must be a torch.Tensor")

    print(f"DEBUG_CM_MEM: Model device successfully determined: {next(model.parameters()).device}")
    
    model.eval()
    print("DEBUG_CM_MEM: model.eval() called.")
    
    print(f"DEBUG_CM_MEM: sample_input_or_shape type: {type(sample)}")
    print(f"DEBUG_CM_MEM: sample_input_or_shape is tensor with shape: {sample.shape}")
    
    if len(sample.shape) >= 3:
        C, H, W = sample.shape[-3], sample.shape[-2], sample.shape[-1]
        print(f"DEBUG_CM_MEM: Determined C={C}, H={H}, W={W}")
    else:
        raise ValueError("Sample tensor must have at least 3 dimensions (C, H, W)")
    
    print(f"DEBUG_CM_MEM: batch_size_for_calc set to {batch_size_for_calc}")

    def memory_hook(module, input, output):
        nonlocal total_memory_bytes
        
        if isinstance(output, (tuple, list)):
            output_tensor = output[0] if isinstance(output[0], torch.Tensor) else output
        else:
            output_tensor = output

        if isinstance(output_tensor, torch.Tensor):
            if is_snn:
                bits_per_activation = 1
                total_elements = output_tensor.numel()
                activation_bytes = (total_elements + 7) // 8
            else:
                activation_bytes = output_tensor.numel() * 4
            
            total_memory_bytes += activation_bytes
            activation_sizes.append(activation_bytes)

    print("DEBUG_CM_MEM: Starting parameter counting and hook registration loop.")
    
    total_param_bytes = 0
    modules_processed = 0
    hooks_registered = 0
    
    for name, module in model.named_modules():
        modules_processed += 1
        
        for param in module.parameters(recurse=False):
            if is_snn:
                param_bytes = param.numel() * 2
            else:
                param_bytes = param.numel() * 4
            total_param_bytes += param_bytes

        if isinstance(module, (nn.Conv2d, nn.Linear, nn.ReLU, nn.MaxPool2d, nn.AvgPool2d)):
            hooks.append(module.register_forward_hook(memory_hook))
            hooks_registered += 1
        elif is_snn and hasattr(module, '__class__') and 'snn' in module.__class__.__module__:
            hooks.append(module.register_forward_hook(memory_hook))
            hooks_registered += 1

    print(f"DEBUG_CM_MEM: Finished parameter counting and hook registration. Total modules processed: {modules_processed}, Hooks registered: {hooks_registered}")
    
    total_memory_bytes += total_param_bytes

    is_snn_model_with_internal_time_loop = any(hasattr(module, '__class__') and 'SNN' in module.__class__.__name__ 
                                              for module in model.modules())

    print(f"DEBUG_CM_MEM: is_snn_model_with_internal_time_loop: {is_snn_model_with_internal_time_loop}")

    model_device = next(model.parameters()).device
    sample = sample.to(model_device)
    
    with torch.no_grad():
        if is_snn and is_snn_model_with_internal_time_loop:
            num_steps = 32
            snn_sample = sample.unsqueeze(0).repeat(num_steps, 1, 1, 1, 1)
            print("DEBUG_CM_MEM: Path B1: Successfully created input_sequence_5d of shape {} for external SNN loop.".format(snn_sample.shape))
            
            print(f"DEBUG_CM_MEM: SNN Loop t=0, calling model with slice shape {snn_sample.shape}")
            try:
                _ = model(snn_sample)
                print(f"DEBUG_CM_MEM: SNN Loop t=0, model call done. Activation list length: {len(activation_sizes)}")
            except Exception as e:
                print(f"DEBUG_CM_MEM: Error in SNN forward pass: {e}")
        else:
            _ = model(sample)

    print("DEBUG_CM_MEM: Starting cleanup. Hooks to remove: {}".format(len(hooks)))
    
    for hook in hooks:
        hook.remove()
    hooks.clear()
    
    print("DEBUG_CM_MEM: Hooks removed and cleared.")

    total_activation_bytes_summed = sum(activation_sizes)
    print(f"DEBUG_CM_MEM: total_activation_bytes_summed = {total_activation_bytes_summed}")
    
    avg_activation_bytes = total_activation_bytes_summed / len(activation_sizes) if activation_sizes else 0
    print(f"DEBUG_CM_MEM: avg_activation_bytes = {avg_activation_bytes}")
    
    total_memory_bytes_final = total_param_bytes + total_activation_bytes_summed
    print(f"DEBUG_CM_MEM: total_memory_bytes_final = {total_memory_bytes_final} (params: {total_param_bytes}, activations: {total_activation_bytes_summed})")
    
    return int(total_memory_bytes_final)

def calculate_theoretical_energy(mac_count, ac_count, spike_count, ann_mem_bytes, snn_mem_bytes):
    print(f"DEBUG_CM_THEO_NRG: Calculating theoretical energy.")
    E_MAC_J = 4.6e-12
    E_AC_J = 0.9e-12
    E_MEM_J_PER_BYTE_ANN = (640e-12) / 4.0
    E_MEM_J_PER_BYTE_SNN = (640e-12) / 4.0

    ann_op_energy = mac_count * E_MAC_J
    ann_mem_energy = ann_mem_bytes * E_MEM_J_PER_BYTE_ANN
    ann_total_energy = ann_op_energy + ann_mem_energy

    snn_op_energy = ac_count * E_AC_J
    snn_mem_energy = snn_mem_bytes * E_MEM_J_PER_BYTE_SNN
    snn_total_energy = snn_op_energy + snn_mem_energy
    
    print(f"DEBUG_CM_THEO_NRG: ANN Energy (Op:{ann_op_energy:.2e}, Mem:{ann_mem_energy:.2e}) = {ann_total_energy:.2e} J")
    print(f"DEBUG_CM_THEO_NRG: SNN Energy (Op:{snn_op_energy:.2e}, Mem:{snn_mem_energy:.2e}) = {snn_total_energy:.2e} J")
    return ann_total_energy, snn_total_energy

def calculate_fair_theoretical_energy_from_dict(metrics_dict, model_key):
        
    try:
        is_snn_type = model_key.startswith('snn_') or 'snn' in model_key.lower()
        
        if is_snn_type:
            ac_ops = metrics_dict.get('ac_ops', metrics_dict.get('ac_operations', 0)) or 0
            snn_mem_bytes = metrics_dict.get('snn_mem_accesses', 0) or 0
            
            ac_energy = ac_ops * E_AC_8BIT_J
            mem_energy = snn_mem_bytes * E_MEM_J_PER_BYTE
            total_energy = ac_energy + mem_energy
            
            source_info = "AC Ops + SNN Mem"
        else:
            mac_count = metrics_dict.get('macs', 0) or 0
            ann_mem_bytes = metrics_dict.get('ann_mem_accesses', 0) or 0
            
            mac_energy = mac_count * E_MAC_32BIT_J
            mem_energy = ann_mem_bytes * E_MEM_J_PER_BYTE
            total_energy = mac_energy + mem_energy
            
            source_info = "MAC Ops (FP32) + ANN Mem"
        
        return total_energy, source_info
    except Exception as e:
        print(f"Error calculating fair theoretical energy: {e}")
        return 0.0, "Error in calculation"

def normalize_weights(model, calib_loader, time_steps=20):
    print("Starting weight normalization and threshold calibration...")
    
    activation_stats = {}
    hooks = []
    
    def make_hook(name):
        def hook(module, input, output):
            if isinstance(output, tuple):
                activation = output[1]
            else:
                activation = output
                
            if isinstance(activation, torch.Tensor):
                if name not in activation_stats:
                    activation_stats[name] = []
                activation_stats[name].append({
                    'max': activation.max().item(),
                    'mean': activation.mean().item(),
                    'std': activation.std().item()
                })
        return hook
    
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)) or 'snn' in str(type(module)).lower():
            hooks.append(module.register_forward_hook(make_hook(name)))
    
    model.eval()
    print(f"Collecting activation statistics over {time_steps} time steps...")
    
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(calib_loader):
            if batch_idx >= 5:
                break
                
            device = next(model.parameters()).device
            data = data.to(device)
            
            input_sequence = data.unsqueeze(0).repeat(time_steps, 1, 1, 1, 1)
            
            try:
                _ = model(input_sequence)
            except:
                for t in range(time_steps):
                    _ = model(data)
    
    for hook in hooks:
        hook.remove()
    
    print("Calculating normalization factors...")
    
    for name, module in model.named_modules():
        if hasattr(module, 'weight') and name in activation_stats:
            stats = activation_stats[name]
            if stats:
                avg_max = np.mean([s['max'] for s in stats])
                
                if avg_max > 0:
                    normalization_factor = 1.0 / (avg_max + 1e-8)
                    module.weight.data *= normalization_factor
                    print(f"Layer {name}: normalized by factor {normalization_factor:.4f}")
        
        if hasattr(module, 'threshold') and name in activation_stats:
            stats = activation_stats[name]
            if stats:
                avg_mean = np.mean([s['mean'] for s in stats])
                avg_std = np.mean([s['std'] for s in stats])
                
                new_threshold = max(0.1, avg_mean + 0.5 * avg_std)
                
                if hasattr(module.threshold, 'data'):
                    module.threshold.data.fill_(new_threshold)
                else:
                    module.threshold = new_threshold
                    
                print(f"SNN layer {name}: set threshold to {new_threshold:.4f}")
    
    print("Weight normalization and threshold calibration completed.")
    return model

def encode_direct(x, num_steps):

    return x.unsqueeze(0).repeat(num_steps, 1, 1, 1, 1)