import torch
import torch.nn as nn
from torch.ao.quantization import QuantStub, DeQuantStub, QConfig, MinMaxObserver, PerChannelMinMaxObserver, get_default_qat_qconfig, prepare_qat, convert, fuse_modules
import snntorch as snn
from snntorch import surrogate
import copy

# Define the surrogate gradient function (arctan as specified)
spike_grad = surrogate.atan()

class QuantizedSNNMLP(nn.Module):
    """
    Hybrid Quantized SNN MLP: Linear layers quantized to INT8, LIF spiking layers in FP32.
    Uses ONLY main model QuantStub/DeQuantStub. Type transitions handled in forward.
    Uses standard nn.BatchNorm layers, relying on prepare_qat to make them QAT-compatible.
    Supports QAT and threshold recalibration.
    Uses explicit state management for all LIF layers (init_hidden=False).
    """
    def __init__(self, num_classes=10, beta=0.95, thresholds=None, time_steps=4, input_size=1*28*28):
        super().__init__()
        self.beta = beta
        self.time_steps = time_steps
        self.input_size = input_size
        
        self.quant = QuantStub() # Overall model entry
        self.dequant = DeQuantStub() # Overall model exit

        # --- Features - WITH intermediate QuantStubs --- 
        self.features_seq = nn.ModuleList([
            # Layer 1
            nn.Linear(input_size, 4096),
            nn.BatchNorm1d(4096),
            snn.Leaky(beta=beta, threshold=(thresholds.get('snn1', 1.0) if thresholds else 1.0), spike_grad=spike_grad, init_hidden=False, reset_mechanism='subtract'),
            nn.Dropout(0.25),
            QuantStub(), # Quantize before next Linear
            
            # Layer 2
            nn.Linear(4096, 2048),
            nn.BatchNorm1d(2048),
            snn.Leaky(beta=beta, threshold=(thresholds.get('snn2', 1.0) if thresholds else 1.0), spike_grad=spike_grad, init_hidden=False, reset_mechanism='subtract'),
            nn.Dropout(0.25),
            QuantStub(), # Quantize before next Linear

            # Layer 3
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            snn.Leaky(beta=beta, threshold=(thresholds.get('snn3', 1.0) if thresholds else 1.0), spike_grad=spike_grad, init_hidden=False, reset_mechanism='subtract'),
            QuantStub(), # Quantize before next Linear
            
            # Layer 4
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            snn.Leaky(beta=beta, threshold=(thresholds.get('snn4', 1.0) if thresholds else 1.0), spike_grad=spike_grad, init_hidden=False, reset_mechanism='subtract'),
            QuantStub(), # Quantize before next Linear

            # Layer 5
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            snn.Leaky(beta=beta, threshold=(thresholds.get('snn5', 1.0) if thresholds else 1.0), spike_grad=spike_grad, init_hidden=False, reset_mechanism='subtract'),
            nn.Dropout(0.25),
            QuantStub(), # Quantize before Classifier
        ])
        
        self.classifier_seq = nn.ModuleList([
            # Layer 6
            nn.Linear(256, 4096),
            nn.BatchNorm1d(4096),
            snn.Leaky(beta=beta, threshold=(thresholds.get('snn6', 1.0) if thresholds else 1.0), spike_grad=spike_grad, init_hidden=False, reset_mechanism='subtract'),
            QuantStub(), # Quantize before next Linear

            # Layer 7
            nn.Linear(4096, 4096),
            nn.BatchNorm1d(4096),
            snn.Leaky(beta=beta, threshold=(thresholds.get('snn7', 1.0) if thresholds else 1.0), spike_grad=spike_grad, init_hidden=False, reset_mechanism='subtract'),
            QuantStub(), # Quantize before final Linear

            # Output Layer
            nn.Linear(4096, num_classes),
        ])

    def forward(self, x):
        """
        Forward pass that handles different input formats and uses proper spike encoding.
        
        Args:
            x: Either regular input [batch_size, features] or spike train [time_steps, batch_size, features]
        
        Returns:
            Membrane potentials over time [time_steps, batch_size, num_classes]
        """
        # Handle input format
        if x.dim() == 2:  # Regular input [batch_size, features]
            batch_size = x.size(0)
            x = x.view(batch_size, -1)  # Flatten if needed
            # Convert to proper spike train using Poisson encoding
            spike_train_batched = self._encode_poisson(x, self.time_steps)
        elif x.dim() == 3:  # Already spike train format [time_steps, batch_size, features]
            spike_train_batched = x
        else:
            raise ValueError(f"Invalid input dimension: {x.dim()}. Expected 2D or 3D tensor.")
        
        return self._forward_spike_train(spike_train_batched)

    def _encode_poisson(self, x, num_steps, gain=2.0):
        """Proper Poisson encoding matching AlexNet pattern."""
        # Normalize to [0, 1]
        x_norm = torch.clamp(x, 0, 1)
        x_scaled = x_norm * gain
        
        # Generate Poisson spike trains
        spike_trains = []
        for step in range(num_steps):
            # Poisson process: P(spike) = rate * dt (where dt = 1/num_steps)
            spike_prob = x_scaled / num_steps
            spikes = torch.rand_like(x_scaled) < spike_prob
            spike_trains.append(spikes.float())
        
        return torch.stack(spike_trains, dim=0)  # [time_steps, batch_size, features]

    def _forward_spike_train(self, spike_train_batched):
        current_batch_size = spike_train_batched.size(1)
        current_device = spike_train_batched.device

        # Initialize membrane potentials for SNN layers dynamically within forward
        feature_snn_layers_count = sum(1 for _layer in self.features_seq if isinstance(_layer, snn.Leaky))
        feature_mems = [None] * feature_snn_layers_count

        classifier_snn_layers_count = sum(1 for _layer in self.classifier_seq if isinstance(_layer, snn.Leaky))
        classifier_mems = [None] * classifier_snn_layers_count
        
        mem_out_rec = []
        for t in range(self.time_steps):
            x_current_timestep = spike_train_batched[t]
            if x_current_timestep.device != current_device:
                x_current_timestep = x_current_timestep.to(device=current_device)
            
            # Flatten the input for MLP (ensure correct batch dimension)
            if len(x_current_timestep.shape) > 2:
                # If input is [batch, C, H, W], flatten to [batch, C*H*W]
                x_current_timestep = x_current_timestep.view(x_current_timestep.size(0), -1)
            elif len(x_current_timestep.shape) == 1:
                # If input is [features], add batch dimension
                x_current_timestep = x_current_timestep.unsqueeze(0)
            # If already [batch, features], use as is
            
            x = self.quant(x_current_timestep) 

            if t == 0: 
                quant_stub_name = "self.quant (model entry QuantStub)"
                is_inference = not self.training
                prefix = "CONVERTED MODE" if is_inference else "QAT MODE"
                print(f"{prefix} - After {quant_stub_name}: Input Shape={x_current_timestep.shape}, Output Shape={x.shape}, Output Dtype={x.dtype}")
                if is_inference and hasattr(x, 'is_quantized') and x.is_quantized:
                    print(f"  {quant_stub_name} output is quantized: scale={x.q_scale()}, zero_point={x.q_zero_point()}, qscheme={x.qscheme()}")
                elif not is_inference and hasattr(self.quant, 'activation_post_process') and self.quant.activation_post_process is not None:
                    print(f"  {quant_stub_name} has observer: {type(self.quant.activation_post_process)}")
                else:
                    if is_inference: print(f"  CRITICAL WARNING: {quant_stub_name} output is NOT quantized (dtype: {x.dtype}) in converted mode.")
                    else: print(f"  WARNING: {quant_stub_name} does not have an observer during QAT mode.")

            snn_feature_counter = 0
            for i, layer in enumerate(self.features_seq):
                layer_input_for_error_reporting = x 
                layer_name_for_debug = f"features_seq[{i}]"
                is_inference = not self.training
                
                if isinstance(layer, snn.Leaky):
                    current_mem = feature_mems[snn_feature_counter]
                    
                    # --- Explicit Dequantization for Inference --- 
                    if is_inference and hasattr(x, 'is_quantized') and x.is_quantized: 
                        if t == 0: # Print only for the first time step for brevity
                            print(f"  CONVERTED MODE - Manually dequantizing input to SNN {layer_name_for_debug} from {x.dtype}")
                        x = x.dequantize() # Convert quint8 (or qint8) to float32
                    elif x.dtype != torch.float32: # Fallback for other non-FP32 types (e.g., during QAT if something odd happens)
                        if t == 0:
                             print(f"  WARNING - Input to SNN {layer_name_for_debug} is {x.dtype}, converting to FP32.")
                        x = x.float()
                    # --- End Dequantization --- 

                    # Debug print AFTER potential dequantization
                    if is_inference and t == 0: # Only print once per layer instance per inference run
                        print(f"  CONVERTED MODE - Input check for SNN {layer_name_for_debug} ({type(layer).__name__}):")
                        print(f"    x.dtype (Actual Input to SNN): {x.dtype}") # Should now be float32
                        mem_dtype_str = str(current_mem.dtype) if current_mem is not None else "None (Pre-Init)"
                        mem_shape_str = str(current_mem.shape) if current_mem is not None else "N/A"
                        print(f"    mem.dtype (Actual Input to SNN): {mem_dtype_str}, mem.shape: {mem_shape_str}") # Should be float32

                    # Condition for re-initializing membrane potential (ensure it uses FP32)
                    needs_mem_init = (
                        current_mem is None or \
                        current_mem.size(0) != x.size(0) or \
                        current_mem.device != x.device or \
                        current_mem.shape[1:] != x.shape[1:] # Check spatial/feature dims match
                    )
                    if needs_mem_init:
                        mem_input_shape_for_zeros = x.shape # Use the shape of the input tensor 'x' (now should be FP32)
                        if t == 0: print(f"  Initializing/Reshaping mem for {layer_name_for_debug} ({type(layer).__name__}). Prev shape: {current_mem.shape if current_mem is not None else 'None'}. New X shape: {mem_input_shape_for_zeros}")
                        # Always initialize mem as FP32
                        current_mem = torch.zeros(mem_input_shape_for_zeros, dtype=torch.float32, device=x.device)
                        feature_mems[snn_feature_counter] = current_mem # Store initialized mem

                    # Call the SNN layer (Inputs x and current_mem should both be FP32)
                    x, new_mem = layer(x, current_mem) 
                    feature_mems[snn_feature_counter] = new_mem # Store output mem
                    snn_feature_counter += 1
                else:
                    # Regular layer execution (Linear, Identity)
                    x = layer(x)
                
                # --- Logging for Layer Output --- 
                if t == 0 and isinstance(layer, (nn.Linear, torch.ao.nn.qat.Linear, torch.ao.nn.quantized.Linear,
                                                 nn.BatchNorm1d, snn.Leaky, QuantStub)):
                    current_layer_type_str = str(type(layer))
                    is_quantized_output = hasattr(x, 'is_quantized') and x.is_quantized
                    tensor_type_desc = "quantized" if is_quantized_output else f"regular (FP32 or {x.dtype})"
                    print(f"After {layer_name_for_debug} ({type(layer).__name__} - actual type: {current_layer_type_str}): {tensor_type_desc} tensor, shape={x.shape}, dtype={x.dtype}")
                    print(f"After {layer_name_for_debug} ...") # Simplified for brevity

            snn_classifier_counter = 0 
            for i, layer in enumerate(self.classifier_seq):
                layer_input_for_error_reporting = x
                layer_name_for_debug = f"classifier_seq[{i}]"
                is_inference = not self.training

                if isinstance(layer, snn.Leaky):
                    current_mem = classifier_mems[snn_classifier_counter]

                    # --- Explicit Dequantization for Inference --- 
                    if is_inference and hasattr(x, 'is_quantized') and x.is_quantized: 
                        if t == 0: 
                            print(f"  CONVERTED MODE - Manually dequantizing input to SNN {layer_name_for_debug} from {x.dtype}")
                        x = x.dequantize()
                    elif x.dtype != torch.float32:
                        if t == 0:
                             print(f"  WARNING - Input to SNN {layer_name_for_debug} is {x.dtype}, converting to FP32.")
                        x = x.float()
                    # --- End Dequantization --- 

                    # Debug print AFTER potential dequantization
                    if is_inference and t == 0: 
                        print(f"  CONVERTED MODE - Input check for SNN {layer_name_for_debug} ({type(layer).__name__}):")
                        print(f"    x.dtype (Actual Input to SNN): {x.dtype}")
                        mem_dtype_str = str(current_mem.dtype) if current_mem is not None else "None (Pre-Init)"
                        mem_shape_str = str(current_mem.shape) if current_mem is not None else "N/A"
                        print(f"    mem.dtype (Actual Input to SNN): {mem_dtype_str}, mem.shape: {mem_shape_str}")

                    # Condition for re-initializing membrane potential
                    needs_mem_init_cls = (
                        current_mem is None or \
                        current_mem.size(0) != x.size(0) or \
                        current_mem.device != x.device or \
                        current_mem.shape[1:] != x.shape[1:] 
                    )
                    if needs_mem_init_cls:
                        mem_input_shape_for_zeros = x.shape 
                        if t == 0: print(f"  Initializing/Reshaping mem for {layer_name_for_debug} ({type(layer).__name__}). Prev shape: {current_mem.shape if current_mem is not None else 'None'}. New X shape: {mem_input_shape_for_zeros}")
                        current_mem = torch.zeros(mem_input_shape_for_zeros, dtype=torch.float32, device=x.device)
                        classifier_mems[snn_classifier_counter] = current_mem # Store initialized mem

                    # Call the SNN layer (Inputs x and current_mem should both be FP32)
                    x, new_mem = layer(x, current_mem)
                    classifier_mems[snn_classifier_counter] = new_mem # Store output mem
                    snn_classifier_counter += 1
                else:
                    # Regular layer execution (Linear, Identity)
                    x = layer(x)

                # --- Logging for Layer Output --- 
                if t == 0 and isinstance(layer, (nn.Linear, torch.ao.nn.qat.Linear, torch.ao.nn.quantized.Linear,
                                                 nn.BatchNorm1d, snn.Leaky, QuantStub)):
                    current_layer_type_str = str(type(layer))
                    is_quantized_output = hasattr(x, 'is_quantized') and x.is_quantized
                    tensor_type_desc = "quantized" if is_quantized_output else f"regular (FP32 or {x.dtype})"
                    print(f"After {layer_name_for_debug} ({type(layer).__name__} - actual type: {current_layer_type_str}): {tensor_type_desc} tensor, shape={x.shape}, dtype={x.dtype}")
                    print(f"After {layer_name_for_debug} ...") # Simplified for brevity
            
            mem_out_rec.append(x)
        
        mem_out = torch.stack(mem_out_rec, dim=0)
        final_output = self.dequant(mem_out)
        
        return final_output

def prepare_quantized_snn_mlp_for_qat(model):
    """
    Prepare the QuantizedSNNMLP model for Quantization-Aware Training (QAT).
    This function:
    1. Sets the model to train mode
    2. Fuses BatchNorm layers with preceding Linear layers
    3. Prepares the model for QAT using PyTorch's prepare_qat
    4. Returns the prepared model
    """
    print("--- Preparing QuantizedSNNMLP for QAT ---")
    model.train()
    
    # Define fusion patterns
    fusion_patterns = [
        ['Linear', 'BatchNorm1d']
    ]
    
    # Fuse modules
    print("--- Fusing modules ---")
    model = fuse_modules(model, fusion_patterns)
    
    # Set default QAT qconfig
    print("--- Setting QAT qconfig ---")
    model.qconfig = get_default_qat_qconfig('fbgemm')
    
    # Prepare model for QAT
    print("--- Preparing model for QAT ---")
    model = prepare_qat(model)
    
    print("--- Model prepared for QAT ---")
    return model

def convert_quantized_snn_mlp(model_qat_trained):
    """
    Convert a QAT-trained QuantizedSNNMLP model to a quantized model for inference.
    This function:
    1. Creates a QAT shell model with the same structure
    2. Loads the trained weights into the shell
    3. Converts the shell to a quantized model
    4. Returns the converted model
    """
    print("--- Converting QuantizedSNNMLP to quantized model ---")
    
    # Set model to eval mode and move to CPU
    model_qat_trained.eval()
    model_qat_trained.cpu()
    
    # Create a QAT shell model
    print("--- Creating QAT shell model ---")
    model_qat_shell = copy.deepcopy(model_qat_trained)
    
    # Load trained weights into shell
    print("--- Loading trained weights into shell ---")
    try:
        model_qat_shell.load_state_dict(model_qat_trained.state_dict())
    except RuntimeError as e_sd:
        print(f"ERROR loading state_dict into QAT shell: {e_sd}")
        print("This might indicate a mismatch in module names or structure.")
        print("Keys in trained QAT model (source):", list(model_qat_trained.state_dict().keys()))
        print("Keys in QAT shell (destination):", list(model_qat_shell.state_dict().keys()))
        raise
    except Exception as e_other_sd:
        print(f"UNEXPECTED error loading state_dict: {e_other_sd}")
        raise

    # Prepare shell for conversion
    print("--- Preparing QAT shell for conversion ---")
    model_qat_shell.eval()
    model_qat_shell.cpu()
    torch.backends.quantized.engine = 'fbgemm'
    
    # Convert model
    print("--- Converting model ---")
    try:
        model_quantized = torch.ao.quantization.convert(model_qat_shell, inplace=False)
        print("--- Conversion successful ---")
    except RuntimeError as e_convert_runtime:
        print(f"--- Conversion failed (RuntimeError): {e_convert_runtime} ---")
        raise
    except Exception as e_convert_other:
        print(f"--- Conversion failed (Other Exception): {e_convert_other} ---")
        raise
    
    # Print model structure after conversion
    print("--- Model structure after conversion ---")
    for name, module in model_quantized.named_modules():
        if isinstance(module, (torch.ao.nn.quantized.Linear,
                              torch.ao.nn.quantized.Quantize, torch.ao.nn.quantized.DeQuantize,
                              nn.Identity, snn.Leaky)) or not list(module.children()):
            print(f"  Post-Convert: {name} - {type(module)}")
            if hasattr(module, 'scale') and hasattr(module, 'zero_point'):
                print(f"    Quant Params: scale={module.scale}, zero_point={module.zero_point}")
    
    print("--- Conversion complete ---")
    return model_quantized
