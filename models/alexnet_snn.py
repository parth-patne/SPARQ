import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

# Define the surrogate gradient function (arctan as specified)
spike_grad = surrogate.atan()

class AlexNetSNN(nn.Module):
    # Add thresholds parameter with defaults calculated previously
    def __init__(self, num_classes=10, beta=0.95, thresholds=None): # Default beta increased as suggested
        super(AlexNetSNN, self).__init__()
        self.num_classes = num_classes
        self.beta = beta # Use provided beta

        # Define default thresholds based on previous calibration run
        default_thresholds = {
            'features.2': 1.0 / 26.451233 if 26.451233 > 1e-6 else 1.0,
            'features.6': 1.0 / 32.194092 if 32.194092 > 1e-6 else 1.0,
            'features.10': 1.0 / 21.991165 if 21.991165 > 1e-6 else 1.0,
            'features.13': 1.0 / 27.098610 if 27.098610 > 1e-6 else 1.0,
            'features.16': 1.0 / 13.538292 if 13.538292 > 1e-6 else 1.0,
            'classifier.4': 1.0 / 7.520811 if 7.520811 > 1e-6 else 1.0, # Mapped from QCFS classifier.3
            'classifier.8': 1.0 / 15.907306 if 15.907306 > 1e-6 else 1.0, # Mapped from QCFS classifier.7
            'classifier.10': 1.0 # Default for final layer
        }
        # Use provided thresholds if available, otherwise use defaults
        if thresholds is None:
            thresholds = default_thresholds
        print(f"Using SNN thresholds: {thresholds}")
        print(f"Using SNN beta: {self.beta}")


        # Feature extractor using Conv -> BatchNorm -> LIF -> AvgPool
        self.features = nn.Sequential(
            # Layer 1
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            snn.Leaky(beta=self.beta, threshold=thresholds.get('features.2', 1.0), spike_grad=spike_grad, init_hidden=True, reset_mechanism='subtract'), # Ensure reset-by-subtraction
            nn.AvgPool2d(kernel_size=2, stride=2), # Replaced MaxPool with AvgPool

            # Layer 2
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            snn.Leaky(beta=self.beta, threshold=thresholds.get('features.6', 1.0), spike_grad=spike_grad, init_hidden=True, reset_mechanism='subtract'), # Ensure reset-by-subtraction
            nn.AvgPool2d(kernel_size=2, stride=2), # Replaced MaxPool with AvgPool

            # Layer 3
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.BatchNorm2d(384),
            snn.Leaky(beta=self.beta, threshold=thresholds.get('features.10', 1.0), spike_grad=spike_grad, init_hidden=True, reset_mechanism='subtract'), # Ensure reset-by-subtraction

            # Layer 4
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            snn.Leaky(beta=self.beta, threshold=thresholds.get('features.13', 1.0), spike_grad=spike_grad, init_hidden=True, reset_mechanism='subtract'), # Ensure reset-by-subtraction

            # Layer 5
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            snn.Leaky(beta=self.beta, threshold=thresholds.get('features.16', 1.0), spike_grad=spike_grad, init_hidden=True, reset_mechanism='subtract'), # Ensure reset-by-subtraction
            nn.AvgPool2d(kernel_size=2, stride=2) # Replaced MaxPool with AvgPool
        )

        # Classifier using Linear -> BatchNorm -> LIF (and Dropout)
        # Note: Input size calculation depends on AvgPool output (4x4 for CIFAR-10 32x32 input)
        self.classifier = nn.Sequential(
            nn.Flatten(), # Flatten features before classifier
            nn.Dropout(p=0.5), # Keep dropout as in original AlexNet
            nn.Linear(256 * 4 * 4, 4096),
            nn.BatchNorm1d(4096),
            snn.Leaky(beta=self.beta, threshold=thresholds.get('classifier.4', 1.0), spike_grad=spike_grad, init_hidden=True, reset_mechanism='subtract'), # Ensure reset-by-subtraction

            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.BatchNorm1d(4096),
            snn.Leaky(beta=self.beta, threshold=thresholds.get('classifier.8', 1.0), spike_grad=spike_grad, init_hidden=True, reset_mechanism='subtract'), # Ensure reset-by-subtraction

            nn.Linear(4096, num_classes),
            # The final layer typically doesn't have a spiking neuron in conversion,
            # its output is integrated over time. We add one here for consistency,
            # but the output interpretation needs care.
            # Using default threshold 1.0 for the final layer for now.
            snn.Leaky(beta=self.beta, threshold=thresholds.get('classifier.10', 1.0), spike_grad=spike_grad, init_hidden=True, output=True, reset_mechanism='subtract') # Ensure reset-by-subtraction
        )

    # Modified forward to accept spike_train [num_steps, batch, C, H, W]
    def forward(self, spike_train):
        # Get num_steps from the input spike train
        num_steps = spike_train.size(0)

        # Initialize/Reset hidden states (membrane potentials) for all LIF neurons
        # We need to manually set the initial membrane potential v(0) = threshold / 2
        # snnTorch's reset_hidden() resets mem to zero. We override this.
        # This needs to be done *before* the first time step.
        # We also need the batch size to correctly initialize the membrane potential shape.
        batch_size = spike_train.size(1)
        device = spike_train.device

        # Reset hidden states and set initial membrane potential v(0) = threshold / 2
        # This is done once before the time loop.
        for layer in self.modules():
            if isinstance(layer, snn.Leaky):
                # Reset internal state (sets mem to zero, which we override)
                layer.reset_hidden()
                # Determine the expected shape of the membrane potential
                # This requires knowing the output shape of the preceding layer.
                # A robust way is to do a dummy forward pass or pre-calculate shapes,
                # but a common approach is to initialize based on the layer's known config.
                # For now, we assume reset_hidden() initializes `mem` correctly to zero
                # with the right shape, and we just overwrite its value.
                # If layer.mem is None after reset_hidden, it means the layer hasn't
                # been 'built' yet (common in dynamic graph frameworks). This indicates
                # an issue with how state is managed or when this init is called.
                # Let's try setting it directly, assuming reset_hidden prepares the attribute.
                try:
                    # Get the threshold (it might be a tensor or float)
                    threshold_val = layer.threshold
                    if isinstance(threshold_val, torch.Tensor):
                        threshold_val = threshold_val.to(device)

                    # Calculate initial potential
                    initial_potential = threshold_val / 2.0

                    # Check if mem exists and has a shape (it should after reset_hidden)
                    if hasattr(layer, 'mem') and layer.mem is not None:
                        # Create tensor with the same shape and device
                        layer.mem = torch.ones_like(layer.mem) * initial_potential
                    else:
                        # This case is problematic. If mem is None, the layer might not
                        # function correctly. We might need to infer the shape.
                        # This part is tricky without knowing the exact output shape.
                        # Let's log a warning and proceed; snnTorch might handle it internally
                        # on the first call if init_hidden=True, but our override might be lost.
                        print(f"Warning: layer.mem is None after reset_hidden() for {layer}. Cannot explicitly set v(0)=theta/2. Relying on internal init.")
                        # As a fallback, try initializing based on threshold shape if it's a tensor
                        # This is speculative and might be incorrect for complex layers.
                        # if isinstance(threshold_val, torch.Tensor):
                        #     # This assumes mem shape matches threshold shape, which isn't always true
                        #     layer.mem = torch.ones(batch_size, *threshold_val.shape, device=device) * initial_potential

                except Exception as e:
                    print(f"Error setting initial membrane potential for {layer}: {e}")

        # Record spike outputs from the final layer
        mem_out_rec = []

        # Time-step simulation loop
        for step in range(num_steps):
            # Get input spikes for the current time step
            spk_input = spike_train[step]

            # Process features using spikes from the current step
            # Manually iterate through feature layers to pass state
            mem_states_feat = {} # Store states if needed manually, but init_hidden should handle it

            current_input = spk_input # Start with spikes for this step

            # --- Feature Extraction ---
            # Layer 1
            cur1 = self.features[0](current_input) # Conv2d
            bn1 = self.features[1](cur1)           # BatchNorm2d
            # snn.Leaky with init_hidden=True returns only spikes
            spk1 = self.features[2](bn1)
            pool1 = self.features[3](spk1)         # AvgPool2d

            # Layer 2
            cur2 = self.features[4](pool1)
            bn2 = self.features[5](cur2)
            spk2 = self.features[6](bn2)
            pool2 = self.features[7](spk2)

            # Layer 3
            cur3 = self.features[8](pool2)
            bn3 = self.features[9](cur3)
            spk3 = self.features[10](bn3)

            # Layer 4
            cur4 = self.features[11](spk3)
            bn4 = self.features[12](cur4)
            spk4 = self.features[13](bn4)

            # Layer 5
            cur5 = self.features[14](spk4)
            bn5 = self.features[15](cur5)
            spk5 = self.features[16](bn5)
            pool5 = self.features[17](spk5) # Final feature output (spikes)

            # --- Classification ---
            flat_spk = self.classifier[0](pool5) # Flatten

            # Layer 6 (FC1)
            drop6 = self.classifier[1](flat_spk) # Dropout (applied to spikes here)
            fc6 = self.classifier[2](drop6)      # Linear
            bn6 = self.classifier[3](fc6)        # BatchNorm1d
            spk6 = self.classifier[4](bn6) # snn.Leaky

            # Layer 7 (FC2)
            drop7 = self.classifier[5](spk6)     # Dropout
            fc7 = self.classifier[6](drop7)      # Linear
            bn7 = self.classifier[7](fc7)        # BatchNorm1d
            spk7 = self.classifier[8](bn7) # snn.Leaky

            # Layer 8 (Output)
            fc8 = self.classifier[9](spk7)       # Linear
            # Final layer with output=True returns membrane potential
            # Final layer with output=True and init_hidden=True
            final_layer_output = self.classifier[10](fc8) # Returns (mem, spk)

            # Store the membrane potential (first element) for this time step
            mem_out_rec.append(final_layer_output[0])


        # Stack recorded membrane potentials along time dimension (dim=0)
        mem_out_rec = torch.stack(mem_out_rec, dim=0)

        # Return the recorded membrane potentials (sum over time for classification)
        return mem_out_rec # Shape: [num_steps, batch_size, num_classes]

# Example usage:
# model = AlexNetSNN(num_classes=10)
# input_tensor = torch.randn(16, 3, 32, 32) # Example batch
# spikes = encode_direct(input_tensor, num_steps=20) # Encode input
# output_spikes = model(spikes[0], num_steps=20) # Pass first step? No, pass static image
# output_spikes = model(input_tensor, num_steps=20) # Pass static image, model handles steps
# print(output_spikes.shape)