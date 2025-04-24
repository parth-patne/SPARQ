import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


def encode_rate(images, num_steps, gain=1.0):
    """
    Rate-based encoding of images into spike trains.
    images: Tensor [B, C, H, W] in [0,1]
    returns: Tensor [T, B, C, H, W] of {0,1}
    """
    imgs = images.unsqueeze(0).repeat(num_steps, 1, 1, 1, 1)
    rand = torch.rand_like(imgs)
    return (rand * gain < imgs).float()


def normalize_weights(model, data_loader, time_steps=20, device='cpu', max_batches=5):
    """
    Layer-wise weight normalization for ANN->SNN conversion.
    Attaches hooks to ReLU layers to record max activation.
    Returns dict mapping ReLU module names to threshold = max_act / time_steps.
    """
    model.eval()
    max_act = {}
    hooks = []

    def get_hook(name):
        def hook(module, inp, out):
            act = out.detach().abs().max().item()
            if max_act[name] < act:
                max_act[name] = act
        return hook

    # Attach hooks
    for name, module in model.named_modules():
        if isinstance(module, nn.ReLU):
            max_act[name] = 0.0
            hooks.append(module.register_forward_hook(get_hook(name)))

    # Run a few batches for calibration
    batches = 0
    with torch.no_grad():
        for images, _ in data_loader:
            images = images.to(device)
            _ = model(images)
            batches += 1
            if batches >= max_batches:
                break

    # Remove hooks
    for h in hooks:
        h.remove()

    # Compute thresholds
    thresholds = {}
    for name, act in max_act.items():
        thresholds[name] = max(act / time_steps, 1e-6)
    return thresholds
