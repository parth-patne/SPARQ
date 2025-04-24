import torch

print("Supported quantized engines:", torch.backends.quantized.supported_engines)
try:
    torch.backends.quantized.engine = 'fbgemm'
    print("Set quantized engine to:", torch.backends.quantized.engine)
    qconv = torch.nn.quantized.Conv2d(3, 8, 3)
    x = torch.quantize_per_tensor(torch.randn(1, 3, 32, 32), scale=0.1, zero_point=0, dtype=torch.quint8)
    y = qconv(x)
    print("Quantized Conv2d works! Output shape:", y.shape)
except Exception as e:
    print("Quantized Conv2d failed:")
    print(e)
