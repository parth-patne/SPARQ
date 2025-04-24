import torch

print("PyTorch version:", torch.__version__)
print("Supported quantized engines:", torch.backends.quantized.supported_engines)

try:
    qconv = torch.nn.quantized.Conv2d(3, 8, 3)
    x = torch.quantize_per_tensor(torch.randn(1, 3, 32, 32), scale=0.1, zero_point=0, dtype=torch.qint8)
    y = qconv(x)
    print("Quantized Conv2d works! Quantized inference is supported on this build.")
except NotImplementedError as e:
    print("Quantized Conv2d NOT supported:")
    print(e)
except Exception as e:
    print("Other error during quantized Conv2d test:")
    print(e)
