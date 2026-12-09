import torch

# 1. What do we have?
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("MPS available:", torch.backends.mps.is_available())

# 2. Pick the best device: NVIDIA GPU, then Apple GPU, then CPU
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print("Using device:", device)

# 3. Tensor warm-up
x = torch.arange(float(6))        # like range(6), but as a tensor
y = x.reshape(2, 3)        # same 6 numbers, arranged as 2 rows x 3 columns
print("x dtype:", x.dtype)
print("y shape:", y.shape)
print("y device:", y.device)

try:
    print("mean:", y.mean())
except RuntimeError as e:
    print("mean failed:", e)

# 4. Move to the chosen device
y = y.to(device)
print("y device after .to():", y.device)