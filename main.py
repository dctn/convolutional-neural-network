import torch
import time

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)
# device = "cpu"

x = torch.randn(10000, 10000, device=device)
y = torch.randn(10000, 10000, device=device)

start = time.time()
z = torch.mm(x, y)
torch.cuda.synchronize()
print("Matrix multiply done in:", time.time() - start, "seconds")
