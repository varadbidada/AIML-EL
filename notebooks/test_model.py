
import torch
import sys
from pathlib import Path

# Add project root to Python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from model.unet import UNet

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

model = UNet().to(device)

# Test with a dummy batch
dummy_input = torch.randn(
    2, 2, 512, 512
).to(device)

with torch.no_grad():
    output = model(dummy_input)

print("Input shape:", dummy_input.shape)
print("Output shape:", output.shape)

print(
    "Parameters:",
    sum(p.numel() for p in model.parameters())
)
