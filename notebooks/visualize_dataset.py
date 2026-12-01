
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio

image_dir = Path("data/raw/S1Hand")
mask_dir = Path("data/raw/LabelHand")

image_files = sorted(image_dir.glob("*.tif"))

if not image_files:
    raise FileNotFoundError("No Sentinel-1 images found.")

image_path = image_files[0]
mask_name = image_path.name.replace("S1Hand", "LabelHand")
mask_path = mask_dir / mask_name

with rasterio.open(image_path) as src:
    image = src.read()

with rasterio.open(mask_path) as src:
    mask = src.read(1)

vv = image[0]
vh = image[1]

# Display the radar bands and the ground-truth mask
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(vv, cmap="gray")
axes[0].set_title("Sentinel-1 VV")

axes[1].imshow(vh, cmap="gray")
axes[1].set_title("Sentinel-1 VH")

# Ignore invalid pixels (-1)
display_mask = np.ma.masked_where(mask == -1, mask)

axes[2].imshow(display_mask, cmap="Blues", vmin=0, vmax=1)
axes[2].set_title("Ground Truth Water Mask")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()
