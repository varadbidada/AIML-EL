
from pathlib import Path
import rasterio
import numpy as np

image_dir = Path("data/raw/S1Hand")
mask_dir = Path("data/raw/LabelHand")

image_files = list(image_dir.glob("*.tif"))

if not image_files:
    raise FileNotFoundError("No Sentinel-1 GeoTIFFs found.")

image_path = image_files[0]

# Match the mask by filename
mask_path = mask_dir / image_path.name

print("Image:", image_path.name)
print("Mask exists:", mask_path.exists())

with rasterio.open(image_path) as src:
    image = src.read()

    print("Image shape:", image.shape)
    print("Bands:", src.count)
    print("Resolution:", src.res)
    print("CRS:", src.crs)
    print("Data type:", src.dtypes)

    print("VV range:", np.nanmin(image[0]), np.nanmax(image[0]))
    print("VH range:", np.nanmin(image[1]), np.nanmax(image[1]))

if mask_path.exists():
    with rasterio.open(mask_path) as src:
        mask = src.read(1)

        print("Mask shape:", mask.shape)
        print("Mask unique values:", np.unique(mask))