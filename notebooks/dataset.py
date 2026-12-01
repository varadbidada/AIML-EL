
from pathlib import Path
import csv

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


class FloodDataset(Dataset):

    def __init__(self, image_dir, mask_dir, split_csv):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.split_csv = Path(split_csv)

        self.pairs = []

        with open(self.split_csv, "r", newline="") as file:
            reader = csv.reader(file)

            for row in reader:
                if len(row) < 2:
                    continue

                image_name = row[0].strip()
                mask_name = row[1].strip()

                image_path = self.image_dir / image_name
                mask_path = self.mask_dir / mask_name

                if image_path.exists() and mask_path.exists():
                    self.pairs.append(
                        (image_path, mask_path)
                    )
                else:
                    print("Missing pair:", image_name, mask_name)

        print(
            f"{self.split_csv.name}: "
            f"{len(self.pairs)} samples"
        )

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):

        image_path, mask_path = self.pairs[index]

        # Read Sentinel-1 radar image
        with rasterio.open(image_path) as src:
            image = src.read().astype(np.float32)

        # Replace NaN and infinite values
        image = np.nan_to_num(
            image,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        # Read ground-truth mask
        with rasterio.open(mask_path) as src:
            mask = src.read(1)

        # Use VV and VH channels
        image = image[:2]

        # Normalize each channel
        for channel in range(image.shape[0]):

            band = image[channel]

            lower = np.percentile(band, 2)
            upper = np.percentile(band, 98)

            band = np.clip(band, lower, upper)

            if upper > lower:
                band = (band - lower) / (upper - lower)
            else:
                band = np.zeros_like(band)

            image[channel] = band

        # Valid mask pixels are 0 or 1
        valid_mask = (
            (mask == 0) | (mask == 1)
        )

        # Invalid pixels are ignored during loss calculation
        mask = np.where(
            valid_mask, mask, 0
        ).astype(np.float32)

        image = torch.from_numpy(
            image.copy()
        ).float()

        mask = torch.from_numpy(
            mask.copy()
        ).float()

        valid_mask = torch.from_numpy(
            valid_mask.copy()
        ).float()

        return image, mask, valid_mask
