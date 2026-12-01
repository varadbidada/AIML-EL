
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from dataset import FloodDataset
from model.unet import UNet


# -----------------------------
# 1. Device
# -----------------------------
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)


# -----------------------------
# 2. Dataset
# -----------------------------
train_dataset = FloodDataset(
    image_dir=ROOT / "data/raw/S1Hand",
    mask_dir=ROOT / "data/raw/LabelHand",
    split_csv=ROOT / "data/splits/flood_train_data.csv"
)

valid_dataset = FloodDataset(
    image_dir=ROOT / "data/raw/S1Hand",
    mask_dir=ROOT / "data/raw/LabelHand",
    split_csv=ROOT / "data/splits/flood_valid_data.csv"
)


# -----------------------------
# 3. DataLoaders
# -----------------------------
train_loader = DataLoader(
    train_dataset,
    batch_size=1,
    shuffle=True,
    num_workers=0
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)


# -----------------------------
# 4. Model
# -----------------------------
model = UNet(
    in_channels=2,
    out_channels=1
).to(device)


# -----------------------------
# 5. Loss and optimizer
# -----------------------------
# Calculate class imbalance from training masks
import rasterio
import numpy as np

water_pixels = 0
background_pixels = 0

for _, mask_path in train_dataset.pairs:

    with rasterio.open(mask_path) as src:
        mask = src.read(1)

    valid = (mask == 0) | (mask == 1)

    water_pixels += np.sum(mask[valid] == 1)
    background_pixels += np.sum(mask[valid] == 0)

print("Water pixels:", water_pixels)
print("Background pixels:", background_pixels)

# Give water pixels more importance
pos_weight_value = background_pixels / max(water_pixels, 1)

# Avoid an excessively large weight
pos_weight_value = min(pos_weight_value, 50.0)

print("Water class weight:", pos_weight_value)

criterion = nn.BCEWithLogitsLoss(
    reduction="none",
    pos_weight=torch.tensor(
        pos_weight_value,
        dtype=torch.float32,
        device=device
    )
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# -----------------------------
# 6. Training settings
# -----------------------------
EPOCHS = 20

best_val_loss = float("inf")

save_dir = Path(
    "/content/drive/MyDrive/FloodVision/checkpoints"
)

save_dir.mkdir(parents=True, exist_ok=True)
save_dir.mkdir(exist_ok=True)

best_model_path = save_dir / "best_unet.pth"


# -----------------------------
# 7. Training loop
# -----------------------------
for epoch in range(EPOCHS):

    model.train()

    train_loss_total = 0.0
    train_batches = 0

    for images, masks, valid_masks in train_loader:

        images = images.to(device)
        masks = masks.to(device)
        valid_masks = valid_masks.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        # Remove output channel dimension
        outputs = outputs.squeeze(1)

        # Pixel-wise BCE loss
        loss_map = criterion(outputs, masks)

        # Ignore invalid pixels
        loss = (
            loss_map * valid_masks
        ).sum() / valid_masks.sum().clamp(min=1)

        loss.backward()
        optimizer.step()

        train_loss_total += loss.item()
        train_batches += 1

    avg_train_loss = (
        train_loss_total / train_batches
    )


    # -----------------------------
    # 8. Validation
    # -----------------------------
    model.eval()

    val_loss_total = 0.0
    val_batches = 0

    with torch.no_grad():

        for images, masks, valid_masks in valid_loader:

            images = images.to(device)
            masks = masks.to(device)
            valid_masks = valid_masks.to(device)

            outputs = model(images).squeeze(1)

            loss_map = criterion(outputs, masks)

            loss = (
                loss_map * valid_masks
            ).sum() / valid_masks.sum().clamp(min=1)

            val_loss_total += loss.item()
            val_batches += 1

    avg_val_loss = (
        val_loss_total / val_batches
    )


    # -----------------------------
    # 9. Print results
    # -----------------------------
    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {avg_train_loss:.4f} "
        f"Val Loss: {avg_val_loss:.4f}"
    )


    # -----------------------------
    # 10. Save best model
    # -----------------------------
    if avg_val_loss < best_val_loss:

        best_val_loss = avg_val_loss

        torch.save(
            model.state_dict(),
            best_model_path
        )

        print("Best model saved!")

    # Save best model
    if avg_val_loss < best_val_loss:

        best_val_loss = avg_val_loss

        torch.save(
            model.state_dict(),
            best_model_path
        )

        print("Best model saved!")

    # Save latest checkpoint after every epoch
    checkpoint = {
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": best_val_loss
    }

    torch.save(
        checkpoint,
        save_dir / "last_checkpoint.pth"
    )

    print("Latest checkpoint saved!")   

print("\nTraining completed.")
print("Best validation loss:", best_val_loss)
print("Model saved at:", best_model_path)
