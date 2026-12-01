
import sys
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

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

print("Evaluation device:", device)


# -----------------------------
# 2. Test dataset
# -----------------------------
test_dataset = FloodDataset(
    image_dir=ROOT / "data/raw/S1Hand",
    mask_dir=ROOT / "data/raw/LabelHand",
    split_csv=ROOT / "data/splits/flood_test_data.csv"
)


# -----------------------------
# 3. Load trained model
# -----------------------------
model = UNet(
    in_channels=2,
    out_channels=1
).to(device)

model_path = ROOT / "model/best_unet.pth"

model.load_state_dict(
    torch.load(model_path, map_location=device)
)

model.eval()

print("Trained model loaded!")


# -----------------------------
# 4. Evaluation metrics
# -----------------------------
total_tp = 0
total_fp = 0
total_fn = 0

with torch.no_grad():

    for index in range(len(test_dataset)):

        image, mask, valid_mask = test_dataset[index]

        image = image.unsqueeze(0).to(device)

        output = model(image)

        probabilities = torch.sigmoid(output)
        prediction = (probabilities > 0.5).squeeze(0).squeeze(0)

        mask = mask.to(device).bool()
        valid_mask = valid_mask.to(device).bool()

        # Evaluate only valid pixels
        prediction = prediction[valid_mask]
        target = mask[valid_mask]

        total_tp += (
            prediction & target
        ).sum().item()

        total_fp += (
            prediction & ~target
        ).sum().item()

        total_fn += (
            ~prediction & target
        ).sum().item()


# -----------------------------
# 5. Calculate scores
# -----------------------------
epsilon = 1e-7

iou = total_tp / (
    total_tp + total_fp + total_fn + epsilon
)

dice = (2 * total_tp) / (
    2 * total_tp + total_fp + total_fn + epsilon
)

precision = total_tp / (
    total_tp + total_fp + epsilon
)

recall = total_tp / (
    total_tp + total_fn + epsilon
)


print("\n------ FloodVision Test Results ------")
print(f"IoU       : {iou:.4f}")
print(f"Dice      : {dice:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")


# -----------------------------
# 6. Visualize one prediction
# -----------------------------
image, mask, valid_mask = test_dataset[0]

with torch.no_grad():

    input_tensor = image.unsqueeze(0).to(device)

    output = model(input_tensor)

    prediction = (
        torch.sigmoid(output) > 0.5
    ).squeeze().cpu().numpy()


image = image.cpu().numpy()
mask = mask.cpu().numpy()
valid_mask = valid_mask.cpu().numpy().astype(bool)

# Hide invalid pixels in the ground truth
ground_truth = np.ma.masked_where(
    ~valid_mask, mask
)

prediction_display = np.ma.masked_where(
    ~valid_mask, prediction
)

fig, axes = plt.subplots(
    1, 3, figsize=(15, 5)
)

axes[0].imshow(image[0], cmap="gray")
axes[0].set_title("Sentinel-1 VV")

axes[1].imshow(
    ground_truth,
    cmap="Blues",
    vmin=0,
    vmax=1
)
axes[1].set_title("Ground Truth")

axes[2].imshow(
    prediction_display,
    cmap="Blues",
    vmin=0,
    vmax=1
)
axes[2].set_title("FloodVision Prediction")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

output_dir = ROOT / "outputs/evaluation"
output_dir.mkdir(parents=True, exist_ok=True)

figure_path = output_dir / "prediction_comparison.png"

plt.savefig(figure_path, dpi=150)
plt.show()

print("\nPrediction image saved to:", figure_path)
