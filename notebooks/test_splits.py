
from dataset import FloodDataset

common = {
    "image_dir": "data/raw/S1Hand",
    "mask_dir": "data/raw/LabelHand",
}

train_dataset = FloodDataset(
    **common,
    split_csv="data/splits/flood_train_data.csv"
)

valid_dataset = FloodDataset(
    **common,
    split_csv="data/splits/flood_valid_data.csv"
)

test_dataset = FloodDataset(
    **common,
    split_csv="data/splits/flood_test_data.csv"
)

print("\n--- Dataset Summary ---")
print("Training samples:", len(train_dataset))
print("Validation samples:", len(valid_dataset))
print("Testing samples:", len(test_dataset))

# Check one training sample
image, mask, valid_mask = train_dataset[0]

print("\nImage shape:", image.shape)
print("Mask shape:", mask.shape)
print("Mask values:", mask.unique())
print("Image finite:", image.isfinite().all().item())
