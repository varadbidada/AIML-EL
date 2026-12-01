
from dataset import FloodDataset

dataset = FloodDataset(
    image_dir="data/raw/S1Hand",
    mask_dir="data/raw/LabelHand"
)

print("Dataset length:", len(dataset))

image, mask, valid_mask = dataset[0]

print("Image shape:", image.shape)
print("Mask shape:", mask.shape)
print("Valid mask shape:", valid_mask.shape)

print("Image minimum:", image.min().item())
print("Image maximum:", image.max().item())

print("Mask values:", mask.unique())
print("Valid pixels:", valid_mask.sum().item())
