
import torch
from torch.utils.data import DataLoader

from dataset import FloodDataset

train_dataset = FloodDataset(
    image_dir="data/raw/S1Hand",
    mask_dir="data/raw/LabelHand",
    split_csv="data/splits/flood_train_data.csv"
)

train_loader = DataLoader(
    train_dataset,
    batch_size=2,
    shuffle=True,
    num_workers=0
)

images, masks, valid_masks = next(iter(train_loader))

print("Images:", images.shape)
print("Masks:", masks.shape)
print("Valid masks:", valid_masks.shape)
print("Batches per epoch:", len(train_loader))
