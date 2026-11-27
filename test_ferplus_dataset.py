
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from common.ferplus_dataset import FaceDataset_FERPlus


csv_file = "dataset/FERPlus/processed/labels.csv"
root_dir = "dataset/FERPlus/processed"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    )
])

dataset = FaceDataset_FERPlus(
    csv_file=csv_file,
    root_dir=root_dir,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True
)

batch = next(iter(loader))

images = batch["image"]
labels = batch["exp"]

print("Tong so mau:", len(dataset))
print("Kich thuoc images:", images.shape)
print("Kich thuoc labels:", labels.shape)
print("Kieu du lieu images:", images.dtype)
print("Kieu du lieu labels:", labels.dtype)
print("Nhan trong batch:", labels.tolist())

assert images.shape == (4, 3, 224, 224)
assert labels.shape == (4,)
assert labels.min() >= 0 and labels.max() <= 6

print("\nDATASET KIEM TRA THANH CONG!")
