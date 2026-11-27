
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from common.ferplus_dataset import FaceDataset_FERPlus
from common.elim_networks import alexnet

from train_baseline import AlexNetBaseline

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    )
])

dataset = FaceDataset_FERPlus(
    "dataset/FERPlus/processed/labels.csv",
    "dataset/FERPlus/processed",
    transform=transform,
    usage="Training"
)

loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

model = AlexNetBaseline(7).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0001
)

model.train()

batch = next(iter(loader))

images = batch["image"].to(DEVICE)
labels = batch["exp"].to(DEVICE)

optimizer.zero_grad()

outputs = model(images)

loss = criterion(outputs, labels)

loss.backward()
optimizer.step()

print("Images:", images.shape)
print("Outputs:", outputs.shape)
print("Loss:", loss.item())

if DEVICE.type == "cuda":
    print(
        "GPU memory:",
        round(torch.cuda.memory_allocated() / 1024**2, 2),
        "MB"
    )

print("\nBASELINE BATCH THANH CONG!")
