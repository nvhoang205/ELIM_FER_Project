
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import transforms

from common.ferplus_dataset import FaceDataset_FERPlus
from common.elim_networks import (
    encoder_AL,
    regressor_AL,
    load_ERM_FC_Category
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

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
    pin_memory=True
)

encoder = encoder_AL().to(device)
regressor = regressor_AL(512).to(device)
classifier = load_ERM_FC_Category(512, 7).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    list(encoder.parameters()) +
    list(regressor.parameters()) +
    list(classifier.parameters()),
    lr=0.0001
)

encoder.train()
regressor.train()
classifier.train()

batch = next(iter(loader))

images = batch["image"].to(device)
labels = batch["exp"].to(device)

optimizer.zero_grad()

features = encoder(images)
latent = regressor(features)
outputs = classifier(latent, train=True)

loss = criterion(outputs, labels)

loss.backward()
optimizer.step()

print("Images:", images.shape)
print("Features:", features.shape)
print("Latent:", latent.shape)
print("Outputs:", outputs.shape)
print("Loss:", loss.item())
print("GPU memory:", round(torch.cuda.memory_allocated() / 1024**2, 2), "MB")

print("\nTRAINING BATCH THANH CONG!")
