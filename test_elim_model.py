
import torch
from common.elim_networks import (
    encoder_AL,
    regressor_AL,
    load_ERM_FC_Category
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Thiet bi:", device)

# Khoi tao cac thanh phan
encoder = encoder_AL().to(device)
regressor = regressor_AL(512).to(device)
classifier = load_ERM_FC_Category(512, 7).to(device)

# Tao anh gia lap
images = torch.randn(4, 3, 224, 224).to(device)

# Chuyen sang che do danh gia
encoder.eval()
regressor.eval()
classifier.eval()

with torch.no_grad():
    features = encoder(images)
    latent = regressor(features)
    outputs = classifier(latent, train=True)

print("Kich thuoc anh:", images.shape)
print("Kich thuoc dac trung:", features.shape)
print("Kich thuoc latent:", latent.shape)
print("Kich thuoc dau ra:", outputs.shape)

assert features.shape == (4, 9216)
assert latent.shape == (4, 512)
assert outputs.shape == (4, 7)

print("\nKIEM TRA MO HINH THANH CONG!")
