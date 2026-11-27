
import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class FaceDataset_FERPlus(Dataset):

    def __init__(self, csv_file, root_dir, transform=None, usage=None):
        self.data = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform

        required_columns = ["image", "label", "emotion", "usage"]

        for column in required_columns:
            if column not in self.data.columns:
                raise ValueError(f"Missing column: {column}")

        if self.data.empty:
            raise ValueError("FER+ dataset is empty.")

        if not self.data["label"].between(0, 6).all():
            raise ValueError("Labels must be between 0 and 6.")

        # Loc du lieu theo tap
        if usage is not None:
            valid_usages = ["Training", "PublicTest", "PrivateTest"]

            if usage not in valid_usages:
                raise ValueError(f"Invalid usage: {usage}")

            self.data = self.data[
                self.data["usage"] == usage
            ].reset_index(drop=True)

            if self.data.empty:
                raise ValueError(f"No data found for usage: {usage}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        image_path = os.path.join(
            self.root_dir,
            row["image"]
        )

        image = Image.open(image_path).convert("RGB")
        label = int(row["label"])

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "exp": label
        }
