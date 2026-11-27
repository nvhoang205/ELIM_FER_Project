
from common.ferplus_dataset import FaceDataset_FERPlus

csv_file = "dataset/FERPlus/processed/labels.csv"
root_dir = "dataset/FERPlus/processed"

train_dataset = FaceDataset_FERPlus(
    csv_file, root_dir, usage="Training"
)

val_dataset = FaceDataset_FERPlus(
    csv_file, root_dir, usage="PublicTest"
)

test_dataset = FaceDataset_FERPlus(
    csv_file, root_dir, usage="PrivateTest"
)

print("Training:", len(train_dataset))
print("PublicTest:", len(val_dataset))
print("PrivateTest:", len(test_dataset))

assert len(train_dataset) == 26776
assert len(val_dataset) == 3372
assert len(test_dataset) == 3350

print("\nCHIA TAP DU LIEU THANH CONG!")
