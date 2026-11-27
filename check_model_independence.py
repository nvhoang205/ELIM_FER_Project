import torch

from common.elim_networks import encoder_AL
from common.baseline_network import AlexNetBaseline

encoder = encoder_AL()
baseline = AlexNetBaseline(num_classes=7)

elim_weight = encoder.features[0].weight
baseline_weight = baseline.features[0].weight

print("========== MODEL INDEPENDENCE ==========")

print(
    "Shared weight:",
    elim_weight is baseline_weight
)

print(
    "Shared storage:",
    elim_weight.data_ptr() == baseline_weight.data_ptr()
)

print("\n========== INITIAL WEIGHT COMPARISON ==========")

print(
    "Same initial weights:",
    torch.equal(elim_weight, baseline_weight)
)

print(
    "Maximum absolute difference:",
    torch.max(torch.abs(elim_weight - baseline_weight)).item()
)