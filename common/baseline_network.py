import copy
import torch
import torch.nn as nn

from common.elim_networks import alexnet


class AlexNetBaseline(nn.Module):

    def __init__(self, num_classes=7):
        super().__init__()

        self.features = copy.deepcopy(alexnet._features)
        self.avgpool = copy.deepcopy(alexnet.avgpool)

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(9216, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)