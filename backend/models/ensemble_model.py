
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet50_Weights,
    MobileNet_V3_Large_Weights,
)


class EnsembleFusionNet(nn.Module):
    def __init__(self, num_classes, pretrained=True, dropout=0.35):
        super().__init__()

        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")

        eff_weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        res_weights = ResNet50_Weights.DEFAULT if pretrained else None
        mob_weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None

        self.efficientnet = models.efficientnet_b0(weights=eff_weights)
        self.efficientnet.classifier = nn.Identity()

        self.resnet = models.resnet50(weights=res_weights)
        self.resnet.fc = nn.Identity()

        self.mobilenet = models.mobilenet_v3_large(weights=mob_weights)
        self.mobilenet.classifier = nn.Identity()

        for p in self.efficientnet.features.parameters():
            p.requires_grad = False
        for block in list(self.efficientnet.features.children())[5:]:
            for p in block.parameters():
                p.requires_grad = True

        for module in [
            self.resnet.conv1, self.resnet.bn1,
            self.resnet.layer1, self.resnet.layer2
        ]:
            for p in module.parameters():
                p.requires_grad = False

        for module in [self.resnet.layer3, self.resnet.layer4]:
            for p in module.parameters():
                p.requires_grad = True

        for p in self.mobilenet.features.parameters():
            p.requires_grad = False
        for block in list(self.mobilenet.features.children())[10:]:
            for p in block.parameters():
                p.requires_grad = True

        self.fusion = nn.Sequential(
            nn.BatchNorm1d(4288),
            nn.Linear(4288, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward_features(self, x):
        eff = self.efficientnet.features(x)
        eff = self.efficientnet.avgpool(eff).flatten(1)

        res = self.resnet.conv1(x)
        res = self.resnet.bn1(res)
        res = self.resnet.relu(res)
        res = self.resnet.maxpool(res)
        res = self.resnet.layer1(res)
        res = self.resnet.layer2(res)
        res = self.resnet.layer3(res)
        res = self.resnet.layer4(res)
        res = self.resnet.avgpool(res).flatten(1)

        mob = self.mobilenet.features(x)
        mob = self.mobilenet.avgpool(mob).flatten(1)

        return torch.cat((eff, res, mob), dim=1)

    def forward(self, x):
        features = self.forward_features(x)
        return self.fusion(features)
