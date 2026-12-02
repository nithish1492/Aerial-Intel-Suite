import torch
from torch import nn
from torchvision import models

class CustomCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        def block(inp, out, pool=True):
            layers = [nn.Conv2d(inp, out, 3, padding=1, bias=False),
                      nn.BatchNorm2d(out), nn.ReLU(inplace=True)]
            if pool: layers.append(nn.MaxPool2d(2))
            return layers
        self.features = nn.Sequential(*block(3,32), *block(32,64),
            *block(64,128), *block(128,256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(.45),
            nn.Linear(256,128), nn.ReLU(inplace=True), nn.Dropout(.25),
            nn.Linear(128,num_classes))
    def forward(self,x): return self.classifier(self.pool(self.features(x)))

def build_model(architecture="mobilenet_v3_small", pretrained=False):
    if architecture == "custom_cnn": return CustomCNN()
    if architecture == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
        return model
    if architecture == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 2)
        return model
    raise ValueError(f"Unsupported architecture: {architecture}")
