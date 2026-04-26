import torch
import torch.nn as nn
from torchvision import models

class ThreeStreamModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        base = models.mobilenet_v3_large(weights=None)
        self.cnn = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        for param in self.cnn.parameters():
            param.requires_grad = True

        self.frame_fc = nn.Sequential(
            nn.Linear(960, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128)
        )

        self.pose_fc = nn.Sequential(
            nn.Linear(34, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.obj_fc = nn.Sequential(
            nn.Linear(36, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.classifier = nn.Sequential(
            nn.Linear(128 + 64 + 64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, f, p, o):
        # Handle case where shape is (B, T, H, W, C) -> Permute to (B, T, C, H, W)
        if f.shape[-1] == 3:
            f = f.permute(0, 1, 4, 2, 3)
            
        B, T, C, H, W = f.shape

        f = f.reshape(B * T, C, H, W)
        f = self.cnn(f)
        f = self.pool(f).view(B, T, -1)

        f = f.mean(dim=1)
        f = self.frame_fc(f)

        p = p.mean(dim=1)
        p = self.pose_fc(p)

        o = self.obj_fc(o)

        x = torch.cat([f, p, o], dim=1)

        return self.classifier(x)

def load_local_model(weights_path, device, num_classes=8):
    model = ThreeStreamModel(num_classes=num_classes)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model
