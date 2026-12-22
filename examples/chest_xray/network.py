# a small convolutional network that scores how likely an X-ray is to show any finding

import torch
import torch.nn as nn


def block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Linear(128, 1)

    def forward(self, x):
        x = self.features(x).mean(dim=(2, 3))  # works for any image size
        return self.classifier(x).squeeze(1)


def prepare(images):
    # uint8 images (N, H, W) to a normalised tensor (N, 1, H, W)
    return (torch.from_numpy(images).float().unsqueeze(1) / 255 - 0.5) / 0.25


@torch.no_grad()
def predict(net, images):
    # returns one score between 0 and 1 for each X-ray; higher means read it sooner
    net.eval()
    return torch.cat([net(prepare(images[i:i + 256])).sigmoid() for i in range(0, len(images), 256)]).numpy()
