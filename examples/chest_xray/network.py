# networks that score how likely an X-ray is to show any finding

import numpy as np
import torch
import torch.nn as nn
from torchvision import models


# from small and quick to large and slow
NETWORKS = ['small', 'resnet18', 'densenet121']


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


class PretrainedNet(nn.Module):
    # a larger network that has already learned from everyday photos
    def __init__(self, name, pretrained):
        super().__init__()
        self.net = models.get_model(name, weights='IMAGENET1K_V1' if pretrained else None)
        if name == 'resnet18':
            self.net.fc = nn.Linear(512, 1)
        else:
            self.net.classifier = nn.Linear(1024, 1)

    def forward(self, x):
        return self.net(x.expand(-1, 3, -1, -1)).squeeze(1)  # it expects red, green and blue


def build_network(name, pretrained=False):
    return Net() if name == 'small' else PretrainedNet(name, pretrained)


def save_network(net, name, size, model_file):
    torch.save({'network': name, 'size': size, 'weights': net.state_dict()}, model_file)


def load_network(model_file):
    # returns the network and the image size it was trained on
    saved = torch.load(model_file, weights_only=True, map_location='cpu')
    net = build_network(saved['network'])
    net.load_state_dict(saved['weights'])
    return net.to(pick_device()).eval(), saved['size']


def pick_device():
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


def prepare(images):
    # uint8 images (N, H, W) to a normalised tensor (N, 1, H, W)
    return (torch.from_numpy(np.array(images)).float().unsqueeze(1) / 255 - 0.5) / 0.25


@torch.no_grad()
def predict(net, images):
    # returns one score between 0 and 1 for each X-ray; higher means read it sooner
    net.eval()
    device = next(net.parameters()).device
    return torch.cat([net(prepare(images[i:i + 256]).to(device)).sigmoid().cpu()
                      for i in range(0, len(images), 256)]).numpy()
