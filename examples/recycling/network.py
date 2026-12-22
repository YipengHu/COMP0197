# a small network pretrained on ImageNet, with a new final layer for the waste classes

import torch
from torchvision import models, transforms

from data import CLASSES, open_image


# the same preparation is used for training, evaluation and prediction
prepare = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # as in ImageNet
])


def build_network(pretrained=True):
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.mobilenet_v3_small(weights=weights)
    net.classifier = torch.nn.Linear(576, len(CLASSES))
    return net


def load_network(model_file):
    net = build_network(pretrained=False)
    net.load_state_dict(torch.load(model_file, weights_only=True))
    return net.eval()


def batches(paths, batch_size=32):
    for i in range(0, len(paths), batch_size):
        yield torch.stack([prepare(open_image(p)) for p in paths[i:i + batch_size]])


@torch.no_grad()
def predict(net, paths):
    # returns one row of class probabilities for each photo
    net.eval()
    return torch.cat([net(images).softmax(dim=1) for images in batches(paths)])
