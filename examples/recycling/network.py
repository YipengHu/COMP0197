# networks pretrained on ImageNet, with a new output layer for the waste classes

import torch
from torchvision import models, transforms

from data import CLASSES, open_image


# from small and quick to large and slow
NETWORKS = ['mobilenet_v3_small', 'efficientnet_b0', 'resnet50']

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # as in ImageNet

# the same preparation is used for training, evaluation and prediction
prepare = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


def build_network(name='mobilenet_v3_small', pretrained=True):
    net = models.get_model(name, weights='IMAGENET1K_V1' if pretrained else None)
    if name == 'resnet50':
        net.fc = torch.nn.Linear(2048, len(CLASSES))
    elif name == 'efficientnet_b0':
        net.classifier = torch.nn.Linear(1280, len(CLASSES))
    else:
        net.classifier = torch.nn.Linear(576, len(CLASSES))
    return net


def final_layer(net):
    return net.fc if hasattr(net, 'fc') else net.classifier


def save_network(net, name, model_file):
    torch.save({'network': name, 'weights': net.state_dict()}, model_file)


def load_network(model_file):
    saved = torch.load(model_file, weights_only=True, map_location='cpu')
    net = build_network(saved['network'], pretrained=False)
    net.load_state_dict(saved['weights'])
    return net.eval()


def batches(paths, batch_size=32):
    for i in range(0, len(paths), batch_size):
        yield torch.stack([prepare(open_image(p)) for p in paths[i:i + batch_size]])


@torch.no_grad()
def predict(net, paths):
    # returns one row of class probabilities for each photo
    net.eval()
    return torch.cat([net(images).softmax(dim=1) for images in batches(paths)])
