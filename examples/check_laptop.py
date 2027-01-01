# checks that this laptop is ready for the labs, and measures how fast it trains

import argparse
import importlib
import platform
import shutil
import sys
import time
from pathlib import Path


HERE = Path(__file__).parent
PACKAGES = {  # name to import: name to install
    'torch': 'torch', 'torchvision': 'torchvision', 'numpy': 'numpy', 'PIL': 'pillow', 'gradio': 'gradio',
    'onnx': 'onnx', 'onnxscript': 'onnxscript', 'onnxruntime': 'onnxruntime', 'pillow_heif': 'pillow-heif',
    'psutil': 'psutil', 'sklearn': 'scikit-learn', 'transformers': 'transformers',
}


def check_packages():
    problems = []
    if sys.version_info < (3, 11):
        problems.append(f'Python {platform.python_version()} is too old. Create the environment with Python 3.12.')
    for module, package in PACKAGES.items():
        try:
            importlib.import_module(module)
            print(f'  ok       {package}')
        except Exception as error:  # a broken installation can fail in many ways
            print(f'  MISSING  {package}')
            problems.append(f'{package}: {error}')
    return problems


def speed_test(network, seconds, batch_size=32):
    # trains on random images, so that nothing has to be downloaded
    import torch
    from torchvision import models
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    net = models.get_model(network, weights=None).to(device).train()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    images = torch.randn(batch_size, 3, 224, 224, device=device)
    labels = torch.randint(0, 1000, (batch_size,), device=device)

    def step():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(images), labels)
        loss.backward()
        optimizer.step()
        loss.item()  # waits for a GPU to finish

    for _ in range(2):  # the first steps are always slow
        step()
    start, steps = time.time(), 0
    while time.time() - start < seconds:
        step()
        steps += 1
    return device, steps * batch_size / (time.time() - start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--network', default='mobilenet_v3_small', help='e.g. efficientnet_b0 or resnet50')
    parser.add_argument('--seconds', type=int, default=30, help='length of the speed test')
    args = parser.parse_args()

    print('Packages')
    problems = check_packages()
    if problems:
        print('\nNot ready yet:')
        for problem in problems:
            print(f'  - {problem}')
        print('Activate the comp0197 environment, then follow the install steps in docs/setup.md again.')
        sys.exit(1)

    import psutil
    import torch
    print(f'\nSpeed test: training {args.network} for {args.seconds} seconds...')
    device, speed = speed_test(args.network, args.seconds)
    gpu = {'cuda': lambda: torch.cuda.get_device_name(0), 'mps': lambda: 'Apple GPU', 'cpu': lambda: 'none'}[device]()
    free = shutil.disk_usage(HERE).free / 1e9
    battery = psutil.sensors_battery() if hasattr(psutil, 'sensors_battery') else None
    card = [
        ('System', f'{platform.system()} {platform.machine()}'),
        ('Processor cores', psutil.cpu_count(logical=False) or psutil.cpu_count()),
        ('Memory', f'{psutil.virtual_memory().total / 1e9:.0f} GB'),
        ('GPU', gpu),
        ('Free disk space', f'{free:.0f} GB'),
        ('Network', args.network),
        ('Training speed', f'{speed:.0f} photos per second'),
    ]
    text = '\n'.join(f'{name:16s} {value}' for name, value in card)
    with open(HERE / 'laptop_card.txt', 'a') as f:
        f.write(text + '\n\n')
    print(f'\nYour laptop card, also added to {HERE / "laptop_card.txt"}\n\n{text}\n')
    if free < 10:
        print('Free some disk space: the labs need about 10 GB.')
    if battery and not battery.power_plugged:
        print('This laptop is on battery, which can slow it down. Plug it in and test again.')
    print('Ready for the labs.')
