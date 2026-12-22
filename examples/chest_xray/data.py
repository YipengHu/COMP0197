# downloads ChestMNIST, a small-image version of the NIH ChestX-ray14 dataset
# source: https://zenodo.org/records/10519652 (CC BY 4.0)

import argparse
import hashlib
import urllib.request
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
DATA_PATH = HERE / 'data'
FILES = {  # image size: (file name, MD5, download size)
    28: ('chestmnist.npz', '02c8a6516a18b556561a56cbdd36c4a8', '83 MB'),
    64: ('chestmnist_64.npz', '9de6cd0b934ebb5b7426cfba5efbae16', '402 MB'),
}
URL = 'https://zenodo.org/records/10519652/files/{}?download=1'

FINDINGS = ['atelectasis', 'cardiomegaly', 'effusion', 'infiltration', 'mass', 'nodule', 'pneumonia',
            'pneumothorax', 'consolidation', 'edema', 'emphysema', 'fibrosis', 'pleural', 'hernia']


def download(size):
    name, md5, megabytes = FILES[size]
    file = DATA_PATH / name
    if not file.exists():
        DATA_PATH.mkdir(exist_ok=True)
        part = file.with_suffix('.part')
        print(f'Downloading {name} ({megabytes})...')
        urllib.request.urlretrieve(URL.format(name), part)
        if hashlib.md5(part.read_bytes()).hexdigest() != md5:
            part.unlink()
            raise RuntimeError('The download is incomplete or has changed. Please run the script again.')
        part.rename(file)
    return file


def load_split(split, size=64):
    # returns images (N, size, size) and findings (N, 14) for 'train', 'val' or 'test'
    with np.load(download(size)) as f:
        return f[f'{split}_images'], f[f'{split}_labels']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, default=64, choices=FILES)
    args = parser.parse_args()
    for split in ['train', 'val', 'test']:
        images, labels = load_split(split, args.size)
        print(f'{split}: {len(images)} X-rays, {labels.any(axis=1).mean():.0%} with at least one finding')
        print('  ' + ', '.join(f'{f} {n}' for f, n in zip(FINDINGS, labels.sum(axis=0))))
