# downloads ChestMNIST, a small-image version of the NIH ChestX-ray14 dataset
# source: https://zenodo.org/records/10519652 (CC BY 4.0)

import argparse
import hashlib
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
DATA_PATH = HERE / 'data'
FILES = {  # image size: (file name, MD5, download size)
    28: ('chestmnist.npz', '02c8a6516a18b556561a56cbdd36c4a8', '83 MB'),
    64: ('chestmnist_64.npz', '9de6cd0b934ebb5b7426cfba5efbae16', '402 MB'),
    128: ('chestmnist_128.npz', 'db107e5590b27930b62dbaf558aebee3', '1.4 GB'),
    224: ('chestmnist_224.npz', '45bd33e6f06c3e8cdb481c74a89152aa', '3.9 GB'),
}
URL = 'https://zenodo.org/records/10519652/files/{}?download=1'

FINDINGS = ['atelectasis', 'cardiomegaly', 'effusion', 'infiltration', 'mass', 'nodule', 'pneumonia',
            'pneumothorax', 'consolidation', 'edema', 'emphysema', 'fibrosis', 'pleural', 'hernia']


def download(size):
    # returns the folder with the unpacked images and labels
    name, md5, download_size = FILES[size]
    folder = DATA_PATH / name.removesuffix('.npz')
    if folder.exists():
        return folder
    file, part = DATA_PATH / name, DATA_PATH / f'{folder.name}.part'
    DATA_PATH.mkdir(exist_ok=True)
    if not file.exists():
        print(f'Downloading {name} ({download_size})...')
        urllib.request.urlretrieve(URL.format(name), part)
        with open(part, 'rb') as f:
            if hashlib.file_digest(f, 'md5').hexdigest() != md5:
                raise RuntimeError('The download is incomplete or has changed. Please run the script again.')
        os.replace(part, file)
    print(f'Unpacking {name}...')
    unpacked = DATA_PATH / f'{folder.name}_part'
    with zipfile.ZipFile(file) as z:
        z.extractall(unpacked)
    unpacked.rename(folder)
    file.unlink()
    return folder


def load_split(split, size=64):
    # returns images (N, size, size) and findings (N, 14) for 'train', 'val' or 'test'
    # the images stay on disk until they are used, because the large ones may not fit in memory
    folder = download(size)
    return np.load(folder / f'{split}_images.npy', mmap_mode='r'), np.load(folder / f'{split}_labels.npy')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, default=64, choices=FILES)
    args = parser.parse_args()
    for split in ['train', 'val', 'test']:
        images, labels = load_split(split, args.size)
        print(f'{split}: {len(images)} X-rays, {labels.any(axis=1).mean():.0%} with at least one finding')
        print('  ' + ', '.join(f'{f} {n}' for f, n in zip(FINDINGS, labels.sum(axis=0))))
