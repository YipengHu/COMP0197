# downloads the TrashNet photos and splits them into training, validation and test sets
# source: https://github.com/garythung/trashnet (MIT licence)

import csv
import hashlib
import random
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image, ImageOps


HERE = Path(__file__).parent
DATA_PATH = HERE / 'data'
IMAGE_PATH = DATA_PATH / 'dataset-resized'
SPLIT_FILE = DATA_PATH / 'splits.csv'
URL = 'https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip'
SHA256 = '0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2'

CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

# the decision the user cares about: which bin does each item type go in?
# these are the bins on the UCL campus. Other places have other rules, so for a user who lives elsewhere,
# change both lines below. The model does not need training again, but its bin score will change
PLACE = 'UCL campus'
BINS = {
    'cardboard': 'paper and card',
    'paper': 'paper and card',
    'glass': 'mixed recycling',
    'metal': 'mixed recycling',
    'plastic': 'mixed recycling',
    'trash': 'general waste',
}

RATIO_VAL = 0.15
RATIO_TEST = 0.15
SPLIT_SEED = 197  # keep this fixed, so that everyone has the same test photos


def download():
    if SPLIT_FILE.exists():
        return
    DATA_PATH.mkdir(exist_ok=True)
    zip_file = DATA_PATH / 'dataset-resized.zip'
    print('Downloading TrashNet (43 MB)...')
    urllib.request.urlretrieve(URL, zip_file)
    if hashlib.sha256(zip_file.read_bytes()).hexdigest() != SHA256:
        zip_file.unlink()
        raise RuntimeError('The download is incomplete or has changed. Please run the script again.')
    with zipfile.ZipFile(zip_file) as z:
        z.extractall(DATA_PATH, [n for n in z.namelist() if n.startswith('dataset-resized/')])
    zip_file.unlink()
    make_splits()


def make_splits():
    # split each class separately, so that every set has the same mix of classes
    rng = random.Random(SPLIT_SEED)
    rows = []
    for name in CLASSES:
        files = sorted(f.name for f in (IMAGE_PATH / name).glob('*.jpg'))
        rng.shuffle(files)
        num_val, num_test = round(len(files) * RATIO_VAL), round(len(files) * RATIO_TEST)
        for i, f in enumerate(files):
            split = 'test' if i < num_test else 'val' if i < num_test + num_val else 'train'
            rows.append([f'{name}/{f}', name, split])
    with open(SPLIT_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['file', 'label', 'split'])
        writer.writerows(rows)


def load_split(split):
    # returns a list of (image path, label) pairs for 'train', 'val' or 'test'
    download()
    with open(SPLIT_FILE, newline='') as f:
        return [(IMAGE_PATH / r['file'], r['label']) for r in csv.DictReader(f) if r['split'] == split]


def read_label(path):
    # from the file name, e.g. glass_g07a_012.jpg, or else from the folder, e.g. glass/jar.jpg
    for name in [path.stem.split('_')[0].lower(), path.parent.name.lower()]:
        if name in CLASSES:
            return name
    return None


def read_code(path):
    # the code of the person who took the photo, e.g. g07a in glass_g07a_012.jpg
    parts = path.stem.split('_')
    return parts[1].lower() if len(parts) >= 3 else None


def find_photos(folder):
    # looks in sub-folders too
    files = sorted(f for f in Path(folder).rglob('*') if f.is_file() and not f.name.startswith('.'))
    heic = [f for f in files if f.suffix.lower() in ('.heic', '.heif')]
    if heic:
        print(f'Skipped {len(heic)} .heic photos: convert them with prepare_photos.py')
    return [f for f in files if f.suffix.lower() in ('.jpg', '.jpeg', '.png')]


def load_folder(folder):
    # your own photos, with the label in each file name
    photos = [(f, read_label(f)) for f in find_photos(folder)]
    items = [(f, label) for f, label in photos if label]
    if len(items) < len(photos):
        print(f'Skipped {len(photos) - len(items)} photos without a label in their name')
    if not items:
        raise ValueError(f'No labelled photos found in {folder}. Names should look like glass_g07a_012.jpg')
    return items


def open_image(path):
    # phones store the rotation separately from the pixels, so apply it first
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert('RGB')


if __name__ == '__main__':
    for split in ['train', 'val', 'test']:
        labels = [label for _, label in load_split(split)]
        print(f'{split:5s} {len(labels):4d} photos: ' + ', '.join(f'{c} {labels.count(c)}' for c in CLASSES))
