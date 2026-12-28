# downloads RealWaste: 4,752 photos of waste taken at a landfill site
# source: https://github.com/sam-single/realwaste (CC BY-NC-SA 4.0; the UCI copy is listed as CC BY 4.0)

import urllib.request
import zipfile

from data import DATA_PATH


REALWASTE_PATH = DATA_PATH / 'realwaste'
URL = 'https://codeload.github.com/sam-single/realwaste/zip/156e8e9154eeb163df30fcfd767f55b19633bb06'
NUM_PHOTOS = 4752

# RealWaste has nine labels and the sorter has six. The first six match easily.
# The last three are for you to decide: use one of the sorter's labels, or None to leave the photos out
LABELS = {
    'Cardboard': 'cardboard',
    'Glass': 'glass',
    'Metal': 'metal',
    'Paper': 'paper',
    'Plastic': 'plastic',
    'Miscellaneous Trash': 'trash',
    'Textile Trash': None,
    'Food Organics': None,
    'Vegetation': None,
}


def load_realwaste():
    # returns a list of (image path, label) pairs
    if not REALWASTE_PATH.exists():
        DATA_PATH.mkdir(exist_ok=True)
        zip_file, part = DATA_PATH / 'realwaste.zip', DATA_PATH / 'realwaste_part'
        print('Downloading RealWaste (690 MB)...')
        urllib.request.urlretrieve(URL, zip_file)
        with zipfile.ZipFile(zip_file) as z:
            names = [n for n in z.namelist() if n.lower().endswith('.jpg')]
            if len(names) != NUM_PHOTOS:
                raise RuntimeError(f'Expected {NUM_PHOTOS} photos but found {len(names)}.')
            z.extractall(part, names)
        next(part.glob('*/RealWaste')).rename(REALWASTE_PATH)
        zip_file.unlink()
        next(part.iterdir()).rmdir()
        part.rmdir()
    return [(f, label) for folder, label in LABELS.items() if label
            for f in sorted((REALWASTE_PATH / folder).glob('*.jpg'))]


if __name__ == '__main__':
    items = load_realwaste()
    print(f'{len(items)} photos in use')
    for folder, label in LABELS.items():
        print(f'  {folder:20s} {len(list((REALWASTE_PATH / folder).glob("*.jpg"))):4d} photos  ->  {label or "left out"}')
