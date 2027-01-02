# makes a folder of labelled test photos, for anyone who cannot take their own: python photo_pack.py
# they come from RealWaste, photographed at a landfill site, so they are harder than photos from a kitchen
# if you test on this pack, do not train with "--data realwaste", because it contains the same photos

import random
import shutil

from data import CLASSES, DATA_PATH
from realwaste import load_realwaste


PER_CLASS = 10


if __name__ == '__main__':
    folder = DATA_PATH / 'photo_pack'
    folder.mkdir(parents=True, exist_ok=True)
    items = load_realwaste()
    number = 0
    for c in CLASSES:
        photos = sorted(path for path, label in items if label == c)
        for path in random.Random(197).sample(photos, PER_CLASS):  # the same photos for everyone
            number += 1
            shutil.copy(path, folder / f'{c}_pack_{number:03d}{path.suffix.lower()}')
    print(f'{number} photos saved in {folder}')
    print('Test a sorter on them with: python evaluate.py --photos data/photo_pack')
