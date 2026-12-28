# turns photos from a phone into shared copies: python prepare_photos.py path/to/phone_photos --code g07a
# the copies are smaller, the right way up, and have no hidden data such as where they were taken

import argparse
import io
import re
from pathlib import Path

from PIL import Image, ImageCms, ImageOps
from pillow_heif import register_heif_opener

from data import HERE


MAX_SIZE = 1024
TYPES = ('.jpg', '.jpeg', '.png', '.heic', '.heif')


def clean(path):
    with Image.open(path) as img:
        profile = img.info.get('icc_profile')
        img = ImageOps.exif_transpose(img).convert('RGB')
    if profile:  # phones often use a wider range of colours than web pages expect
        img = ImageCms.profileToProfile(img, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                        ImageCms.createProfile('sRGB'))
    img.thumbnail((MAX_SIZE, MAX_SIZE))
    copy = Image.new('RGB', img.size)  # a new image takes the pixels and nothing else
    copy.paste(img)
    return copy


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', help='folder of photos copied from your phone')
    parser.add_argument('--code', required=True, help='your group number and letter, e.g. g07a')
    parser.add_argument('--to', default=HERE / 'data' / 'my_photos', help='where to put the copies')
    args = parser.parse_args()
    if not re.fullmatch(r'g\d\d[a-h]', args.code):
        parser.error('--code should look like g07a: your group number with two digits, then your letter')

    register_heif_opener()
    output_path = Path(args.to)
    output_path.mkdir(parents=True, exist_ok=True)
    if any(output_path.glob(f'*_{args.code}_*.jpg')):
        parser.error(f'{output_path} already has photos for {args.code}. Move them away, or choose another --to.')

    files = sorted(f for f in Path(args.folder).iterdir()
                   if f.suffix.lower() in TYPES and not f.name.startswith('.'))
    for i, file in enumerate(files, start=1):
        clean(file).save(output_path / f'unlabelled_{args.code}_{i:03d}.jpg', quality=90)
    print(f'{len(files)} photos saved in {output_path}')
    print('Look through them before you share them: no people, addresses or documents.')
