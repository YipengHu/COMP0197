# evaluation script: tests a trained model on the TrashNet test photos, or on your own photos

import argparse
import csv
import json

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from data import BINS, CLASSES, HERE, PLACE, load_folder, load_split, open_image, read_code
from network import load_network, predict
from run_log import trained_on


def interval(correct, repeats=2000):
    # 95% confidence interval: resample the photos many times, and see how much the accuracy moves
    rng = np.random.default_rng(0)
    scores = [rng.choice(correct, len(correct)).mean() for _ in range(repeats)]
    return [round(float(v), 4) for v in np.percentile(scores, [2.5, 97.5])]


def save_mistakes(rows, file, max_images=20):
    # the mistakes with the highest probability come first
    rows = sorted((r for r in rows if r['label'] != r['predicted']), key=lambda r: -r['probability'])[:max_images]
    if not rows:
        return
    sheet = Image.new('RGB', (5 * 200, -(-len(rows) // 5) * 220), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        x, y = i % 5 * 200, i // 5 * 220
        sheet.paste(ImageOps.fit(open_image(r['file']), (196, 180)), (x, y))
        draw.text((x + 4, y + 184), f"true: {r['label']}\npredicted: {r['predicted']} ({r['probability']:.0%})", fill='black')
    sheet.save(file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='baseline', help='the name used in train.py')
    parser.add_argument('--photos', help='folder of your own photos, named like glass_g07a_012.jpg')
    args = parser.parse_args()

    items = load_folder(args.photos) if args.photos else load_split('test')
    test_set = 'own_photos' if args.photos else 'trashnet_test'
    output_path = HERE / 'outputs' / args.name
    if any(read_code(path) == 'pack' for path, _ in items) and any('realwaste' in d for d in trained_on(args.name)):
        print('\nWARNING: this model was trained on RealWaste, and the photo pack comes from RealWaste.\n'
              'It has already seen these photos, so the scores below are too good. Do not report them.')

    ## predict
    probs = predict(load_network(output_path / 'model.pt'), [path for path, _ in items]).numpy()
    rows = [{'file': str(path), 'label': label, 'predicted': CLASSES[p.argmax()], 'probability': float(p.max())}
            for (path, label), p in zip(items, probs)]

    ## summarise
    right_item = np.array([r['predicted'] == r['label'] for r in rows])
    right_bin = np.array([BINS[r['predicted']] == BINS[r['label']] for r in rows])
    waste = [r for r in rows if BINS[r['label']] == 'general waste']
    called_waste = [r for r in rows if BINS[r['predicted']] == 'general waste']
    spoiled = sum(BINS[r['predicted']] != 'general waste' for r in waste)
    results = {
        'name': args.name,
        'test_set': test_set,
        'photos': len(rows),
        'bins': PLACE,
        'item_accuracy': round(float(right_item.mean()), 4),
        'item_accuracy_95_interval': interval(right_item),
        'bin_accuracy': round(float(right_bin.mean()), 4),
        'bin_accuracy_95_interval': interval(right_bin),
        'general_waste_photos': len(waste),
        'general_waste_put_in_recycling': spoiled,
        'general_waste_recall': round(1 - spoiled / len(waste), 4) if waste else None,
        'general_waste_precision': round((len(waste) - spoiled) / len(called_waste), 4) if called_waste else None,
        'correct_per_item': {c: f"{sum(r['predicted'] == c for r in rows if r['label'] == c)}/"
                               f"{sum(r['label'] == c for r in rows)}" for c in CLASSES},
    }

    ## print and save
    print(f"\n{args.name} on {test_set} ({len(rows)} photos), with the bins for: {PLACE}")
    for key, title in [('item_accuracy', 'Item accuracy'), ('bin_accuracy', 'Bin accuracy')]:
        low, high = results[key + '_95_interval']
        print(f'  {title:16s} {results[key]:.1%}  (95% confidence interval {low:.1%} to {high:.1%})')
    print('                   the interval is the likely range with other photos of the same kind')
    print(f'  General waste put in a recycling bin: {spoiled} of {len(waste)}')
    found = len(waste) - spoiled
    if waste and called_waste:
        print(f'  General waste: recall {found / len(waste):.0%} ({found} of {len(waste)} were found), '
              f'precision {found / len(called_waste):.0%} ({found} of {len(called_waste)} sent there belong there)')
    print('\n  true \\ predicted' + ''.join(f'{c:>10s}' for c in CLASSES))
    for c in CLASSES:
        predicted = [r['predicted'] for r in rows if r['label'] == c]
        print(f'  {c:16s}' + ''.join(f'{predicted.count(p):10d}' for p in CLASSES))

    with open(output_path / f'results_{test_set}.json', 'w') as f:
        json.dump(results, f, indent=2)
    with open(output_path / f'predictions_{test_set}.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['file', 'label', 'predicted', 'probability'])
        writer.writeheader()
        writer.writerows(rows)
    save_mistakes(rows, output_path / f'mistakes_{test_set}.jpg')
    print(f'\nResults, predictions and mistakes saved in {output_path}')
