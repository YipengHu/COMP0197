# evaluation script: tests a trained model on the TrashNet test photos, or on your own photos

import argparse
import csv
import json

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from data import BINS, CLASSES, HERE, PLACE, load_folder, load_split, open_image
from network import load_network, predict


def interval(correct, repeats=2000):
    # how much could the score change with a different set of photos? resample them and see
    rng = np.random.default_rng(0)
    scores = [rng.choice(correct, len(correct)).mean() for _ in range(repeats)]
    return [round(float(v), 4) for v in np.percentile(scores, [2.5, 97.5])]


def save_mistakes(rows, file, max_images=20):
    # the most confident mistakes come first
    rows = sorted((r for r in rows if r['label'] != r['predicted']), key=lambda r: -r['confidence'])[:max_images]
    if not rows:
        return
    sheet = Image.new('RGB', (5 * 200, -(-len(rows) // 5) * 220), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        x, y = i % 5 * 200, i // 5 * 220
        sheet.paste(ImageOps.fit(open_image(r['file']), (196, 180)), (x, y))
        draw.text((x + 4, y + 184), f"true: {r['label']}\nsaid: {r['predicted']} ({r['confidence']:.0%})", fill='black')
    sheet.save(file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='baseline', help='the name used in train.py')
    parser.add_argument('--photos', help='folder of your own photos, named like glass_g07a_012.jpg')
    args = parser.parse_args()

    items = load_folder(args.photos) if args.photos else load_split('test')
    test_set = 'own_photos' if args.photos else 'trashnet_test'
    output_path = HERE / 'outputs' / args.name

    ## predict
    probs = predict(load_network(output_path / 'model.pt'), [path for path, _ in items]).numpy()
    rows = [{'file': str(path), 'label': label, 'predicted': CLASSES[p.argmax()], 'confidence': float(p.max())}
            for (path, label), p in zip(items, probs)]

    ## summarise
    right_class = np.array([r['predicted'] == r['label'] for r in rows])
    right_bin = np.array([BINS[r['predicted']] == BINS[r['label']] for r in rows])
    waste = [r for r in rows if BINS[r['label']] == 'general waste']
    spoiled = sum(BINS[r['predicted']] != 'general waste' for r in waste)
    results = {
        'name': args.name,
        'test_set': test_set,
        'photos': len(rows),
        'bins': PLACE,
        'class_accuracy': round(float(right_class.mean()), 4),
        'class_accuracy_95_interval': interval(right_class),
        'bin_accuracy': round(float(right_bin.mean()), 4),
        'bin_accuracy_95_interval': interval(right_bin),
        'general_waste_photos': len(waste),
        'general_waste_put_in_recycling': spoiled,
        'found_per_class': {c: f"{sum(r['predicted'] == c for r in rows if r['label'] == c)}/"
                               f"{sum(r['label'] == c for r in rows)}" for c in CLASSES},
    }

    ## print and save
    print(f"\n{args.name} on {test_set} ({len(rows)} photos), with the bins for: {PLACE}")
    for key, title in [('class_accuracy', 'Right item type'), ('bin_accuracy', 'Right bin')]:
        low, high = results[key + '_95_interval']
        print(f'  {title:16s} {results[key]:.1%}  (95% interval {low:.1%} to {high:.1%})')
    print(f'  General waste put in a recycling bin: {spoiled} of {len(waste)}')
    print('\n  true \\ said ' + ''.join(f'{c:>10s}' for c in CLASSES))
    for c in CLASSES:
        said = [r['predicted'] for r in rows if r['label'] == c]
        print(f'  {c:12s}' + ''.join(f'{said.count(p):10d}' for p in CLASSES))

    with open(output_path / f'results_{test_set}.json', 'w') as f:
        json.dump(results, f, indent=2)
    with open(output_path / f'predictions_{test_set}.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['file', 'label', 'predicted', 'confidence'])
        writer.writeheader()
        writer.writerows(rows)
    save_mistakes(rows, output_path / f'mistakes_{test_set}.jpg')
    print(f'\nResults, predictions and mistakes saved in {output_path}')
