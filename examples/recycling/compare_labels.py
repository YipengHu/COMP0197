# compares the labels from two people, or from a person and the sorter
# python compare_labels.py g07a g07b --write data/my_photos

import argparse
import csv
from collections import Counter

from sklearn.metrics import cohen_kappa_score

from data import CLASSES, HERE, find_photos
from label_photos import photo_id, read_labels


LABEL_PATH = HERE / 'outputs' / 'labels'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('first', help='the name used with --by in label_photos.py')
    parser.add_argument('second')
    parser.add_argument('--write', metavar='FOLDER', help='put the agreed labels into the names of these photos')
    args = parser.parse_args()

    first, second = (read_labels(LABEL_PATH / f'{name}.csv') for name in (args.first, args.second))
    shared = sorted(first.keys() & second.keys())
    if not shared:
        parser.error('These two have not labelled any of the same photos.')
    pairs = {p: (first[p]['label'], second[p]['label']) for p in shared}
    agreed = {p: a for p, (a, b) in pairs.items() if a == b and a in CLASSES}

    ## how long, and how often do they agree?
    for name, labels in [(args.first, first), (args.second, second)]:
        seconds = sorted(float(labels[p]['seconds']) for p in shared)
        print(f'{name:12s} {seconds[len(seconds) // 2]:6.1f} seconds for a typical photo, {sum(seconds) / 60:.1f} minutes in all')
    print(f'\nSame label for {len(agreed)} of {len(shared)} photos ({len(agreed) / len(shared):.0%})')
    a, b = zip(*pairs.values())
    if len(set(a + b)) > 1:
        print(f"Cohen's kappa {cohen_kappa_score(a, b):.2f}  (0: no better than chance, 1: always agree)")

    ## the photos they disagree on, for a decision by hand
    decide_file = LABEL_PATH / f'decide_{args.first}_{args.second}.csv'
    decisions = {p: r['decision'] for p, r in read_labels(decide_file).items()} if decide_file.exists() else {}
    to_decide = [p for p in shared if p not in agreed]
    if to_decide:
        print(f'\n{args.first} and {args.second} said:')
        for (a, b), count in Counter(pairs[p] for p in to_decide).most_common():
            print(f'  {count:3d} x  {a} / {b}')
        with open(decide_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['photo', args.first, args.second, 'decision'])
            writer.writerows([p, *pairs[p], decisions.get(p, '')] for p in to_decide)
        print(f'Discuss these, and fill in the decision column of {decide_file}')

    ## put the labels into the file names
    if args.write:
        final = agreed | {p: d.strip().lower() for p, d in decisions.items() if d.strip().lower() in CLASSES and p in to_decide}
        renamed = 0
        for path in find_photos(args.write):
            label = final.get(photo_id(path))
            if label:
                path.rename(path.with_name(f'{label}_{photo_id(path)}{path.suffix}'))
                renamed += 1
        print(f'\n{renamed} photos named with their label; {len(shared) - len(final)} still to decide')
