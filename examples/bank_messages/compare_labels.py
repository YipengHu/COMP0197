# compares the labels that two people gave to the same messages: python compare_labels.py mine.csv partner.csv

import argparse
from collections import Counter

from sklearn.metrics import cohen_kappa_score

from data import load_own


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('first', help='a CSV file with the columns text,label')
    parser.add_argument('second', help='the same messages, labelled by someone else')
    args = parser.parse_args()

    first, second = dict(load_own(args.first)), dict(load_own(args.second))
    shared = [text for text in first if text in second]
    if not shared:
        parser.error('These files have no messages in common.')
    a, b = [first[t] for t in shared], [second[t] for t in shared]
    agreed = sum(x == y for x, y in zip(a, b))
    print(f'Same label for {agreed} of {len(shared)} messages ({agreed / len(shared):.0%})')
    print(f"Cohen's kappa {cohen_kappa_score(a, b):.2f}  (0: no better than chance, 1: always agree)" if len(set(a + b)) > 1
          else 'Only one label was used, so agreement says little.')
    for (x, y), count in Counter((x, y) for x, y in zip(a, b) if x != y).most_common():
        print(f'\n{count} x  {x} / {y}')
        for t in shared:
            if (first[t], second[t]) == (x, y):
                print(f'    {t[:100]}')
