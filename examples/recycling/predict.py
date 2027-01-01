# which bin does this go in?  python predict.py photo.jpg

import argparse

from data import BINS, CLASSES, HERE, PLACE
from network import load_network, predict


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('photo')
    parser.add_argument('--name', default='baseline', help='the name used in train.py')
    args = parser.parse_args()

    probs = predict(load_network(HERE / 'outputs' / args.name / 'model.pt'), [args.photo])[0]
    best = CLASSES[probs.argmax()]
    print(f'Bin: {BINS[best]}, {PLACE}  (looks like {best}, {probs.max():.0%} confident)')
    for p, c in sorted(zip(probs.tolist(), CLASSES), reverse=True):
        print(f'  {c:10s} {p:.0%}')
