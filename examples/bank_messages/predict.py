# which team should read this message?  python predict.py "My card was swallowed by the cash machine!"

import argparse

from data import HERE
from network import load_network, predict


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('message')
    parser.add_argument('--name', default='baseline', help='the name used in training')
    parser.add_argument('--unsure-below', type=float, default=0.0, help='say "not sure" below this probability')
    args = parser.parse_args()

    net, classes = load_network(HERE / 'outputs' / args.name / 'model.pt')
    probs = predict(net, [args.message])[0]
    best = probs.argsort(descending=True)[:5].tolist()
    print(f'Request type: {classes[best[0]] if probs[best[0]] >= args.unsure_below else "not sure, ask a person"}')
    for i in best:
        print(f'  {classes[i]:48s} {probs[i]:.0%}')
