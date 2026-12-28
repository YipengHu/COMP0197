# train script: learns to score X-rays by whether they show any of the 14 findings

import argparse
import time

import numpy as np
import torch

from data import HERE, load_split
from network import build_network, predict, prepare, save_network


def rank_score(scores, labels):
    # area under the ROC curve: the chance that a random X-ray with a finding scores
    # higher than a random one without. 0.5 is guessing and 1.0 is perfect.
    # tied scores share their average position
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (counts.cumsum() - (counts - 1) / 2)[inverse]
    pos = labels.astype(bool)
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='baseline', help='results are saved in outputs/<name>')
    parser.add_argument('--size', type=int, default=64, choices=[28, 64], help='image size in pixels')
    parser.add_argument('--num-train', type=int, default=20000, help='number of training X-rays; 0 uses all')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    output_path = HERE / 'outputs' / args.name
    output_path.mkdir(parents=True, exist_ok=True)

    ## data
    x_train, y_train = load_split('train', args.size)
    x_val, y_val = load_split('val', args.size)
    y_train, y_val = y_train.any(axis=1), y_val.any(axis=1)
    if args.num_train:
        keep = np.random.default_rng(args.seed).permutation(len(x_train))[:args.num_train]
        x_train, y_train = x_train[keep], y_train[keep]
    print(f'{len(x_train)} training and {len(x_val)} validation X-rays')

    ## network, loss and optimiser
    net = build_network('small')
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    targets = torch.from_numpy(y_train).float()

    ## train, keeping the epoch that ranks the validation X-rays best
    start = time.time()
    best = 0
    for epoch in range(args.epochs):
        net.train()
        running_loss = 0.0
        for idx in torch.randperm(len(x_train)).split(64):
            optimizer.zero_grad()
            loss = criterion(net(prepare(x_train[idx.numpy()])), targets[idx])
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(idx)
        val_score = rank_score(predict(net, x_val), y_val)
        print(f'epoch {epoch + 1}  loss {running_loss / len(x_train):.3f}  validation AUC {val_score:.3f}  '
              f'({time.time() - start:.0f} seconds)')
        if val_score > best:
            best = val_score
            save_network(net, 'small', args.size, output_path / 'model.pt')

    print(f'Best model saved in {output_path}')
