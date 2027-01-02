# long training runs: larger images, larger networks or more epochs, within a budget of hours
# start it, stop it with Ctrl+C, and run the same command again to carry on

import argparse
import csv
import json
import os
import time
from datetime import datetime

import numpy as np
import torch

from data import FILES, HERE, load_split
from network import NETWORKS, build_network, pick_device, predict, prepare, save_network
from train import rank_score


def vary(images):
    # shift each X-ray a little. No mirror images: the heart is normally on one side
    size = images.shape[-1]
    margin = size // 16
    padded = torch.nn.functional.pad(images, [margin] * 4, mode='replicate')
    shifts = torch.randint(0, 2 * margin + 1, (len(images), 2)).tolist()
    return torch.stack([image[:, y:y + size, x:x + size] for image, (y, x) in zip(padded, shifts)])


def save_checkpoint(checkpoint, file):
    # write a new file first, so that a crash while saving cannot spoil the old one
    part = file.with_suffix('.part')
    torch.save(checkpoint, part)
    os.replace(part, file)


def log_run(values):
    log_file = HERE / 'outputs' / 'run_log.csv'
    is_new = not log_file.exists()
    with open(log_file, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=values)
        if is_new:
            writer.writeheader()
        writer.writerow(values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True, help='results are saved in outputs/<name>')
    parser.add_argument('--network', default='resnet18', choices=NETWORKS)
    parser.add_argument('--size', type=int, default=64, choices=FILES, help='image size in pixels')
    parser.add_argument('--start', default='pretrained', choices=['pretrained', 'scratch'])
    parser.add_argument('--num-train', type=int, default=0, help='number of training X-rays; 0 uses all')
    parser.add_argument('--epochs', type=int, default=5, help='one epoch is one pass through the training X-rays')
    parser.add_argument('--planned-hours', type=float, help='your own estimate, kept in the run log')
    parser.add_argument('--max-hours', type=float, default=4, help='stop before going over this budget')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.network == 'densenet121' and args.size < 64:
        parser.error('densenet121 needs images of at least 64 pixels')
    if args.network == 'small':
        args.start = 'scratch'  # there is no pretrained version

    output_path = HERE / 'outputs' / args.name
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_file = output_path / 'checkpoint.pt'
    device = pick_device()

    ## data
    x_train, y_train = load_split('train', args.size)
    x_val, y_val = load_split('val', args.size)
    y_train, y_val = y_train.any(axis=1), y_val.any(axis=1)
    keep = np.random.default_rng(args.seed).permutation(len(x_train))[:args.num_train or None]
    targets = torch.from_numpy(y_train).float()
    steps_per_epoch = -(-len(keep) // 64)
    print(f'{len(keep)} training and {len(x_val)} validation X-rays at {args.size} pixels, on {device}')

    ## network, loss and optimiser
    torch.manual_seed(args.seed)
    net = build_network(args.network, pretrained=args.start == 'pretrained').to(device)
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr)
    # start with large steps, and make them smaller towards the end of the plan
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * steps_per_epoch)

    ## carry on from the last save, if there is one
    settings = {k: v for k, v in vars(args).items() if k not in ('max_hours', 'planned_hours')}
    first_epoch, best, hours = 0, 0.0, 0.0
    if checkpoint_file.exists():
        saved = torch.load(checkpoint_file, weights_only=True, map_location=device)
        if json.loads(saved['settings']) != settings:
            parser.error(f'"{args.name}" was started with different settings. Choose another --name.')
        net.load_state_dict(saved['net'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        first_epoch, best, hours = saved['epoch'], saved['best'], saved['hours']
        print(f'Carrying on after epoch {first_epoch} of {args.epochs}, with {hours:.2f} hours used')

    ## train
    status, epoch = 'finished', first_epoch
    try:
        for epoch in range(first_epoch, args.epochs):
            if epoch and hours + hours / epoch > args.max_hours:
                status = 'out of time'
                print(f'Another epoch would go over {args.max_hours} hours, so stopping here.')
                break
            start = report = time.time()
            torch.manual_seed(args.seed * 1000 + epoch)  # a restarted epoch sees the same X-rays in the same order
            net.train()
            running_loss = 0.0
            for step, order in enumerate(torch.randperm(len(keep)).split(64)):
                if len(order) == 1:
                    continue  # a single X-ray is too few for batch normalisation
                idx = np.sort(keep[order.numpy()])
                optimizer.zero_grad()
                loss = criterion(net(vary(prepare(x_train[idx])).to(device)), targets[idx].to(device))
                loss.backward()
                optimizer.step()
                scheduler.step()
                running_loss += loss.item() * len(idx)
                if time.time() - report > 60:
                    report = time.time()
                    print(f'  epoch {epoch + 1}: {step + 1}/{steps_per_epoch} batches, '
                          f'{(step + 1) * 64 / (report - start):.0f} X-rays per second', flush=True)
            val_score = rank_score(predict(net, x_val), y_val)
            hours += (time.time() - start) / 3600
            if val_score > best:
                best = val_score
                save_network(net, args.network, args.size, output_path / 'model.pt')
            save_checkpoint({'net': net.state_dict(), 'optimizer': optimizer.state_dict(),
                             'scheduler': scheduler.state_dict(), 'epoch': epoch + 1, 'best': best,
                             'hours': hours, 'settings': json.dumps(settings)}, checkpoint_file)
            left = hours / (epoch + 1) * (args.epochs - epoch - 1)
            print(f'epoch {epoch + 1}/{args.epochs}  loss {running_loss / len(keep):.3f}  validation AUC '
                  f'{val_score:.3f}  used {hours:.2f} hours, about {left:.2f} to go', flush=True)
        else:
            epoch = args.epochs
    except KeyboardInterrupt:
        status = 'stopped'
        print(f'\nStopped. {epoch} epochs are saved. Run the same command again to carry on.')

    if first_epoch < args.epochs:
        log_run({'time': datetime.now().isoformat(timespec='seconds'), 'name': args.name, 'status': status,
                 'network': args.network, 'size': args.size, 'start': args.start, 'xrays': len(keep),
                 'epochs': epoch, 'lr': args.lr, 'seed': args.seed, 'val_auc': round(best, 4),
                 'planned_hours': args.planned_hours, 'hours': round(hours, 3)})
    if best:
        print(f'Best validation AUC {best:.3f}. Now run: python evaluate.py --name {args.name}')
