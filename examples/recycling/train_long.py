# long training runs: trains the whole network, saves after every epoch, and carries on if it was stopped
# start it, stop it with Ctrl+C, and run the same command again to carry on

import argparse
import hashlib
import json
import os
import random
import time

import numpy as np
import torch
import torchvision.transforms.functional as F

from data import CLASSES, DATA_PATH, HERE, load_folder, load_split, open_image, read_code
from network import MEAN, NETWORKS, STD, build_network, final_layer, save_network
from realwaste import load_realwaste
from run_log import log_run


def is_held_out(code):
    # keeps about one in five people for validation, so the model is checked on homes it has not seen
    return int(hashlib.sha256(code.encode()).hexdigest(), 16) % 5 == 0


def load_items(sources, photos, per_class, seed):
    train_items, val_items = [], load_split('val')
    if 'trashnet' in sources:
        train_items += load_split('train')
    if 'realwaste' in sources:
        train_items += load_realwaste()
    if photos:
        for path, label in load_folder(photos):
            (val_items if is_held_out(read_code(path) or path.stem) else train_items).append((path, label))
    if per_class:
        random.Random(seed).shuffle(train_items)
        train_items = [item for c in CLASSES for item in [i for i in train_items if i[1] == c][:per_class]]
    return train_items, val_items


def load_pixels(items, name):
    # opening photos is slow, so keep small copies (256 x 256) of them in one file for the next epoch
    files = [str(path) for path, _ in items]
    key = hashlib.sha256('\n'.join(files).encode()).hexdigest()[:12]
    cache_file = DATA_PATH / f'cache_{name}_{key}.npy'
    if not cache_file.exists():
        part = DATA_PATH / f'cache_{name}_{key}.part.npy'
        pixels = np.lib.format.open_memmap(part, mode='w+', dtype='uint8', shape=(len(files), 256, 256, 3))
        for i, path in enumerate(files):
            if i % 500 == 0:
                print(f'  preparing {name} photos: {i}/{len(files)}')
            pixels[i] = np.array(F.center_crop(F.resize(open_image(path), 256), 256))
        pixels.flush()
        del pixels
        os.replace(part, cache_file)
    labels = torch.tensor([CLASSES.index(label) for _, label in items])
    return np.load(cache_file, mmap_mode='r'), labels


def to_batch(pixels, idx, device, augment):
    images = torch.from_numpy(pixels[np.sort(idx.numpy())]).permute(0, 3, 1, 2)
    if augment:  # a different crop, mirror image and brightness each time
        views = []
        for image in images:
            size = int(torch.randint(160, 257, (1,)))
            top, left = (int(torch.randint(0, 257 - size, (1,))) for _ in range(2))
            image = F.resized_crop(image, top, left, size, size, [224, 224])
            if torch.rand(1) < 0.5:
                image = F.hflip(image)
            views.append(F.adjust_brightness(image, float(torch.empty(1).uniform_(0.6, 1.4))))
        images = torch.stack(views)
    else:
        images = F.center_crop(images, 224)
    return F.normalize(images.to(device).float() / 255, MEAN, STD)


@torch.no_grad()
def accuracy(net, pixels, labels, device):
    net.eval()
    correct = 0
    for idx in torch.arange(len(labels)).split(64):
        correct += (net(to_batch(pixels, idx, device, augment=False)).argmax(1).cpu() == labels[idx]).sum().item()
    return correct / len(labels)


def save_checkpoint(checkpoint, file):
    # write a new file first, so that a crash while saving cannot spoil the old one
    part = file.with_suffix('.part')
    torch.save(checkpoint, part)
    os.replace(part, file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True, help='results are saved in outputs/<name>')
    parser.add_argument('--network', default='mobilenet_v3_small', choices=NETWORKS)
    parser.add_argument('--start', default='pretrained', choices=['pretrained', 'frozen', 'scratch'],
                        help='train all of a pretrained network, only its output layer, or a blank network')
    parser.add_argument('--data', nargs='+', default=['trashnet'], choices=['trashnet', 'realwaste'])
    parser.add_argument('--photos', help='also use a folder of photos named like glass_g07a_012.jpg')
    parser.add_argument('--per-class', type=int, default=0, help='labelled photos per class; 0 uses all')
    parser.add_argument('--epochs', type=int, default=10, help='one epoch is one pass through the training photos')
    parser.add_argument('--planned-hours', type=float, help='your own estimate, kept in the run log')
    parser.add_argument('--max-hours', type=float, default=4, help='stop before going over this budget')
    parser.add_argument('--lr', type=float, help='default: 0.0003 for pretrained, otherwise 0.001')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    args.lr = args.lr or (3e-4 if args.start == 'pretrained' else 1e-3)

    output_path = HERE / 'outputs' / args.name
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_file = output_path / 'checkpoint.pt'
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

    ## data
    train_items, val_items = load_items(args.data, args.photos, args.per_class, args.seed)
    x_train, y_train = load_pixels(train_items, 'train')
    x_val, y_val = load_pixels(val_items, 'val')
    steps_per_epoch = -(-len(y_train) // 32)
    print(f'{len(y_train)} training and {len(y_val)} validation photos, on {device}')

    ## network, loss and optimiser
    torch.manual_seed(args.seed)
    net = build_network(args.network, pretrained=args.start != 'scratch').to(device)
    if args.start == 'frozen':
        net.requires_grad_(False)
        final_layer(net).requires_grad_(True)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=args.lr)
    # start with large steps, and make them smaller towards the end of the plan
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * steps_per_epoch)

    ## carry on from the last save, if there is one
    settings = {k: v for k, v in vars(args).items() if k not in ('max_hours', 'planned_hours')} | {'num_train': len(y_train)}
    first_epoch, best, hours = 0, 0.0, 0.0
    if checkpoint_file.exists():
        saved = torch.load(checkpoint_file, weights_only=True, map_location=device)
        if json.loads(saved['settings']) != settings:
            parser.error(f'"{args.name}" was started with different settings or photos. Choose another --name.')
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
            torch.manual_seed(args.seed * 1000 + epoch)  # a restarted epoch sees the same photos in the same order
            net.train(args.start != 'frozen')
            running_loss = 0.0
            for step, idx in enumerate(torch.randperm(len(y_train)).split(32)):
                idx = idx.sort().values
                if len(idx) == 1:
                    continue  # a single photo is too few for batch normalisation
                optimizer.zero_grad()
                loss = criterion(net(to_batch(x_train, idx, device, augment=True)), y_train[idx].to(device))
                loss.backward()
                optimizer.step()
                scheduler.step()
                running_loss += loss.item() * len(idx)
                if time.time() - report > 60:
                    report = time.time()
                    print(f'  epoch {epoch + 1}: {step + 1}/{steps_per_epoch} batches, '
                          f'{(step + 1) * 32 / (report - start):.0f} photos per second')
            val_acc = accuracy(net, x_val, y_val, device)
            hours += (time.time() - start) / 3600
            if val_acc > best:
                best = val_acc
                save_network(net, args.network, output_path / 'model.pt')
            save_checkpoint({'net': net.state_dict(), 'optimizer': optimizer.state_dict(),
                             'scheduler': scheduler.state_dict(), 'epoch': epoch + 1, 'best': best,
                             'hours': hours, 'settings': json.dumps(settings)}, checkpoint_file)
            left = hours / (epoch + 1) * (args.epochs - epoch - 1)
            print(f'epoch {epoch + 1}/{args.epochs}  loss {running_loss / len(y_train):.3f}  validation accuracy '
                  f'{val_acc:.3f}  used {hours:.2f} hours, about {left:.2f} to go', flush=True)
        else:
            epoch = args.epochs
    except KeyboardInterrupt:
        status = 'stopped'
        print(f'\nStopped. {epoch} epochs are saved. Run the same command again to carry on.')

    if first_epoch < args.epochs:
        log_run(name=args.name, status=status, network=args.network, start=args.start,
                data='+'.join(args.data + (['photos'] if args.photos else [])), photos=len(y_train), epochs=epoch,
                lr=args.lr, seed=args.seed, val_accuracy=best, planned_hours=args.planned_hours, hours=hours)
    if best:
        print(f'Best validation accuracy {best:.3f}. Now run: python evaluate.py --name {args.name}')
