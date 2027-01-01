# long training runs: fine-tunes a pretrained Transformer, saves as it goes, and carries on if it was stopped
# start it, stop it with Ctrl+C, and run the same command again to carry on

import argparse
import json
import os
import random
import time

import torch

from data import HERE, load_classes, load_split
from network import PRETRAINED, Transformer, predict, save_network
from run_log import log_run


def make_batches(texts, batch_size):
    # a random order, with messages of similar length together, because short batches are quicker
    order = torch.randperm(len(texts)).tolist()
    batches = []
    for i in range(0, len(order), batch_size * 20):
        group = sorted(order[i:i + batch_size * 20], key=lambda j: len(texts[j]))
        batches += [group[j:j + batch_size] for j in range(0, len(group), batch_size)]
    return [batches[i] for i in torch.randperm(len(batches)).tolist()]


def save_checkpoint(checkpoint, file):
    # write a new file first, so that a crash while saving cannot spoil the old one
    part = file.with_suffix('.part')
    torch.save(checkpoint, part)
    os.replace(part, file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True, help='results are saved in outputs/<name>')
    parser.add_argument('--start', default='pretrained', choices=['pretrained', 'frozen'],
                        help='train all of the pretrained network, or only its output layer')
    parser.add_argument('--network', default=PRETRAINED, help='a model on Hugging Face, or a folder on this laptop')
    parser.add_argument('--per-class', type=int, default=0, help='training messages per type; 0 uses all')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--planned-hours', type=float, help='your own estimate, kept in the run log')
    parser.add_argument('--max-hours', type=float, default=4, help='stop before going over this budget')
    parser.add_argument('--lr', type=float, default=1e-4, help='the output layer uses 20 times this rate')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    output_path = HERE / 'outputs' / args.name
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_file = output_path / 'checkpoint.pt'
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

    ## data
    classes = load_classes()
    train_set, val_set = load_split('train'), load_split('val')
    if args.per_class:
        random.Random(args.seed).shuffle(train_set)
        train_set = [m for c in classes for m in [n for n in train_set if n[1] == c][:args.per_class]]
    texts = [text for text, _ in train_set]
    y_train, y_val = (torch.tensor([classes.index(label) for _, label in s]) for s in (train_set, val_set))
    steps_per_epoch = -(-len(texts) // 32)
    print(f'{len(texts)} training and {len(val_set)} validation messages, on {device}')

    ## network, loss and optimiser
    torch.manual_seed(args.seed)
    net = Transformer(len(classes), args.network).to(device)
    if args.start == 'frozen':
        net.body.requires_grad_(False)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW([
        {'params': [p for p in net.body.parameters() if p.requires_grad], 'lr': args.lr},
        {'params': net.classifier.parameters(), 'lr': 20 * args.lr},
    ], weight_decay=0.01)
    # small steps for the first 40 batches, then large steps that shrink to zero by the end of the plan
    num_steps = args.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1, (step + 1) / 40) * max(0, 1 - step / num_steps))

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
            torch.manual_seed(args.seed * 1000 + epoch)  # a restarted epoch sees the messages in the same order
            net.train()
            running_loss = 0.0
            for step, idx in enumerate(make_batches(texts, 32)):
                optimizer.zero_grad()
                loss = criterion(net([texts[i] for i in idx]), y_train[idx].to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                running_loss += loss.item() * len(idx)
                if time.time() - report > 60:
                    report = time.time()
                    print(f'  epoch {epoch + 1}: {step + 1}/{steps_per_epoch} batches, '
                          f'{(step + 1) * 32 / (report - start):.0f} messages per second', flush=True)
            val_acc = (predict(net, [text for text, _ in val_set]).argmax(1) == y_val).float().mean().item()
            hours += (time.time() - start) / 3600
            if val_acc > best:
                best = val_acc
                save_network(net, classes, output_path / 'model.pt', args.network)
            save_checkpoint({'net': net.state_dict(), 'optimizer': optimizer.state_dict(),
                             'scheduler': scheduler.state_dict(), 'epoch': epoch + 1, 'best': best,
                             'hours': hours, 'settings': json.dumps(settings)}, checkpoint_file)
            left = hours / (epoch + 1) * (args.epochs - epoch - 1)
            print(f'epoch {epoch + 1}/{args.epochs}  loss {running_loss / len(texts):.3f}  validation accuracy '
                  f'{val_acc:.3f}  used {hours:.2f} hours, about {left:.2f} to go', flush=True)
        else:
            epoch = args.epochs
    except KeyboardInterrupt:
        status = 'stopped'
        print(f'\nStopped. {epoch} epochs are saved. Run the same command again to carry on.')

    if first_epoch < args.epochs:
        log_run(name=args.name, status=status, network=args.network, start=args.start, data='banking77',
                messages=len(texts), epochs=epoch, lr=args.lr, seed=args.seed, val_accuracy=best,
                planned_hours=args.planned_hours, hours=hours)
    if best:
        print(f'Best validation accuracy {best:.3f}. Now run: python evaluate.py --name {args.name}')
