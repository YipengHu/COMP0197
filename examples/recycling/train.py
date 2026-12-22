# train script: keeps the pretrained network fixed and trains only the final layer

import argparse
import csv
import time
from datetime import datetime

import torch

from data import CLASSES, HERE, load_split
from network import batches, build_network


@torch.no_grad()
def extract_features(net, items):
    # the pretrained part never changes, so each photo goes through it only once
    net.eval()
    features = []
    for i, images in enumerate(batches([path for path, _ in items])):
        features.append(net.avgpool(net.features(images)).flatten(1))
        if i % 10 == 0:
            print(f'  {i * 32}/{len(items)} photos')
    labels = torch.tensor([CLASSES.index(label) for _, label in items])
    return torch.cat(features), labels


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='baseline', help='results are saved in outputs/<name>')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()

    start = time.time()
    torch.manual_seed(args.seed)
    output_path = HERE / 'outputs' / args.name
    output_path.mkdir(parents=True, exist_ok=True)

    ## data and network
    train_items, val_items = load_split('train'), load_split('val')
    net = build_network()
    print('Extracting features...')
    x_train, y_train = extract_features(net, train_items)
    x_val, y_val = extract_features(net, val_items)

    ## loss and optimiser
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.classifier.parameters(), lr=args.lr)

    ## train
    for epoch in range(args.epochs):
        for idx in torch.randperm(len(x_train)).split(32):
            optimizer.zero_grad()
            loss = criterion(net.classifier(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            train_acc = (net.classifier(x_train).argmax(1) == y_train).float().mean().item()
            val_acc = (net.classifier(x_val).argmax(1) == y_val).float().mean().item()
        if epoch % 5 == 4:
            print(f'epoch {epoch + 1:3d}  training accuracy {train_acc:.3f}  validation accuracy {val_acc:.3f}')

    ## save the trained model, and add a line to the run log
    torch.save(net.state_dict(), output_path / 'model.pt')
    seconds = round(time.time() - start)
    log_file = HERE / 'outputs' / 'run_log.csv'
    is_new = not log_file.exists()
    with open(log_file, 'a', newline='') as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(['time', 'name', 'seed', 'epochs', 'lr', 'val_accuracy', 'seconds'])
        writer.writerow([datetime.now().isoformat(timespec='seconds'), args.name, args.seed, args.epochs,
                         args.lr, round(val_acc, 4), seconds])
    print(f'Model saved in {output_path} after {seconds} seconds.')
