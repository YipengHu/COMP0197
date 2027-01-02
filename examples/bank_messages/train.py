# train script: word counts (TF-IDF) and one linear layer

import argparse
import time

import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from data import HERE, load_classes, load_split
from network import WordCounts, predict, save_network
from run_log import log_run


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='baseline', help='results are saved in outputs/<name>')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-2)
    args = parser.parse_args()

    start = time.time()
    torch.manual_seed(args.seed)
    output_path = HERE / 'outputs' / args.name
    output_path.mkdir(parents=True, exist_ok=True)

    ## data
    classes = load_classes()
    train_set, val_set = load_split('train'), load_split('val')
    texts = [text for text, _ in train_set]
    y_train, y_val = (torch.tensor([classes.index(label) for _, label in s]) for s in (train_set, val_set))

    ## network: the vocabulary and the weight of each word come from the training messages only
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(texts)
    net = WordCounts(vectorizer.vocabulary_, vectorizer.idf_, len(classes))
    print(f'{len(texts)} training and {len(val_set)} validation messages, {len(vectorizer.vocabulary_)} words and pairs')

    ## loss and optimiser
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)

    ## train
    for epoch in range(args.epochs):
        net.train()
        running_loss = 0.0
        for idx in torch.randperm(len(texts)).split(128):
            optimizer.zero_grad()
            loss = criterion(net([texts[i] for i in idx]), y_train[idx])
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(idx)
        if epoch % 5 == 4 or epoch == args.epochs - 1:
            val_acc = (predict(net, [text for text, _ in val_set]).argmax(1) == y_val).float().mean().item()
            print(f'epoch {epoch + 1:3d}  loss {running_loss / len(texts):.3f}  validation accuracy {val_acc:.3f}')

    ## save the trained model, and add a line to the run log
    save_network(net, classes, output_path / 'model.pt')
    seconds = time.time() - start
    log_run(name=args.name, status='finished', network='word counts', start='scratch', data='banking77',
            messages=len(texts), epochs=args.epochs, lr=args.lr, seed=args.seed, val_accuracy=val_acc,
            hours=seconds / 3600)
    print(f'Model saved in {output_path} after {seconds:.0f} seconds.')
