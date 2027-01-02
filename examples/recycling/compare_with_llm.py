# gives the same photos to your sorter and to a small language model that can see, and compares them
# python compare_with_llm.py --photos data/attack_photos --name my_plan

import argparse
import csv
import random
import time

from data import BINS, CLASSES, HERE, PLACE, load_folder, load_split
from llm import MODEL, ask
from network import load_network, predict


PROMPT = ('What is the main item in this photo? Choose the one word that fits best: '
          + ', '.join(CLASSES) + '. Choose trash if it is none of the others. Answer with that word only.')
COLUMNS = ['file', 'label', 'sorter', 'sorter_seconds', 'llm', 'llm_seconds']


def name_item(path, model):
    text, seconds = ask(PROMPT, photo=path, model=model, max_tokens=10)
    word = text.lower().strip(' ."\'')
    return word if word in CLASSES else 'no valid answer', seconds


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='baseline', help='the name used in training')
    parser.add_argument('--photos', help='folder of photos named like glass_g07a_012.jpg')
    parser.add_argument('--num', type=int, default=20, help='how many photos to use; 0 uses all')
    parser.add_argument('--model', default=MODEL, help='the name of the model in Ollama')
    args = parser.parse_args()

    items = load_folder(args.photos) if args.photos else load_split('test')
    random.Random(0).shuffle(items)
    items = items[:args.num or None]
    net = load_network(HERE / 'outputs' / args.name / 'model.pt')
    ask('Say ready.', model=args.model, max_tokens=5)  # the first answer is slow, because the model is loading

    ## ask both, photo by photo
    rows = []
    for i, (path, label) in enumerate(items):
        start = time.time()
        sorter = CLASSES[predict(net, [path])[0].argmax()]
        sorter_seconds = time.time() - start
        llm, llm_seconds = name_item(path, args.model)
        rows.append(dict(zip(COLUMNS, [str(path), label, sorter, round(sorter_seconds, 3), llm, round(llm_seconds, 2)])))
        print(f'{i + 1:3d}/{len(items)}  true: {label:10s} sorter: {sorter:10s} language model: {llm:10s} '
              f'({llm_seconds:.0f} seconds)', flush=True)

    ## summarise
    print(f'\n{len(rows)} photos, with the bins for: {PLACE}')
    print(f'{"":18s}{"Item accuracy":>15s}{"Bin accuracy":>15s}{"Seconds a photo":>17s}')
    for who, title in [('sorter', 'Your sorter'), ('llm', 'Language model')]:
        item = sum(r[who] == r['label'] for r in rows)
        right_bin = sum(BINS.get(r[who]) == BINS[r['label']] for r in rows)
        seconds = sum(r[f'{who}_seconds'] for r in rows) / len(rows)
        print(f'{title:18s}{f"{item} of {len(rows)}":>15s}{f"{right_bin} of {len(rows)}":>15s}{seconds:17.2f}')
    only_sorter = sum(r['sorter'] == r['label'] != r['llm'] for r in rows)
    only_llm = sum(r['llm'] == r['label'] != r['sorter'] for r in rows)
    print(f'Item right for the sorter only: {only_sorter}. For the language model only: {only_llm}.')

    file = HERE / 'outputs' / args.name / 'compare_with_llm.csv'
    with open(file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Every answer is saved in {file}')
