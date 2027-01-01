# downloads the BANKING77 messages and holds some of the training messages out for validation
# source: https://github.com/PolyAI-LDN/task-specific-datasets (CC BY 4.0)

import csv
import hashlib
import random
import urllib.request
from collections import Counter
from pathlib import Path


HERE = Path(__file__).parent
DATA_PATH = HERE / 'data'
URL = 'https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/'
FILES = {  # file name: SHA-256
    'train.csv': 'b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b',
    'test.csv': 'd12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d',
}
NONE = 'none'  # the label for a message that fits none of the 77 types

RATIO_VAL = 0.1
SPLIT_SEED = 197  # keep this fixed, so that everyone has the same validation messages


def clean_label(label):
    # a few names in the original files have capitals or a question mark
    return label.strip().lower().strip('?').replace(' ', '_')


def read_messages(file):
    # returns a list of (text, label) pairs from a CSV file
    with open(file, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        column = 'label' if 'label' in (reader.fieldnames or []) else 'category'
        if not {'text', column} <= set(reader.fieldnames or []):
            raise ValueError(f'{file} needs the columns text,label')
        return [(r['text'].strip(), clean_label(r[column] or '')) for r in reader if (r['text'] or '').strip()]


def download():
    DATA_PATH.mkdir(exist_ok=True)
    for name, sha256 in FILES.items():
        file = DATA_PATH / name
        if file.exists():
            continue
        print(f'Downloading {name}...')
        with urllib.request.urlopen(URL + name) as reply:
            content = reply.read()
        if hashlib.sha256(content).hexdigest() != sha256:
            raise RuntimeError('The download is incomplete or has changed. Please run the script again.')
        file.write_bytes(content)


def load_split(split):
    # returns a list of (text, label) pairs for 'train', 'val' or 'test'
    download()
    if split == 'test':
        return read_messages(DATA_PATH / 'test.csv')
    messages = read_messages(DATA_PATH / 'train.csv')
    by_label = {}
    for i, (_, label) in enumerate(messages):
        by_label.setdefault(label, []).append(i)
    rng = random.Random(SPLIT_SEED)
    val = set()
    for label in sorted(by_label):  # the same fraction of every type
        val.update(rng.sample(by_label[label], round(len(by_label[label]) * RATIO_VAL)))
    return [m for i, m in enumerate(messages) if (i in val) == (split == 'val')]


def load_classes():
    return sorted({label for _, label in load_split('test')})


def load_own(file):
    # your own messages, labelled with one of the 77 types or "none"
    messages = read_messages(file)
    wrong = sorted({label for _, label in messages} - set(load_classes()) - {NONE})
    if wrong:
        raise SystemExit(f'These labels are not among the 77 types: {", ".join(wrong)}\n'
                         'Run "python data.py" to list the types. Use "none" if no type fits.')
    return messages


if __name__ == '__main__':
    for split in ['train', 'val', 'test']:
        counts = Counter(label for _, label in load_split(split))
        print(f'{split:5s} {sum(counts.values()):5d} messages, {min(counts.values())} to {max(counts.values())} per type')
    print('\nThe 77 types, each with an example:')
    examples = {label: text for text, label in reversed(load_split('train'))}
    for label in load_classes():
        print(f'  {label:48s} {examples[label][:60]}')
