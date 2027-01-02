# evaluation script: tests a trained model on the BANKING77 test messages, or on your own messages

import argparse
import csv
import json
from collections import Counter

import numpy as np

from data import HERE, NONE, load_own, load_split
from network import load_network, predict


NOT_SURE = 'not sure'


def interval(correct, repeats=2000):
    # 95% confidence interval: resample the messages many times, and see how much the accuracy moves
    rng = np.random.default_rng(0)
    scores = [rng.choice(correct, len(correct)).mean() for _ in range(repeats)]
    return [round(float(v), 4) for v in np.percentile(scores, [2.5, 97.5])]


def macro_f1(labels, predicted):
    # F1 balances the messages of a type that are missed and those wrongly added. Macro: the mean over types
    scores = []
    for c in sorted(set(labels)):
        right = sum(a == b == c for a, b in zip(labels, predicted))
        scores.append(2 * right / (labels.count(c) + predicted.count(c)))
    return sum(scores) / len(scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='baseline', help='the name used in training')
    parser.add_argument('--messages', help='a CSV file of your own messages, with the columns text,label')
    parser.add_argument('--unsure-below', type=float, default=0.0,
                        help='say "not sure" when the largest probability is below this, e.g. 0.5')
    args = parser.parse_args()

    messages = load_own(args.messages) if args.messages else load_split('test')
    test_set = 'own_messages' if args.messages else 'banking77_test'
    output_path = HERE / 'outputs' / args.name

    ## predict
    net, classes = load_network(output_path / 'model.pt')
    probs = predict(net, [text for text, _ in messages]).numpy()
    rows = [{'text': text, 'label': label, 'predicted': classes[p.argmax()], 'probability': round(float(p.max()), 4)}
            for (text, label), p in zip(messages, probs)]
    for r in rows:
        r['answer'] = r['predicted'] if r['probability'] >= args.unsure_below else NOT_SURE

    ## summarise. Messages that fit no type are counted apart, because "not sure" is the right answer to them
    known = [r for r in rows if r['label'] != NONE]
    unknown = [r for r in rows if r['label'] == NONE]
    answered = [r for r in known if r['answer'] != NOT_SURE]
    labels, predicted = [r['label'] for r in known], [r['predicted'] for r in known]
    results = {'name': args.name, 'test_set': test_set, 'messages': len(known), 'unsure_below': args.unsure_below}
    print(f'\n{args.name} on {test_set} ({len(known)} messages of {len(set(labels))} types)')
    if known:
        correct = np.array([a == b for a, b in zip(labels, predicted)])
        low, high = interval(correct)
        results |= {'accuracy': round(float(correct.mean()), 4), 'accuracy_95_interval': [low, high],
                    'macro_f1': round(macro_f1(labels, predicted), 4)}
        print(f'  Accuracy  {correct.mean():.1%}  (95% confidence interval {low:.1%} to {high:.1%}: '
              'the likely range with other messages)')
        print(f'  Macro-F1  {results["macro_f1"]:.3f}  (every type counts the same, however rare)')

        ## the weakest types, and the pairs that are confused most
        per_type = {c: (sum(r['predicted'] == c for r in known if r['label'] == c), labels.count(c)) for c in set(labels)}
        worst = sorted(per_type, key=lambda c: (per_type[c][0] / per_type[c][1], c))[:5]
        pairs = Counter((a, b) for a, b in zip(labels, predicted) if a != b).most_common(5)
        results['found_per_type'] = {c: f'{right}/{total}' for c, (right, total) in sorted(per_type.items())}
        results['most_confused'] = [[a, b, n] for (a, b), n in pairs]
        print('\n  Types with the lowest accuracy:')
        for c in worst:
            print(f'    {c:46s} {per_type[c][0]} of {per_type[c][1]}')
        print('\n  Most confused pairs (true type, predicted type):')
        for (a, b), n in pairs:
            print(f'    {n:3d} x  {a}, {b}')

    ## what a decision threshold would do
    print('\n  If the model says "not sure" below a threshold on its largest probability:')
    print('    threshold   answered   accuracy on these   wrong answers' + ('   fits no type: rejected' if unknown else ''))
    for threshold in sorted({0.0, 0.3, 0.5, 0.7, args.unsure_below}):
        kept = [r for r in known if r['probability'] >= threshold]
        wrong = sum(r['predicted'] != r['label'] for r in kept)
        line = f'    {threshold:9.2f}   {len(kept) / max(len(known), 1):8.0%}   '
        line += f'{1 - wrong / len(kept):17.1%}   {wrong:13d}' if kept else f'{"-":>17s}   {0:13d}'
        if unknown:
            line += f'   {sum(r["probability"] < threshold for r in unknown):10d} of {len(unknown)}'
        print(line)
    if args.unsure_below:
        results |= {'answered': len(answered), 'wrong_answers': sum(r['answer'] != r['label'] for r in answered)}
    if unknown:
        results |= {'fits_no_type': len(unknown), 'fits_no_type_rejected': sum(r['answer'] == NOT_SURE for r in unknown)}

    with open(output_path / f'results_{test_set}.json', 'w') as f:
        json.dump(results, f, indent=2)
    with open(output_path / f'predictions_{test_set}.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['text', 'label', 'predicted', 'probability', 'answer'])
        writer.writeheader()
        writer.writerows(rows)
    # the most confident mistakes come first: a wrong label, two types that overlap, or a hard message?
    mistakes = sorted((r for r in known if r['label'] != r['predicted']), key=lambda r: -r['probability'])
    with open(output_path / f'mistakes_{test_set}.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['text', 'label', 'predicted', 'probability', 'answer'])
        writer.writeheader()
        writer.writerows(mistakes)
    print(f'\nResults, predictions and mistakes saved in {output_path}')
