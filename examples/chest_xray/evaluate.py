# evaluation script: would this model help a radiologist read the urgent X-rays first?

import argparse
import json

import numpy as np
import torch

from data import FINDINGS, HERE, load_split
from network import Net, predict
from train import rank_score


def threshold_for(scores, labels, target):
    # the score that flags at least the target share of X-rays with a finding
    found = np.sort(scores[labels])[::-1]
    return found[int(np.ceil(target * len(found))) - 1]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='baseline', help='the name used in train.py')
    parser.add_argument('--target', type=float, default=0.95, help='share of findings we want to flag')
    args = parser.parse_args()
    if not 0 < args.target <= 1:
        parser.error('--target must be above 0 and at most 1')

    output_path = HERE / 'outputs' / args.name
    saved = torch.load(output_path / 'model.pt', weights_only=True)
    net = Net()
    net.load_state_dict(saved['net'])

    ## choose the threshold on the validation set, never on the test set
    x_val, y_val = load_split('val', saved['size'])
    threshold = threshold_for(predict(net, x_val), y_val.any(axis=1), args.target)

    x_test, findings = load_split('test', saved['size'])
    scores, labels = predict(net, x_test), findings.any(axis=1)
    flagged = scores >= threshold
    first = np.argsort(-scores)[:len(scores) // 5]  # the 20% of X-rays that would be read first

    ## how much could the score change with different X-rays? resample them and see
    rng = np.random.default_rng(0)
    samples = [rng.integers(len(scores), size=len(scores)) for _ in range(200)]
    low, high = np.percentile([rank_score(scores[s], labels[s]) for s in samples], [2.5, 97.5])

    results = {
        'name': args.name,
        'xrays': len(scores),
        'with_a_finding': int(labels.sum()),
        'auc': round(rank_score(scores, labels), 4),
        'auc_95_interval': [round(float(low), 4), round(float(high), 4)],
        'share_with_a_finding_read_in_first_20_percent': round(float(labels[first].sum() / labels.sum()), 4),
        'target': args.target,
        'findings_flagged': round(float(flagged[labels].mean()), 4),
        'findings_missed': int((~flagged & labels).sum()),
        'clear_xrays_set_aside': round(float((~flagged)[~labels].mean()), 4),
        'missed_by_finding': {f: f'{int((~flagged & (findings[:, i] == 1)).sum())}/{int(findings[:, i].sum())}'
                              for i, f in enumerate(FINDINGS)},
    }

    print(f"\n{args.name} on {len(scores)} test X-rays, {labels.sum()} with at least one finding")
    print(f"  AUC {results['auc']:.3f} (95% interval {low:.3f} to {high:.3f})")
    print(f"  Reading the top-scored 20% first reaches "
          f"{results['share_with_a_finding_read_in_first_20_percent']:.0%} of X-rays with a finding "
          f"(random order: 20%)")
    print(f"\n  If we aim to flag {args.target:.0%} of X-rays with a finding:")
    print(f"    flagged {results['findings_flagged']:.1%} of them, and missed {results['findings_missed']}")
    print(f"    safely set aside {results['clear_xrays_set_aside']:.1%} of the clear X-rays")
    print('\n  Missed, by finding:')
    for f, value in results['missed_by_finding'].items():
        missed, total = map(int, value.split('/'))
        print(f'    {f:14s} {value:>10s}  {missed / max(total, 1):.0%}')

    with open(output_path / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nResults saved in {output_path}')
