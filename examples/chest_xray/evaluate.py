# evaluation script: would this model help a radiologist read the urgent X-rays first?

import argparse
import json

import numpy as np

from data import FINDINGS, HERE, load_split
from network import load_network, predict
from train import rank_score


def threshold_for(scores, labels, target):
    # the score that flags at least the target share of X-rays with a finding
    found = np.sort(scores[labels])[::-1]
    return found[int(np.ceil(target * len(found))) - 1]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='baseline', help='the name used in train.py')
    parser.add_argument('--target', type=float, default=0.95, help='sensitivity to aim for: the share of X-rays with a finding that are flagged')
    args = parser.parse_args()
    if not 0 < args.target <= 1:
        parser.error('--target must be above 0 and at most 1')

    output_path = HERE / 'outputs' / args.name
    net, size = load_network(output_path / 'model.pt')

    ## choose the threshold on the validation set, never on the test set
    x_val, y_val = load_split('val', size)
    threshold = threshold_for(predict(net, x_val), y_val.any(axis=1), args.target)

    x_test, findings = load_split('test', size)
    scores, labels = predict(net, x_test), findings.any(axis=1)
    flagged = scores >= threshold
    first = np.argsort(-scores)[:len(scores) // 5]  # the 20% of X-rays that would be read first

    ## 95% confidence interval: resample the X-rays many times, and see how much the AUC moves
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
        'threshold': round(float(threshold), 4),
        'findings_flagged': round(float(flagged[labels].mean()), 4),
        'findings_missed': int((~flagged & labels).sum()),
        'no_finding_set_aside': round(float((~flagged)[~labels].mean()), 4),
        'missed_by_finding': {f: f'{int((~flagged & (findings[:, i] == 1)).sum())}/{int(findings[:, i].sum())}'
                              for i, f in enumerate(FINDINGS)},
    }

    print(f"\n{args.name} on {len(scores)} test X-rays, {labels.sum()} with at least one finding")
    print(f"  AUC {results['auc']:.3f} (95% confidence interval {low:.3f} to {high:.3f})")
    print('    AUC: how often an X-ray with a finding scores above one without. 0.5 is random order, 1.0 is perfect')
    print(f"  Reading the top-scored 20% first reaches "
          f"{results['share_with_a_finding_read_in_first_20_percent']:.0%} of X-rays with a finding "
          f"(random order: 20%)")
    print(f"\n  If we aim to flag {args.target:.0%} of X-rays with a finding:")
    print(f"    decision threshold {threshold:.2f}, chosen on the validation X-rays")
    print(f"    flagged {results['findings_flagged']:.1%} of them (sensitivity), and missed {results['findings_missed']}")
    print(f"    set aside {results['no_finding_set_aside']:.1%} of the X-rays with no finding (specificity)")
    print('\n  Missed, by finding:')
    for f, value in results['missed_by_finding'].items():
        missed, total = map(int, value.split('/'))
        print(f'    {f:14s} {value:>10s}  {missed / max(total, 1):.0%}')

    with open(output_path / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nResults saved in {output_path}')
