"""Compare Week 5 failure signals with paired clip-level bootstrap intervals."""
import argparse
import json
from pathlib import Path

import numpy as np

from eval.confidence import load_failure_threshold


def summarize(failed, risk):
    order = np.argsort(risk, kind='stable')
    groups = np.flatnonzero(np.r_[risk[order][1:] != risk[order][:-1], True])
    coverage = (groups + 1) / len(failed)
    selective_risk = np.cumsum(failed[order])[groups] / (groups + 1)
    area = float(np.diff(np.r_[0, coverage]) @ selective_risk)
    if np.all(failed) or not np.any(failed):
        auc = None
    else:
        comparisons = risk[failed, None] - risk[~failed]
        auc = float(((comparisons > 0) + 0.5 * (comparisons == 0)).mean())
    return auc, area, coverage, selective_risk


def compare(failed, signals, draws=1000):
    boot = np.random.default_rng(42).integers(len(failed), size=(draws, len(failed)))
    result = {}
    for name, risk in signals.items():
        if risk.shape != failed.shape or not np.isfinite(risk).all():
            raise ValueError(f'Misaligned or invalid confidence signal: {name}')
        auc, area, coverage, selective_risk = summarize(failed, risk)
        trials = [summarize(failed[indices], risk[indices])[:2] for indices in boot]
        result[name] = dict(
            auroc=auc, aurc=area,
            auroc_95ci=interval([value for value, _ in trials if value is not None]),
            aurc_95ci=interval([value for _, value in trials]),
            coverage=coverage.tolist(), risk=selective_risk.tolist())
    return result


def interval(values):
    return np.quantile(values, [.025, .975]).tolist() if values else None


def fit_combined(train, labels):
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale == 0] = 1
    design = np.column_stack((np.ones(len(train)), (train - mean) / scale))
    weights = np.zeros(design.shape[1])
    penalty = np.diag([0, 0.001, 0.001])
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(design @ weights, -30, 30)))
        gradient = design.T @ (p - labels) / len(train) + penalty @ weights
        hessian = (design.T * (p * (1 - p))) @ design / len(train) + penalty
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=weights.tolist())


def apply_combined(fit, features):
    mean, scale, weights = (np.asarray(fit[key]) for key in ('mean', 'scale', 'weights'))
    return weights[0] + ((features - mean) / scale) @ weights[1:]


def combined_risk(train, labels, heldout):
    return apply_combined(fit_combined(train, labels), heldout)


def failure_signals(rows, variant, threshold):
    raw = [row['confidence_signals'] for row in rows]
    failed = np.array([row['metrics'][variant]['ade_6.4s'] > threshold for row in rows])
    signals = {
        'cors_q': -np.array([row['cors_q'] for row in raw]),
        'trajectory_spread': np.array([row['trajectory_spread'] for row in raw]),
        'selected_distance': np.array([row['selected_distance'][variant] for row in raw]),
        'mean_agreement': -np.array([row['mean_agreement'] for row in raw])
    }
    return failed, signals


def analyze(rows, variants, threshold):
    split = np.random.default_rng(42).permutation(len(rows))
    train, heldout = np.array_split(split, 2)
    result = {}
    for variant in variants:
        failed, signals = failure_signals(rows, variant, threshold)
        heldout_scores = {name: values[heldout] for name, values in signals.items()}
        if len(np.unique(failed[train])) == 2:
            features = np.column_stack((signals['trajectory_spread'], signals['mean_agreement']))
            heldout_scores['combined_logistic'] = combined_risk(features[train], failed[train], features[heldout])
        result[variant] = dict(
            failures=int(failed.sum()), heldout_failures=int(failed[heldout].sum()),
            full_dev=compare(failed, signals),
            heldout=compare(failed[heldout], heldout_scores))
    return dict(clips=len(rows), failure_threshold_m=threshold,
                train_clip_ids=[rows[index]['clip_id'] for index in train],
                heldout_clip_ids=[rows[index]['clip_id'] for index in heldout], variants=result,
                method='Ties enter together in the risk-coverage curve. CoRS q is V2 group confidence for every selector. Held-out intervals condition on the fit.')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('evaluation', type=Path)
    cli.add_argument('--best-variant', required=True, choices=('V2', 'V3', 'V3b', 'V4', 'V5'))
    cli.add_argument('--output', required=True, type=Path)
    cli.add_argument('--figure', required=True, type=Path)
    args = cli.parse_args()
    if args.output.exists() or args.figure.exists():
        raise FileExistsError('Choose new result and figure paths')
    source = json.loads(args.evaluation.read_text())
    variants = tuple(dict.fromkeys(('V0', 'V2', args.best_variant)))
    result = analyze(source['per_clip'], variants, load_failure_threshold())
    result['evaluation_source_sha256'] = source['source_sha256']
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, len(variants), figsize=(4.2 * len(variants), 3.8), sharey=True)
    peak = max(max(signal['risk']) for variant in variants
               for signal in result['variants'][variant]['heldout'].values())
    labels = {'cors_q': 'CoRS confidence', 'trajectory_spread': 'Trajectory spread',
              'selected_distance': 'Selected distance', 'mean_agreement': 'Mean agreement',
              'combined_logistic': 'Spread + agreement'}
    for axis, variant in zip(axes, variants):
        for name, signal in result['variants'][variant]['heldout'].items():
            axis.step([0, *signal['coverage']], [signal['risk'][0], *signal['risk']],
                      where='pre', label=labels[name])
        axis.set(title=variant, xlabel='Coverage', xlim=(0, 1), ylim=(0, min(1, max(.1, peak * 1.12))))
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel('Failure rate among retained clips')
    handles, legend_labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='lower center', ncols=len(labels), fontsize=9)
    fig.suptitle('Failure prediction on the held-out half of dev')
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.savefig(args.figure, dpi=160)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
