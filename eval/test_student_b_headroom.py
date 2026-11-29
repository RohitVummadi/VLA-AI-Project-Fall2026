import numpy as np
import pytest
from eval.student_b_headroom import evaluate, load_rows, reduction_ci


def fixtures():
    manifest = {c: dict(t0_us='5100000', is_stop_or_deceleration='False',
                         is_turn_or_lane_change='False') for c in ('a', 'b')}
    zero = np.zeros((64, 2))
    gt = {c: [dict(trajectory=zero)] for c in manifest}
    default = {c: [dict(trajectory=zero+2, model='1.5', seed=42)] for c in manifest}
    first = zero.copy()
    first[:, 0] = 1
    second = zero.copy()
    second[-1, 0] = 10
    samples = {c: [dict(trajectory=p, model='1.5', temperature=.8, sample_id=i)
                    for i,p in enumerate((first, second))] for c in manifest}
    return manifest, gt, default, samples


def test_oracle_uses_ade_and_keeps_same_candidate_for_fde():
    records, summary, per_clip = evaluate(*fixtures())
    selected = {r['metric']: r['mean_m'] for r in records
                if r['k'] == 2 and r['method'] == 'oracle' and r['stratum'] == 'all'}
    assert selected['ade_6.4s'] == pytest.approx(10/64)
    assert selected['fde_6.4s'] == 10
    assert selected['ade_1s'] == 0
    assert summary['model'] == '1.5'
    assert per_clip


def test_random_repeats_and_k_one_matches_oracle():
    first = evaluate(*fixtures())[0]
    assert first == evaluate(*fixtures())[0]
    rows = [r for r in first if r['k'] == 1 and r['stratum'] == 'all' and r['metric'] == 'ade_6.4s']
    assert {r['method']:r['mean_m'] for r in rows}['random'] == 1


def test_bootstrap_relative_reduction():
    result = reduction_ci([1, 10, 100], [.5, 5, 50], resamples=100)
    assert result['reduction_percent'] == 50
    np.testing.assert_allclose(result['ci95_percent'], [50, 50])


def test_duplicate_samples_rejected():
    data = fixtures()
    data[3]['a'][1]['sample_id'] = 0
    with pytest.raises(ValueError, match='Sample IDs'):
        evaluate(*data)


def test_outside_dev_rejected(tmp_path):
    path = tmp_path/'bad.jsonl'
    path.write_text('{"clip_id":"test-clip"}\n')
    with pytest.raises(ValueError, match='outside dev'):
        load_rows(path, {'dev': {}}, 'revision')


def test_derived_clip_seed_uses_base_seed_contract():
    data = fixtures()
    for rows in data[2].values():
        rows[0].update(seed=123456, base_seed=42)
    evaluate(*data)


def test_same_oracle_candidate_is_used_at_short_horizons():
    data = fixtures()
    for rows in data[3].values():
        rows[0]['trajectory'] = np.zeros((64, 2))
        rows[0]['trajectory'][10:, 0] = 10
        rows[1]['trajectory'] = np.zeros((64, 2))
        rows[1]['trajectory'][:10, 0] = 1
    records, _, _ = evaluate(*data)
    selected = [r for r in records if r['k'] == 2 and r['stratum'] == 'all'
                and r['method'] == 'oracle' and r['metric'] == 'ade_1s']
    assert selected[0]['mean_m'] == 1
