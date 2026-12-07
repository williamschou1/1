"""Rebuild the Train eligibility index, conversation holdout and yield-head pools."""

import argparse
from collections import defaultdict
import math

from .artifacts import digest, load, save
from .common import ROOT, TRAIN_DATA
from .event_data import event_windows, group_key, make_split, supervision, training_slice
from .online_data import OnlineRows, target_units
from .preflight import build_index

ELIGIBILITY = ROOT / 'reports/training-eligibility.json'
SPLIT = ROOT / 'outputs/v2-selection/split.json'
POOLS = ROOT / 'reports/yield-head-pools.json'


def make_pools():
    import pyarrow.parquet as pq

    dataset = OnlineRows(TRAIN_DATA)
    split = load(SPLIT)
    allowed = set(split['train_indices'])
    held = set(split['held_indices'])
    if dataset.fingerprint != split['dataset'] or allowed & held:
        raise ValueError('Training split has changed or overlaps its holdout')
    pools = defaultdict(list)
    train_groups, held_groups = set(), set()
    index = 0
    for source in dataset.files:
        with pq.ParquetFile(source) as parquet:
            for batch in parquet.iter_batches(batch_size=128, columns=['sample_id', 'language', 'duration', 'messages', 'behavior']):
                for row in batch.to_pylist():
                    current = index
                    index += 1
                    if current in held:
                        held_groups.add(group_key(row))
                    if current not in allowed:
                        continue
                    train_groups.add(group_key(row))
                    windows = list(event_windows(row))
                    sliced, _, offset = training_slice(row, windows, 0)
                    units = supervision(sliced, windows, offset)
                    original = target_units(sliced)
                    cohort = set()
                    for kind, lo, _, message, _ in windows:
                        if kind == 'cut' and lo >= offset:
                            block = max(2, math.ceil(lo - offset + .20))
                            if block <= len(units) and units[block - 1].get('event') == 'cut':
                                cohort.add('cut_has_explicit_eos_supervision')
                        elif kind in ('backchannel', 'background_speech') and lo >= offset:
                            block = max(1, math.ceil(lo - offset + .10))
                            if (block <= len(units) and block < message['end_time'] - offset
                                    and units[block - 1].get('event') == 'continue'
                                    and original[block - 1]['state'] == 'speak' and not original[block - 1]['end_turn']):
                                cohort.add(f'{kind}_has_active_continuation_supervision')
                    if not windows and any(unit['state'] == 'speak' for unit in units):
                        cohort.add('general_no_marked_events')
                    for key in sorted(cohort):
                        pools[f'{row["language"]}/{key}'].append(current)
    if index != len(dataset) or train_groups & held_groups:
        raise ValueError('Incomplete training scan or conversation-group overlap')
    save(POOLS, dict(dataset=dataset.fingerprint, split_sha256=digest(SPLIT), pools=dict(sorted(pools.items()))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('eligibility', 'split', 'pools', 'all'))
    args = parser.parse_args()
    if args.stage in ('eligibility', 'all'):
        build_index(ELIGIBILITY)
    if args.stage in ('split', 'all'):
        make_split(SPLIT)
    if args.stage in ('pools', 'all'):
        make_pools()


if __name__ == '__main__':
    main()
