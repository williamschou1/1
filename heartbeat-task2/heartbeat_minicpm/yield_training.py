"""Train and calibrate a streaming interruption head on the reserved Task2 Train split."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from .artifacts import digest, load, save
from .backend import vector
from .common import MODEL, ROOT, TRAIN_DATA, load_model
from .event_data import group_key, read_row
from .event_training import build_sequence, reference_embeddings
from .online_data import OnlineRows
from .prepare_train import POOLS, SPLIT
from .training import attach_adapter

OUTPUT = ROOT/'outputs/yield-head'
WIDTH = 16


def freeze(adapter, for_capture=True):
    split_file = SPLIT
    pools = load(POOLS)
    split = load(split_file)
    dataset = OnlineRows(TRAIN_DATA)
    if pools['split_sha256'] != digest(split_file) or dataset.fingerprint != split['dataset']:
        raise ValueError('Task2 Train split or pool report changed')
    eligible = set(split['train_indices'])
    excluded = set(split['held_indices'])
    chosen = []
    used = set()
    rng = random.Random(56021)
    for lane, pool in sorted(pools['pools'].items()):
        if 'talking_to_other' in lane:
            continue
        candidates = sorted((set(pool) & eligible) - excluded - used)
        indices = rng.sample(candidates, WIDTH)
        used.update(indices)
        chosen.extend(dict(index=index, lane=lane) for index in indices)
    rng.shuffle(chosen)
    plan = dict(dataset=dataset.fingerprint, split_sha256=digest(split_file), adapter_sha256=digest(
        adapter/'adapter_model.safetensors'), examples=chosen, heldout_excluded=len(excluded),
        code={str(path.relative_to(ROOT)): digest(path) for path in (
            Path(__file__), ROOT/'heartbeat_minicpm/event_training.py', ROOT/'heartbeat_minicpm/event_data.py',
            ROOT/'heartbeat_minicpm/online_data.py')})
    plan_path = OUTPUT/'training-plan.json'
    if plan_path.exists():
        recorded = load(plan_path)
        if not for_capture:
            # Calibration can change without invalidating already identified
            # features. Preserve the original extraction source fingerprint.
            source_key = str(Path(__file__).relative_to(ROOT))
            plan['code'][source_key] = recorded['code'][source_key]
        if recorded != plan:
            raise ValueError('Cached head experiment uses a different configuration')
    else:
        save(plan_path, plan)
    return dataset, chosen


def capture(adapter, shard, shards):
    import torch

    dataset, examples = freeze(adapter)
    selected = examples[shard::shards]
    model, tokenizer = load_model(MODEL)
    attach_adapter(model, adapter)
    model.eval().requires_grad_(False)
    reference = reference_embeddings(model, tokenizer)
    for number, case in enumerate(selected, 1):
        index = case['index']
        destination = OUTPUT/'features'/f'{index:06d}.pt'
        if destination.exists():
            continue
        row = read_row(dataset, index)
        selected_positions, targets = [], []
        previous = None

        def observe(unit, position):
            nonlocal previous
            if previous and previous['state'] == 'speak' and not previous['end_turn']:
                event = unit.get('event')
                label = ('yield' if event == 'cut' else 'keep_talking' if event == 'continue'
                         else 'ordinary_end' if unit['end_turn'] else 'other_active')
                selected_positions.append(position)
                targets.append(label)
            previous = unit

        with torch.inference_mode():
            embeddings, *_ = build_sequence(
                model, tokenizer, row, reference, 0, 8192, cut_delay=.20, observe_unit=observe)
            hidden = model.llm.model(inputs_embeds=embeddings, use_cache=False, return_dict=True).last_hidden_state
            features = vector(hidden[0, selected_positions]).cpu()
        group = group_key(row)
        selection = int(hashlib.sha256(str(group).encode()).hexdigest()[:8], 16) % 5
        payload = dict(features=features, labels=targets, partition='calibration' if selection == 0 else 'fit',
                       language=row['language'], sample_id=row['sample_id'], group=str(group), **case)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix('.tmp')
        torch.save(payload, temporary)
        temporary.replace(destination)
        print(json.dumps(dict(shard=shard, done=number, total=len(selected), index=index,
                              lane=case['lane'], partition=payload['partition'], labels=Counter(targets))), flush=True)


def train(adapter):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    _, examples = freeze(adapter, for_capture=False)
    rows = [torch.load(OUTPUT/'features'/f'{c["index"]:06d}.pt', weights_only=True) for c in examples]
    if {r['group'] for r in rows if r['partition']=='fit'} & {r['group'] for r in rows if r['partition']=='calibration'}:
        raise ValueError('Conversation overlap across head fit/calibration')

    def collect(partition):
        items = [r for r in rows if r['partition'] == partition]
        return torch.cat([r['features'] for r in items]), [y for r in items for y in r['labels']]

    fit_x, fit_y = collect('fit')
    cal_x, cal_y = collect('calibration')
    for labels in (fit_y, cal_y):
        if 'yield' not in labels or 'ordinary_end' not in labels or 'keep_talking' not in labels:
            raise ValueError(f'Insufficient labeled contrasts: {Counter(labels)}')
    binary_fit = [int(y == 'yield') for y in fit_y]
    binary_cal = [int(y == 'yield') for y in cal_y]
    head = LogisticRegression(C=.025, class_weight='balanced', max_iter=500, random_state=17)
    head.fit(fit_x.numpy(), binary_fit)
    logits = head.decision_function(cal_x.numpy())
    # Calibration preserves ordinary sentence endings and continuation events.
    threshold = max(float(v) for v, y in zip(logits, cal_y) if y in ('ordinary_end', 'keep_talking')) + 1e-4
    cal_counts = {label: dict(n=cal_y.count(label), fired=sum(1 for p, y in zip(logits, cal_y)
                                                           if y == label and p >= threshold))
                  for label in sorted(set(cal_y))}
    checkpoint = OUTPUT/'yield-head.pt'
    torch.save(dict(weight=torch.tensor(head.coef_[0], dtype=torch.float32),
                    bias=float(head.intercept_[0]), threshold=threshold,
                    adapter_sha256=digest(adapter/'adapter_model.safetensors')), checkpoint)
    receipt = dict(source_rows=len(rows), rows_fit=sum(r['partition']=='fit' for r in rows),
                   fit_counts=Counter(fit_y), calibration_counts=cal_counts,
                   calibration_auc=roc_auc_score(binary_cal, logits), threshold=threshold,
                   head_sha256=digest(checkpoint), calibration_code_sha256=digest(Path(__file__)))
    save(OUTPUT/'calibration.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'capture', 'train'))
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    if args.stage == 'prepare':
        _, cases = freeze(args.adapter)
        print(json.dumps(dict(planned=len(cases), lane_counts=Counter(r['lane'] for r in cases))))
    elif args.stage == 'capture':
        if not 0 <= args.shard < args.shards:
            parser.error('Invalid shard index')
        capture(args.adapter, args.shard, args.shards)
    else:
        train(args.adapter)


if __name__ == '__main__':
    main()
