"""Prepare, replay, align and export HEARTBEAT Task2 Dev results locally."""

import argparse
from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

from .alignment import restore
from .artifacts import digest, load, save
from .clock import dynamic_delivery, playback_evidence, prediction, reference_timing
from .common import MODEL, ROOT, json_lines
from .metrics import doc_point, evidence, overlaps

UPSTREAM = ROOT / 'third_party/heartbeat_eval'
SUBSETS = ('static', 'dynamic')


def manifest(root, subset):
    return root / subset / 'data' / f'{subset}.jsonl'


def rows(root, subset):
    result = list(json_lines(manifest(root, subset)))
    ids = [row['sample_id'] for row in result]
    if (not ids or len(ids) != len(set(ids)) or any(row['subset'] != subset for row in result)
            or any(not sid or Path(sid).name != sid or sid in {'.', '..'} for sid in ids)):
        raise ValueError(f'Invalid manifest at {manifest(root, subset)}')
    return result


def prepare(args):
    sys.path.insert(0, str(UPSTREAM))
    from eval.prepare import prepare as materialize

    for subset in args.subset:
        path = manifest(args.output, subset)
        if path.exists():
            raise FileExistsError(f'Choose a fresh output directory for {path}')
        source = args.dev_root / subset
        print(materialize(source, path.parent, subset, args.limit))


def replay(args):
    from .backend import Backend, load_yield_head
    from .replay import run

    load_yield_head(args.head, args.adapter)
    os.environ['HEARTBEAT_END_PROTOCOL'] = 'legacy'
    for subset in args.subset:
        cases = rows(args.output, subset)
        root = args.output / subset
        config = dict(model=str(MODEL), adapter=digest(args.adapter / 'adapter_model.safetensors'),
                      head=digest(args.head), manifest=digest(manifest(args.output, subset)),
                      replay_code=digest(Path(__file__).with_name('replay.py')),
                      backend_code=digest(Path(__file__).with_name('backend.py')))
        with (root / '.replay.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            identity = root / 'replay-config.json'
            if identity.exists() and load(identity) != config:
                raise ValueError(f'Replay settings changed at {root}; choose a fresh output directory')
            if not identity.exists():
                save(identity, config)
            model = None
            for index, row in enumerate(cases, 1):
                folder = root / 'runs/minicpm' / row['sample_id']
                receipt = folder / 'run.json'
                if receipt.exists() and not load(receipt)['error']:
                    continue
                if model is None:
                    model = Backend(args.adapter, args.head)
                run(row, model, 'minicpm', root)
                if index % 10 == 0 or index in (1, len(cases)):
                    print(f'{subset}: {index}/{len(cases)}', flush=True)
            del model
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()


def align(args):
    search_path = os.pathsep.join([str(ROOT), str(UPSTREAM)])
    for subset in args.subset:
        root = args.output / subset
        rows(args.output, subset)
        env = dict(os.environ, PYTHONPATH=search_path, HEARTBEAT_EVAL_ROOT=str(root), HEARTBEAT_MODEL='minicpm',
                   HEARTBEAT_ASR_MODEL=str(args.asr_model), HEARTBEAT_ALIGNER=str(args.aligner),
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        subprocess.run([str(args.asr_python), '-m', 'eval.asr', '--subset', subset], cwd=UPSTREAM, env=env, check=True)
        subprocess.run([str(args.asr_python), '-m', 'heartbeat_minicpm.realign', '--replay', str(root)],
                       cwd=UPSTREAM, env=env, check=True)


def read_record(root, row):
    subset = row['subset']
    sid = row['sample_id']
    folder = root / subset / 'runs/minicpm' / sid
    run, acoustic = (load(folder / name) for name in ('run.json', 'acoustic.json'))
    if run['sample_id'] != sid or run['error'] or acoustic['status'] != 'complete':
        raise ValueError(f'Incomplete or mismatched receipt at {folder}')
    retry = root / subset / 'realignment' / sid / 'acoustic.json'
    if retry.exists():
        revised = load(retry)
        if revised['audio_sha256'] != acoustic['audio_sha256']:
            raise ValueError(f'Alignment is for a different waveform: {sid}')
        acoustic = restore(run, acoustic, revised)
    return run, acoustic


def score_record(run, acoustic):
    subset = run['row']['subset']
    words, gaps = playback_evidence(run, *evidence(run, acoustic))
    end, pause, marker = reference_timing(run)
    if subset == 'dynamic':
        marker = dynamic_delivery(run, 'playback')
    empty = not run['play_segments']
    result = dict(subset=subset, type=run['type'], empty=empty, alignment_pending=bool(gaps or (not words and not empty)),
                  document_reference=doc_point(run['type'], words, gaps, end, pause, marker, empty))
    if run['type'] == 'cut':
        if subset == 'static':
            _, _, marker = reference_timing(run, 'packet')
        elif marker is not None:
            by_turn = defaultdict(list)
            for word in words:
                by_turn[word['turn_id']].append(word)
            active = {tid for tid, xs in by_turn.items()
                      if min(w['start_s'] for w in xs) < marker < max(w['end_s'] for w in xs)}
            relevant = []
            for turn in acoustic['turns']:
                _, spans = playback_evidence(run, *evidence(run, dict(turns=[turn])))
                relevant.extend(gap for gap in spans if turn['turn_id'] in active or
                                overlaps([gap], marker - 1e-9, marker + 1e-9))
            gaps = relevant
        result['actual_delivery_cut'] = doc_point('cut', words, gaps, 0, None, marker, empty)
    return result


def counts(points):
    return dict(total=len(points), passed=sum(p['behavior'] is True for p in points),
                failed=sum(p['behavior'] is False for p in points), pending=sum(p['behavior'] is None for p in points))


def describe(points, field):
    values = [p[field] for p in points if p[field] is not None]
    return dict(n=len(values), mean_s=mean(values) if values else None, median_s=median(values) if values else None)


def summarize(points):
    by_subset = {}
    for subset in SUBSETS:
        selected = [p for p in points if p['subset'] == subset]
        if not selected:
            continue
        cuts = [r['actual_delivery_cut'] for r in selected if r['type'] == 'cut']
        by_subset[subset] = dict(samples=len(selected), empty=sum(p['empty'] for p in selected),
            response_1s=counts([p['document_reference'] for p in selected if p['type'] == 'response_start']),
            pause=counts([p['document_reference'] for p in selected if p['type'] == 'pause']),
            cut_actual_delivery=counts(cuts),
            response_latency_s=describe([p['document_reference'] for p in selected], 'response_latency_s'),
            cut_stop_latency_s=describe([p['document_reference'] for p in selected], 'cut_stop_latency_s'))
    return dict(scope='local playback diagnostic', subsets=by_subset,
                cut_actual_delivery=counts([p['actual_delivery_cut'] for p in points if 'actual_delivery_cut' in p]),
                submission_alignment_pending=sum(p['alignment_pending'] for p in points),
                official_codabench_score=None, semantic_mean=None)


def score(args):
    points = []
    for subset in args.subset:
        for row in rows(args.output, subset):
            points.append(score_record(*read_record(args.output, row)))
    summary = summarize(points)
    save(args.output / 'local_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def export(args):
    bundle = args.output / 'submission'
    bundle.mkdir(exist_ok=True)
    by_subset = {}
    pending = []
    for subset in SUBSETS:
        prepared = rows(args.output, subset)
        if len(prepared) != 1000:
            raise ValueError(f'The full Dev export expects 1,000 IDs in {subset}')
        entries = []
        for row in prepared:
            run, acoustic = read_record(args.output, row)
            words, gaps = playback_evidence(run, *evidence(run, acoustic))
            if gaps or (not words and run['play_segments']):
                pending.append(row['sample_id'])
            entries.append(prediction(run, words, 'playback'))
        by_subset[subset] = ''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in entries)
    name = 'task2-dev.PARTIAL-ALIGNMENT.zip' if pending else 'task2-dev.zip'
    path = bundle / name
    temporary = path.with_suffix('.tmp')
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as archive:
        for subset, content in by_subset.items():
            archive.writestr(f'{subset}.jsonl', content)
    with ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP integrity check failed')
    temporary.replace(path)
    save(bundle / 'manifest.json', dict(samples=2000, archive=name, alignment_pending=pending))
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, function in [('prepare', prepare), ('replay', replay), ('align', align), ('score', score), ('export', export)]:
        command = commands.add_parser(name)
        command.add_argument('--output', type=lambda s: Path(s).expanduser().resolve(), required=True)
        if name != 'export':
            command.add_argument('--subset', choices=SUBSETS, nargs='+', default=SUBSETS)
        command.set_defaults(function=function)
    commands.choices['prepare'].add_argument('--dev-root', type=Path, required=True)
    commands.choices['prepare'].add_argument('--limit', type=int)
    for name in ('adapter', 'head'):
        commands.choices['replay'].add_argument(f'--{name}', type=Path, required=True)
    commands.choices['align'].add_argument('--asr-python', type=lambda s: Path(s).expanduser().absolute(), required=True)
    for name in ('asr-model', 'aligner'):
        commands.choices['align'].add_argument(f'--{name}', type=lambda s: Path(s).expanduser().resolve(), required=True)
    args = parser.parse_args()
    if args.command == 'prepare' and args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    args.function(args)


if __name__ == '__main__':
    main()
