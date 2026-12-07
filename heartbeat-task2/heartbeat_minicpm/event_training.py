"""Full original-weight LoRA training with event-aware Task 2 targets."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import time

from .checkpoints import resolve_latest
from .common import CONFIG, MODEL, ROOT, TRAIN_DATA, load_model, require_cuda_and_weights, write_json
from .event_data import (event_windows, read_row, shifted_training_row, shift_training_windows,
                         supervision, system_prompt, training_slice)
from .online_data import FORMAT, OnlineRows, decode_user_audio, stream_features
from .training import attach_adapter, save


OUTPUT = ROOT/'outputs/lora-v2'
SELECTION = ROOT/'outputs/v2-selection'


def reference_embeddings(model, tokenizer):
    import librosa
    import torch

    voice, _ = librosa.load(MODEL/'assets/HT_ref_audio.wav', sr=16000, mono=True)
    model.prepare_processor(tokenizer=tokenizer)
    with torch.no_grad():
        data = model.processor.process_audio([voice])
        parts = model.get_audio_embedding(data, chunk_length=model.config.audio_chunk_length)
        return torch.cat([part for group in parts for part in group]).detach()


def prepare_event_units(row, epoch, cut_delay=.20, leading_silence_ms=0):
    windows = list(event_windows(row))
    row, history, offset = training_slice(row, windows, epoch)
    if leading_silence_ms:
        padding = leading_silence_ms / 1000
        row = shifted_training_row(row, padding)
        windows = shift_training_windows(windows, padding)
    return supervision(row, windows, offset, cut_delay=cut_delay), history, offset


def build_sequence(model, tokenizer, row, reference, epoch, max_length, cut_delay=.20, leading_silence_ms=0,
                   onset_repair=False, omit_history=False, observe_unit=None):
    import numpy as np
    import torch

    units, history, offset = prepare_event_units(row, epoch, cut_delay, leading_silence_ms)
    pcm = decode_user_audio(row['audio']['user'])[offset * 16000:]
    if leading_silence_ms:
        pcm = np.pad(pcm, (leading_silence_ms * 16, 0))
    samples = len(units) * 16000
    pcm = np.pad(pcm[:samples], (0, max(0, samples - len(pcm))))
    chunks = pcm.reshape(len(units), 16000)
    embeddings, targets, weights = [], [], []
    event_counts = Counter()

    def add_ids(ids, token_weights=None):
        with torch.no_grad():
            tensor = torch.tensor(ids, device=model.device, dtype=torch.long)
            embeddings.append(model.llm.get_input_embeddings()(tensor).detach())
        targets.extend(ids if token_weights is not None else [-100] * len(ids))
        weights.extend(token_weights if token_weights is not None else [0.] * len(ids))

    def add_audio(audio):
        embeddings.append(audio.detach())
        targets.extend([-100] * len(audio))
        weights.extend([0.] * len(audio))

    def encode(value):
        return tokenizer.encode(value, add_special_tokens=False)

    if omit_history:
        history = []
    prefix = '<|im_start|>system\n' + system_prompt(history) + '\n<|audio_start|>'
    add_ids(encode(prefix))
    add_audio(reference)
    add_ids(encode('<|audio_end|><|im_end|>'))
    unit_id = tokenizer.convert_tokens_to_ids('<unit>')
    close_id = tokenizer.convert_tokens_to_ids('</unit>')
    eos_id = tokenizer.convert_tokens_to_ids('<|turn_eos|>')
    previous_state = 'listen'
    user_ends = [max(w['end_time'] for w in m['word_timestamps']) - offset
                 for m in row['messages'] if m['role'] == 'user' and m['word_timestamps']] if onset_repair else []
    for unit, audio in zip(units, stream_features(model, chunks), strict=True):
        add_ids([unit_id])
        add_audio(audio)
        ids = encode(unit['target'])
        if len(ids) > 20:
            raise ValueError(f'Target exceeds native token budget in {row["sample_id"]}')
        event = unit.get('event')
        token_weights = [1.] * len(ids)
        token_weights[0] = {'cut': 2., 'cut_followup': 4., 'pause': 5., 'continue': 4.}.get(event, 2.)
        if event == 'cut':
            token_weights[ids.index(eos_id)] = 8.
        # Only reward an observed lexical onset after a completed user utterance.
        # A pause or an utterance already in progress must retain its own label.
        if (onset_repair and previous_state == 'listen' and unit['state'] == 'speak'
                and unit['text'].strip() and not event
                and any(0 <= unit['input_end_s'] - end <= 1 for end in user_ends)):
            token_weights[0] = 8.
            event_counts['timely_lexical_onset'] += 1
        previous_state = unit['state']
        if event:
            event_counts[event] += 1
        if observe_unit is not None:
            observe_unit(unit, len(targets) - 1)
        add_ids(ids, token_weights)
        add_ids([close_id])
    if len(targets) > max_length:
        raise ValueError(f'Sequence exceeds training limit in {row["sample_id"]}')
    return (torch.cat(embeddings).unsqueeze(0).detach(),
            torch.tensor(targets, device=model.device),
            torch.tensor(weights, device=model.device), dict(event_counts), bool(history))


def run(output, split_path, stop_after=None, resume=False):
    require_cuda_and_weights()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup, set_seed

    config = json.loads((ROOT/'configs/train.json').read_text())
    config.update(save_every=1000)
    dataset = OnlineRows(TRAIN_DATA)
    split = json.loads(split_path.read_text())
    indices = split['train_indices']
    old_index = ROOT/'reports/training-eligibility.json'
    eligible = json.loads(old_index.read_text())
    if (split['dataset'] != dataset.fingerprint
            or split['eligibility_sha256'] != sha256(old_index.read_bytes()).hexdigest()
            or set(indices) != set(eligible['eligible_indices']) - set(split['held_indices'])
            or len(indices) != len(set(indices))):
        raise ValueError('Invalid or stale V2 training split')
    steps = math.ceil(len(indices) / config['gradient_accumulation']) * config['epochs']
    stop = min(stop_after, steps) if stop_after else steps
    files = [Path(__file__), ROOT/'heartbeat_minicpm/event_data.py',
             ROOT/'heartbeat_minicpm/online_data.py', ROOT/'heartbeat_minicpm/training.py']
    signature = {
        'data': dataset.fingerprint, 'format': FORMAT,
        'model_revision': CONFIG['model_revision'], 'source_commit': CONFIG['source_commit'],
        'split_sha256': sha256(split_path.read_bytes()).hexdigest(),
        'code_sha256': {p.name: sha256(p.read_bytes()).hexdigest() for p in files},
    }
    state = {'global_step': 0, 'epoch': 0, 'offset': 0, 'examples_seen': 0}
    checkpoint = resolve_latest(output, repair=True) if resume else None
    if checkpoint:
        prior = json.loads((checkpoint/'state.json').read_text())
        if prior['signature'] != signature or prior['config'] != config:
            raise ValueError('Training configuration changed since latest checkpoint')
        state = prior['state']
        if state['global_step'] >= stop:
            return checkpoint
    output.mkdir(parents=True, exist_ok=resume)
    plan = {'objective': 'event_weighted_causal_duplex', 'config': config, 'signature': signature,
            'samples': len(indices), 'held_rows': len(split['held_indices']), 'planned_steps': steps,
            'initial_model': str(MODEL), 'initial_adapter': None, 'validation_split': str(split_path)}
    write_json(output/'run-config.json', plan)
    set_seed(config['seed'])
    model, tokenizer = load_model(MODEL)
    model.requires_grad_(False)
    set_seed(config['seed'])
    manager = attach_adapter(model, checkpoint/'adapter', True) if checkpoint else get_peft_model(
        model.llm, LoraConfig(task_type='CAUSAL_LM', r=config['lora_rank'], lora_alpha=config['lora_alpha'],
                              lora_dropout=config['lora_dropout'], target_modules=['q_proj', 'v_proj'], bias='none'))
    model.llm = manager.get_base_model()
    model.eval()
    model.llm.train()
    model.llm.config.use_cache = False
    model.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    reference = reference_embeddings(model, tokenizer)
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not named or any(not name.startswith('llm.') or 'lora_' not in name for name, _ in named):
        raise ValueError('Unexpected trainable weights')
    params = [p for _, p in named]
    optimizer = torch.optim.AdamW(params, lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(steps * config['warmup_ratio']), steps)
    if checkpoint:
        restored = torch.load(checkpoint/'training_state.pt', map_location='cpu', weights_only=True)
        optimizer.load_state_dict(restored['optimizer'])
        scheduler.load_state_dict(restored['scheduler'])
        torch.set_rng_state(restored['torch_rng'])
        torch.cuda.set_rng_state_all(restored['cuda_rng'])
    else:
        checkpoint = save(output, manager, optimizer, scheduler, state, config, signature)
    torch.cuda.reset_peak_memory_stats()
    with (output/'metrics.jsonl').open('a', buffering=1) as log:
        def record(event, **data):
            line = json.dumps({'event': event, **state, **data}, ensure_ascii=False)
            print(line, flush=True)
            log.write(line + '\n')

        record('start', resumed=resume, trainable_parameters=sum(p.numel() for p in params))
        order = None
        while state['global_step'] < stop:
            if order is None or state['offset'] == 0:
                order = indices.copy()
                random.Random(config['seed'] + state['epoch']).shuffle(order)
            group = order[state['offset']:state['offset'] + config['gradient_accumulation']]
            started = time.monotonic()
            losses, samples, counts = [], [], Counter()
            optimizer.zero_grad(set_to_none=True)
            for index in group:
                row = read_row(dataset, index)
                embeds, labels, weights, events, history = build_sequence(
                    model, tokenizer, row, reference, state['epoch'], config['max_length'])
                positions = torch.where(labels != -100)[0]
                logits = model.llm(inputs_embeds=embeds.requires_grad_(True), use_cache=False,
                                   logits_to_keep=positions - 1, return_dict=True).logits[0]
                terms = torch.nn.functional.cross_entropy(logits.float(), labels[positions], reduction='none')
                scales = weights[positions]
                loss = (terms * scales).sum() / scales.sum()
                if not torch.isfinite(loss):
                    raise ValueError(f'Nonfinite loss in {row["sample_id"]}')
                (loss / len(group)).backward()
                losses.append(loss.item())
                samples.append({'sample_id': row['sample_id'], 'events': events, 'history': history})
                counts.update(events)
                del embeds, logits, labels, weights, terms, loss
            norm = torch.nn.utils.clip_grad_norm_(params, config['max_grad_norm'], error_if_nonfinite=True)
            if not any(p.grad is not None for p in params):
                raise ValueError('No LoRA gradients')
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            state['global_step'] += 1
            state['offset'] += len(group)
            state['examples_seen'] += len(group)
            if state['offset'] >= len(order):
                state['epoch'] += 1
                state['offset'] = 0
            record('train', loss=sum(losses) / len(losses), grad_norm=float(norm), samples=samples,
                   event_units=dict(counts), seconds=time.monotonic() - started,
                   learning_rate=scheduler.get_last_lr()[0],
                   peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3)
            if state['global_step'] in (1, 3, 500, stop) or state['global_step'] % config['save_every'] == 0:
                checkpoint = save(output, manager, optimizer, scheduler, state, config, signature)
    summary = {**plan, **state, 'training_complete': state['global_step'] == steps,
               'last_checkpoint': str(checkpoint)}
    temporary = output/'training-summary.json.tmp'
    write_json(temporary, summary)
    temporary.replace(output/'training-summary.json')
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--split', type=Path, default=SELECTION/'split.json')
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run(args.output.resolve(), args.split.resolve(), args.max_steps, args.resume)


if __name__ == '__main__':
    main()
