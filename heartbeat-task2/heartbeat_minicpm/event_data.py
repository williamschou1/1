"""Train-only causal supervision and reproducible validation split for Task 2."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import random
import re

from .common import CONFIG, ROOT, TRAIN_DATA, write_json
from .online_data import OnlineRows

EVENTS = ('response_start', 'pause', 'cut', 'backchannel', 'background_speech', 'talking_to_other')
SEED = 2718


def digest(value):
    return sha256(value.encode()).hexdigest()


def group_key(row):
    # The release has no source conversation ID. Group matching opening requests.
    opening = next(m['text'] for m in row['messages'] if m['role'] == 'user')
    return digest(re.sub(r'[^\w]', '', opening.lower()) or row['sample_id'])


def event_windows(row):
    messages = {m['message_index']: m for m in row['messages']}
    users = [m for m in messages.values() if m['role'] == 'user']
    assistants = [m for m in messages.values() if m['role'] == 'assistant']
    behavior = row['behavior']
    for mark in behavior['special_tokens'] or ():
        message = messages.get(mark['message_index'])
        start, end = mark['start_time'], mark['end_time']
        if message is None or start is None or end is None:
            continue
        if mark['token'] == '[CUT]' and message['role'] == 'assistant':
            matches = [u for u in users if message['start_time'] < u['start_time'] < end]
            if len(matches) != 1 or abs(end - message['end_time']) > .041:
                continue
            user = matches[0]
            first = min((w['start_time'] for w in user['word_timestamps']), default=end)
            if message['start_time'] < first < end:
                yield 'cut', first, end, message, user
        elif mark['token'].startswith('[PEND') and message['role'] == 'user':
            if not message['start_time'] <= start < end <= message['end_time'] + .041:
                continue
            words = message['word_timestamps']
            if not (any(w['end_time'] <= start + .041 for w in words)
                    and any(w['start_time'] >= end - .041 for w in words)):
                continue
            if any(w['start_time'] < end and w['end_time'] > start
                   for a in assistants if a['start_time'] < end and a['end_time'] > start
                   for w in a['word_timestamps']):
                continue
            yield 'pause', start, end, message, None
    for event in behavior['audio_events'] or ():
        kind = event['event_type']
        message = messages.get(event['message_index'])
        start, end = event['start_time'], event['end_time']
        if (kind in EVENTS[3:] and message and message['role'] == 'assistant'
                and start is not None and end is not None and start < end
                and message['start_time'] < start < message['end_time']):
            yield kind, start, end, message, None


def history_before(messages, time):
    return [
        {'role': m['role'], 'text': m['text'].strip()}
        for m in messages if m['end_time'] <= time and m['text'].strip()
    ][-6:]


def system_prompt(history):
    return ('Streaming Omni Conversation.\nPrevious conversation:\n'
            + '\n'.join(f"{m['role']}: {m['text']}" for m in history))


def shifted_training_row(row, padding):
    messages = [{**m, 'start_time': m['start_time'] + padding, 'end_time': m['end_time'] + padding,
                 'word_timestamps': [{**w, 'start_time': w['start_time'] + padding,
                                      'end_time': w['end_time'] + padding} for w in m['word_timestamps']]}
                for m in row['messages']]
    return {**row, 'messages': messages, 'duration': row['duration'] + padding}


def shift_training_windows(windows, padding):
    return [(kind, start + padding, end + padding,
             {**message, 'start_time': message['start_time'] + padding,
              'end_time': message['end_time'] + padding}, user)
            for kind, start, end, message, user in windows]


def supervision(row, windows, offset, cut_delay=.20):
    """Map causal audio endpoints to early EOS or higher-weight control tokens."""
    from .online_data import target_units

    units = target_units(row)
    forced_listen = set()
    for kind, start, end, message, _ in windows:
        start -= offset
        end -= offset
        if end <= 0:
            continue
        if kind == 'cut':
            # Allow audible speech to reach the model before applying the label.
            t = max(2, math.ceil(start + cut_delay))
            if start < 0 or not (message['start_time'] - offset < t - 1 < t < end):
                continue
            first = units[t - 1]
            first.update(text='', target='<|speak|><|turn_eos|><|chunk_eos|>',
                         state='speak', end_turn=True, event='cut')
            forced_listen.update(range(t + 1, math.ceil(end)))
        elif kind == 'pause':
            for t in range(max(1, math.ceil(start + .10)), math.floor(end)):
                unit = units[t - 1]
                if unit['state'] == 'listen':
                    unit['event'] = 'pause'
        else:
            t = max(1, math.ceil(start + .10))
            if start >= 0 and t < min(len(units), message['end_time'] - offset):
                unit = units[t - 1]
                if unit['state'] == 'speak':
                    unit.setdefault('event', 'continue')
    for t in forced_listen:
        units[t - 1].update(text='', target='<|listen|>', state='listen',
                            end_turn=False, event='cut_followup')
    return units


def training_slice(row, windows, epoch):
    rng = random.Random(digest(f'{SEED}:{epoch}:{row["sample_id"]}'))
    if rng.random() >= .4:
        return row, [], 0
    messages = row['messages']
    boundaries = sorted({math.floor(m['start_time']) for m in messages if m['role'] == 'user'
                         and 4 <= m['start_time'] < row['duration'] - 4
                         and any(e[1] > m['start_time'] for e in windows)
                         and not any(q['start_time'] < math.floor(m['start_time']) < q['end_time']
                                     for q in messages)})
    if not boundaries:
        return row, [], 0
    offset = rng.choice(boundaries)
    history = history_before(messages, offset)
    if not history:
        return row, [], 0
    shifted = [
        {**m, 'start_time': m['start_time'] - offset, 'end_time': m['end_time'] - offset,
         'word_timestamps': [{**w, 'start_time': w['start_time'] - offset,
                              'end_time': w['end_time'] - offset} for w in m['word_timestamps']]}
        for m in messages if m['start_time'] >= offset
    ]
    return {**row, 'messages': shifted, 'duration': row['duration'] - offset}, history, offset


def read_row(dataset, index):
    import bisect
    import pyarrow.parquet as pq

    slot = bisect.bisect_right(dataset.ends, index)
    path, group = dataset.groups[slot]
    offset = index - (dataset.ends[slot - 1] if slot else 0)
    with pq.ParquetFile(path) as parquet:
        return parquet.read_row_group(
            group, columns=['sample_id', 'language', 'duration', 'messages', 'behavior', 'audio.user']
        ).to_pylist()[offset]


def validation_cases(row):
    users = [m for m in row['messages'] if m['role'] == 'user']
    windows = list(event_windows(row))
    for kind, start, end, message, user in windows:
        if kind == 'pause':
            request = message
            if end - start < 1:
                continue
        else:
            previous = [m for m in users if m['end_time'] <= message['start_time'] + .041]
            if not previous:
                continue
            request = previous[-1]
        if request['end_time'] - request['start_time'] > 25:
            continue
        if kind == 'cut':
            # Preserve the leading consonant and the remainder of the interruption.
            end = user['end_time']
            start = max(user['start_time'], start - .25)
        if kind != 'pause' and not 0 < end - start <= 12:
            continue
        yield kind, request, start, end
    if users:
        request = users[0]
        if 0 < request['end_time'] - request['start_time'] <= 18 and not any(
            e[0] == 'pause' and e[3]['message_index'] == request['message_index'] for e in windows
        ):
            yield 'response_start', request, None, None


def make_split(output, per_language=8):
    import pyarrow.parquet as pq

    dataset = OnlineRows(TRAIN_DATA)
    old_index = ROOT/'reports/training-eligibility.json'
    eligibility = json.loads(old_index.read_text())
    if (eligibility['data_signature'] != dataset.fingerprint
            or eligibility['model_revision'] != CONFIG['model_revision']):
        raise ValueError('Training data or base revision differs from the verified eligibility index')
    eligible = set(eligibility['eligible_indices'])
    groups = defaultdict(list)
    candidates = defaultdict(list)
    index = 0
    for path in dataset.files:
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(
                batch_size=128, columns=['sample_id', 'language', 'messages', 'behavior']
            ):
                for row in batch.to_pylist():
                    key = group_key(row)
                    groups[key].append(index)
                    if index in eligible:
                        for kind, request, start, end in validation_cases(row):
                            candidates[row['language'], kind].append({
                                'index': index, 'group': key, 'language': row['language'],
                                'kind': kind, 'sample_id': row['sample_id'],
                                'request_index': request['message_index'], 'start': start, 'end': end,
                            })
                    index += 1
    if index != len(dataset):
        raise ValueError('Incomplete dataset scan')
    held_groups = set()
    cases = []
    for lane in sorted(candidates, key=lambda lane: len(candidates[lane])):
        ranked = sorted(candidates[lane], key=lambda c: digest(f'{SEED}:{lane}:{c["sample_id"]}'))
        count = 0
        for case in ranked:
            if case['group'] in held_groups or len(groups[case['group']]) > 8:
                continue
            cases.append(case)
            held_groups.add(case['group'])
            count += 1
            if count == per_language:
                break
        if count != per_language:
            raise ValueError(f'Insufficient holdout cases for {lane}')
    if len(cases) != 2 * len(EVENTS) * per_language:
        raise ValueError('Validation does not cover both languages and all event categories')
    held_indices = {i for key in held_groups for i in groups[key]}
    plan = {'dataset': dataset.fingerprint, 'total_samples': len(dataset),
            'eligible_samples': len(eligible), 'held_indices': sorted(held_indices),
            'train_indices': sorted(eligible - held_indices), 'validation': cases,
            'coverage': dict(Counter(f'{c["language"]}/{c["kind"]}' for c in cases)),
            'eligibility_sha256': sha256(old_index.read_bytes()).hexdigest()}
    temporary = output.with_suffix('.tmp')
    write_json(temporary, plan)
    temporary.replace(output)
    print(f'Train {len(plan["train_indices"])} samples, reserve {len(held_indices)} rows and {len(cases)} replay cases',
          flush=True)
    return plan
