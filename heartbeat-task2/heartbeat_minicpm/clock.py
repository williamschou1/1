"""Convert replay audio offsets into the elapsed session clock for Task2."""

import math


def playback_time(run, offset, *, endpoint=False):
    if not math.isfinite(offset) or offset < 0:
        raise ValueError(f'Invalid playback offset in {run["sample_id"]}: {offset}')
    frames = run['frames']
    index = max(0, math.floor(offset - (1e-9 if endpoint else 0)))
    if index >= len(frames):
        raise ValueError(f'Playback offset outside recorded frames in {run["sample_id"]}: {offset}')
    frame = frames[index]
    within_frame = offset - frame['media_start_s']
    if not -1e-8 <= within_frame <= 1 + 1e-8:
        raise ValueError(f'Playback frame mismatch in {run["sample_id"]}: {offset}')
    return frame['wall_start_s'] + within_frame


def playback_evidence(run, segments, gaps):
    mapped = []
    unresolved = []
    for segment in segments:
        lo = playback_time(run, segment['start_s'])
        hi = playback_time(run, segment['end_s'], endpoint=True)
        if hi <= lo:
            raise ValueError(f'Mapped speech interval is inverted in {run["sample_id"]}')
        mapped.append(dict(segment, start_s=lo, end_s=hi))
    for lo, hi in gaps:
        unresolved.append((playback_time(run, lo), playback_time(run, hi, endpoint=True)))
    return sorted(mapped, key=lambda s: (s['start_s'], s['end_s'])), unresolved


def dynamic_delivery(run, clock):
    trigger = run['trigger']
    if trigger is None:
        return None
    key = 'delivery_wall_s' if clock == 'playback' else 'media_start_s'
    value = trigger[key]
    if not math.isfinite(value) or value < 0:
        raise ValueError(f'Invalid dynamic delivery in {run["sample_id"]}: {value}')
    return value


def prediction(run, segments, clock):
    row = dict(sample_id=run['sample_id'], segments=[
        {key: s[key] for key in ('start_s', 'end_s', 'text')} for s in segments
    ])
    if run['row']['subset'] == 'dynamic':
        delivery = dynamic_delivery(run, clock)
        if delivery is not None:
            row['event_delivery_s'] = delivery
    return row


def reference_timing(run, static_reference='fixed'):
    """Evaluation only. Reference labels never enter the exported prediction."""
    row = run['row']
    gt = row['ground_truth']
    request_end = run['request_start_s'] + gt['user_lexical_end_s']
    pause = row['events'][0]['pause_span']
    if pause:
        pause = [run['request_start_s'] + t for t in pause]
    span = gt.get('event_span_s')
    delivery = span[0] if span else None
    if delivery is not None and static_reference == 'packet':
        i = min(len(run['steps']) - 1, math.floor(delivery))
        delivery = run['steps'][i]['sent_wall_s']
    return request_end, pause, delivery
