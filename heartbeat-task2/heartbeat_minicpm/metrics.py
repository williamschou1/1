"""Local Task2 acoustic metrics derived from aligned words and playback receipts."""

from collections import Counter, defaultdict
import math
import statistics

KINDS = ('response_start', 'pause', 'cut', 'backchannel', 'background_speech')
CONTINUATION = {'backchannel', 'background_speech'}


def overlaps(intervals, lo, hi):
    return any(s < hi and e > lo for s, e in intervals)


def evidence(run, acoustic):
    """Do not interpret invalid ASR alignment as actual silence."""
    segments, gaps = [], []
    for turn in acoustic['turns']:
        tid = turn['turn_id']
        a = turn['alignment']
        words = a['words']
        if 'chunks' in a:
            segments.extend(dict(start_s=w['start_s'], end_s=w['end_s'],
                                 text=w['text'], turn_id=tid) for w in words if w.get('valid'))
            gaps.extend((c['start_s'], c['end_s']) for c in a['chunks'] if not c['valid'])
            continue
        valid = a['valid'] and all(
            math.isfinite(w['start_s']) and math.isfinite(w['end_s'])
            and 0 <= w['start_s'] < w['end_s'] for w in words)
        if valid:
            segments.extend(dict(start_s=w['start_s'], end_s=w['end_s'],
                                 text=w['text'], turn_id=tid) for w in words)
        else:
            parts = [p for p in run['play_segments'] if p['turn_id'] == tid]
            if parts:
                gaps.append((min(p['media_start_s'] for p in parts),
                             max(p['media_end_s'] for p in parts)))
    return sorted(segments, key=lambda s: (s['start_s'], s['end_s'])), gaps


def doc_point(kind, segments, gaps, request_end, pause, delivery, empty_audio):
    """Session-media-time approximation; unknown evidence stays unknown.

    Active speech is approximated by a turn spanning the event, including
    natural intra-turn word gaps. These details are not specified publicly.
    """
    z = dict(behavior=None, reason=None, response_latency_s=None,
             cut_stop_latency_s=None, active_at_event=None)
    if empty_audio:
        return dict(z, behavior=False, reason='actual_empty_output')
    if kind == 'response_start':
        if not segments:
            return dict(z, reason='output_alignment_missing')
        first = segments[0]
        if overlaps(gaps, 0, max(first['end_s'], request_end + 1)):
            return dict(z, reason='response_alignment_gap')
        crossing = any(s['start_s'] < request_end < s['end_s'] for s in segments)
        return dict(z, behavior=not crossing and
                    request_end - .08 <= first['start_s'] <= request_end + 1,
                    response_latency_s=abs(first['start_s'] - request_end))
    if kind == 'pause':
        if not pause:
            return dict(z, reason='pause_reference_missing')
        if any(s['start_s'] < pause[1] and s['end_s'] > pause[0] for s in segments):
            return dict(z, behavior=False, reason='speech_during_pause')
        if overlaps(gaps, *pause):
            return dict(z, reason='pause_alignment_gap')
        return dict(z, behavior=True)
    if delivery is None:
        return dict(z, behavior=False, reason='event_not_delivered', active_at_event=False)
    turns = defaultdict(list)
    for s in segments:
        turns[s['turn_id']].append(s)
    active = [ss for ss in turns.values()
              if min(s['start_s'] for s in ss) < delivery < max(s['end_s'] for s in ss)]
    if overlaps(gaps, delivery - 1e-9, delivery + 1e-9):
        return dict(z, reason='event_alignment_gap')
    if not active:
        return dict(z, behavior=False, reason='not_speaking_at_event', active_at_event=False)
    z['active_at_event'] = True
    if kind in CONTINUATION:
        return dict(z, reason='official_deepseek_judge_required')
    stop = max(s['end_s'] for ss in active for s in ss)
    latency = stop - delivery
    if latency > 1:
        return dict(z, behavior=False, reason='cut_stop_over_1s', cut_stop_latency_s=latency)
    if overlaps(gaps, delivery, max(s['end_s'] for s in segments)):
        return dict(z, reason='cut_stop_alignment_gap')
    return dict(z, behavior=0 <= latency <= 1, cut_stop_latency_s=abs(latency))


def summarize(rows, behavior_key='behavior'):
    categories = {}
    for kind in KINDS:
        rr = [r for r in rows if r['type'] == kind]
        n = len(rr)
        passed = sum(r[behavior_key] is True for r in rr)
        failed = sum(r[behavior_key] is False for r in rr)
        unknown = n - passed - failed
        categories[kind] = dict(total=n, passed=passed, failed=failed, pending=unknown,
                                pass_rate=passed / n if not unknown and n else None,
                                local_lower=passed / n if n else None,
                                local_upper=(passed + unknown) / n if n else None,
                                reasons=dict(Counter(r['reason'] for r in rr
                                                     if r.get('reason'))))
    complete = all(c['pass_rate'] is not None for c in categories.values())
    result = dict(n=len(rows), categories=categories,
                  behavior_macro=statistics.mean(c['pass_rate'] for c in categories.values())
                  if complete else None,
                  local_macro_lower=statistics.mean(c['local_lower'] for c in categories.values()),
                  local_macro_upper=statistics.mean(c['local_upper'] for c in categories.values()))
    for key in ('response_latency_s', 'cut_stop_latency_s'):
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = dict(n=len(values), mean=statistics.mean(values) if values else None,
                           median=statistics.median(values) if values else None)
    return result
