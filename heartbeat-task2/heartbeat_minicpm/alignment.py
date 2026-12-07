"""Repair invalid ASR spans while preserving original aligned-word evidence."""

from collections import defaultdict
import math

from .chunk_alignment import chunk_evidence

SR = 16000


def needs_alignment(turn):
    return not turn['valid'] or any(
        not (0 <= word['start_s'] < word['end_s'] < math.inf) for word in turn['words']
    )


def repair(model, audio, run, acoustic, np):
    by_turn = defaultdict(list)
    for segment in run['play_segments']:
        by_turn[segment['turn_id']].append(segment)

    def align(start, end, depth=0):
        piece = audio[start:end]
        words = []
        transcript = ''
        if len(piece) >= 1600:
            result = model.transcribe(
                audio=(np.pad(piece, (4800, 4800)), SR),
                language='Chinese' if run['language'] == 'zh' else 'English',
                return_time_stamps=True,
            )[0]
            transcript = result.text
            words = [
                dict(text=q.text, start_s=float(q.start_time) - .3, end_s=float(q.end_time) - .3)
                for q in result.time_stamps or [] if str(q.text).strip()
            ]
        aligned, chunk = chunk_evidence(words, start / SR, len(piece) / SR)
        # Retry long invalid chunks in smaller units and retain good evidence.
        if not chunk['valid'] and end - start >= 8 * SR and depth < 2:
            mid = (start + end) // 2
            a, b = align(start, mid, depth + 1), align(mid, end, depth + 1)
            return a[0] + b[0], a[1] + b[1], ' '.join(x for x in (a[2], b[2]) if x)
        return aligned, [chunk], transcript

    for turn in acoustic['turns']:
        old = turn['alignment']
        if not needs_alignment(old):
            continue
        parts = by_turn[turn['turn_id']]
        start = round(min(p['media_start_s'] for p in parts) * SR)
        end = min(len(audio), round(max(p['media_end_s'] for p in parts) * SR))
        all_words, chunks, texts = [], [], []
        for lo in range(start, end, 24 * SR):
            words, evidence, text = align(lo, min(end, lo + 24 * SR))
            all_words.extend(words)
            chunks.extend(evidence)
            if text:
                texts.append(text)
        for item in all_words + chunks:
            for edge in ('start', 'end'):
                t = item[edge + '_s']
                index = max(0, min(len(run['frames']) - 1, math.floor(t - (1e-9 if edge == 'end' else 0))))
                frame = run['frames'][index]
                item['wall_' + edge + '_s'] = t + frame['wall_start_s'] - frame['media_start_s']
        turn['alignment'] = dict(text=' '.join(texts), words=all_words, chunks=chunks,
                                 valid=bool(all_words) and all(c['valid'] for c in chunks))
    acoustic['method'] = 'Qwen3-ASR + ForcedAligner; output-only per-chunk retry'
    return acoustic


def group_words(words, lo, hi, lang):
    """Attach co-timed zero-length words to a neighboring positive interval."""
    groups = []
    waiting = []
    glue = '' if lang == 'zh' else ' '
    for word in words:
        start, end = word['start_s'], word['end_s']
        if not (math.isfinite(start) and math.isfinite(end) and lo <= start <= end <= hi):
            return None
        if start == end:
            waiting.append(word)
            continue
        if groups and groups[-1]['end_s'] > start + 1e-8:
            return None
        if waiting and not all(abs(w['start_s'] - start) < 1e-8 for w in waiting):
            if not groups or not all(abs(w['start_s'] - groups[-1]['end_s']) < 1e-8 for w in waiting):
                return None
            groups[-1]['text'] += glue + glue.join(w['text'] for w in waiting)
            waiting.clear()
        text = glue.join(w['text'] for w in [*waiting, word])
        group = dict(word, text=text, valid=True)
        groups.append(group)
        waiting.clear()
    if waiting:
        if not groups or not all(abs(w['start_s'] - groups[-1]['end_s']) < 1e-8 for w in waiting):
            return None
        groups[-1]['text'] += glue + glue.join(w['text'] for w in waiting)
    return groups or None


def restore(run, original, retry):
    """Prefer the rescan and preserve cached interval evidence when valid."""
    originals = {t['turn_id']: t['alignment'] for t in original['turns']}
    for turn in retry['turns']:
        current = turn['alignment']
        if 'chunks' not in current or current['valid']:
            continue
        tid = turn['turn_id']
        parts = [s for s in run['play_segments'] if s['turn_id'] == tid]
        lo = min(s['media_start_s'] for s in parts)
        hi = max(s['media_end_s'] for s in parts)
        # The original timestamps retain ASR word order across the whole turn.
        grouped = group_words(originals[tid]['words'], lo, hi, run['language'])
        if grouped:
            turn['alignment'] = dict(
                text=originals[tid]['text'], words=grouped, valid=True,
                chunks=[dict(start_s=lo, end_s=hi, valid=True, reason='coincident_words_grouped')],
            )
    return retry
