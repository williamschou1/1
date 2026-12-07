"""Causal audio features and timestamp-aligned control/text targets for Online SFT."""
from __future__ import annotations
import bisect
import hashlib
import io
import json
import math
from pathlib import Path

FORMAT = 'minicpmo45-track1-online-control-text-v1'


def causal_resample(wave, source_rate, target_rate=16000):
    """Causal polyphase FIR: output at t never depends on input after t.

    Unlike centered resamplers the filter delay is retained (0.625 ms for 24→16k).
    """
    import numpy as np
    from scipy.signal import firwin, upfirdn
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all() or source_rate <= 0:
        raise ValueError('Invalid audio waveform or rate')
    if source_rate == target_rate:
        return wave
    divisor = math.gcd(source_rate, target_rate)
    up, down = target_rate//divisor, source_rate//divisor
    factor = max(up, down)
    kernel = firwin(20*factor+1, 1/factor, window=('kaiser', 5.0))*up
    result = upfirdn(kernel, wave, up=up, down=down)
    return result[:math.ceil(len(wave)*up/down)].astype(np.float32)


def decode_user_audio(field):
    import soundfile as sf
    wave, rate = sf.read(io.BytesIO(field['bytes']), dtype='float32', always_2d=True)
    return causal_resample(wave.mean(axis=1), rate)


class OnlineRows:
    def __init__(self, directory):
        import pyarrow.parquet as pq
        directory = Path(directory).resolve()
        self.files = sorted(directory.rglob('data.parquet'))
        self.groups, self.ends, metadata = [], [], []
        count = 0
        for path in self.files:
            with pq.ParquetFile(path) as pf:
                if not {'audio','messages','duration','sample_id'} <= set(pf.schema_arrow.names):
                    raise ValueError('Expected Online training data')
                for group in range(pf.num_row_groups):
                    count += pf.metadata.row_group(group).num_rows
                    self.groups.append((path, group));self.ends.append(count)
                metadata.append((str(path), path.stat().st_size, path.stat().st_mtime_ns, pf.metadata.num_rows))
        if not count:
            raise ValueError('Empty Online dataset')
        self.fingerprint = hashlib.sha256(json.dumps(metadata).encode()).hexdigest()

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        import pyarrow.parquet as pq
        if not 0 <= index < len(self):
            raise IndexError(index)
        slot = bisect.bisect_right(self.ends, index)
        path, group = self.groups[slot]
        offset = index-(self.ends[slot-1] if slot else 0)
        with pq.ParquetFile(path) as pf:
            # Deliberately exclude assistant/mixed audio from model inputs.
            return pf.read_row_group(group, columns=['sample_id','language','duration','messages','audio.user']).to_pylist()[offset]

    def pilot_indices(self):
        import pyarrow.parquet as pq
        best, longest, index = {}, None, 0
        for path in self.files:
            with pq.ParquetFile(path) as pf:
                for batch in pf.iter_batches(batch_size=256, columns=['sample_id','language','duration','behavior.primary_behavior']):
                    for row in batch.to_pylist():
                        group = row['language'], row['behavior']['primary_behavior']
                        candidate = (row['duration'], row['sample_id'], index)
                        if group not in best or candidate < best[group]:
                            best[group] = candidate
                        if longest is None or candidate[0] > longest[0]:
                            longest = candidate
                        index += 1
        return [best[g][2] for g in sorted(best)], longest[2]


def target_units(row):
    """Predict speech in [t,t+1) after receiving user audio through t.

    All assistant words are assigned once by their start timestamp. Turn-end is
    quantized to the last overlapping one-second speech window. No forced cuts
    inside a word; labels are a documented one-second approximation.
    """
    messages = [m for m in row['messages'] if m['role']=='assistant']
    for message in messages:
        if not 0 <= message['start_time'] <= message['end_time'] <= row['duration']+.1:
            raise ValueError('Invalid assistant timestamps')
        if message['text'] and not message['word_timestamps']:
            raise ValueError('Text without word timestamps cannot be aligned')
    units = []
    for t in range(1, math.ceil(row['duration'])+2):
        active = [m for m in messages if m['start_time'] < t+1 and m['end_time'] > t]
        # Two output turns within one second need finer segmentation; do not merge silently.
        if len(active)>1:
            raise ValueError(f'Multiple assistant turns inside one output second: {row["sample_id"]}, t={t}')
        words = [w['text'] for m in active for w in m['word_timestamps'] if t <= w['start_time'] < t+1]
        text = (' ' if row['language']=='en' else '').join(words)
        if row['language']=='en' and text:
            text = ' '+text
        end_turn = bool(active and active[0]['end_time'] <= t+1)
        target = ('<|speak|>'+text+('<|turn_eos|>' if end_turn else '')+'<|chunk_eos|>') if active else '<|listen|>'
        units.append({'input_start_s': t-1, 'input_end_s': t,
                      'target_start_s': t, 'target_end_s': t+1, 'text': text,
                      'state': 'speak' if active else 'listen', 'target': target, 'end_turn': end_turn})
    return units


def stream_features(model, chunks):
    """Match the pinned duplex.streaming_prefill audio path, without running the LLM."""
    import numpy as np
    import torch
    model.audio_past_key_values = None
    model.SAMPLE_RATE, model.CHUNK_MS, model.FIRST_CHUNK_MS, model.CNN_REDUNDANCY_MS = 16000, 1000, 1035, 20
    model.init_streaming_processor()
    buffer = np.zeros(0, dtype=np.float32)
    with torch.no_grad():
        for index, chunk in enumerate(chunks):
            buffer = np.concatenate([buffer, chunk])
            if index==0 and len(buffer)<16560:
                buffer = np.pad(buffer, (16560-len(buffer), 0))
            need = model.processor.get_streaming_chunk_size()
            if len(buffer)<need:
                raise ValueError('Insufficient streaming input')
            feature = model.processor.process_audio_streaming(buffer[:need], reset=False, return_batch_feature=True)
            feature.chunk_idx = index
            feature.use_extra_context = True
            feature.prefix_extra_frames = 0 if index==0 else 2
            feature.suffix_extra_frames = 2
            feature = feature.to(model.device)
            nested = model.get_audio_embedding_streaming(feature, use_extra_context=True,
                      prefix_extra_frames=feature.prefix_extra_frames, suffix_extra_frames=2)
            embeds = torch.cat([tensor for group in nested for tensor in group], dim=0)
            consumed = round(model.processor._streaming_mel_processor.get_config()['effective_first_chunk_ms']*16) if index==0 else 16000
            buffer = buffer[consumed:]
            yield embeds.detach()
    model.audio_past_key_values = None
