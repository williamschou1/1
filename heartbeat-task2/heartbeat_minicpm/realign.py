"""Repair suspect word alignments in a local replay directory."""

import argparse
import os
from pathlib import Path

from .alignment import SR, needs_alignment, repair
from .artifacts import load, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_asr import Qwen3ASRModel

    model = None
    for path in sorted((args.replay / 'runs/minicpm').glob('*/acoustic.json')):
        sample = path.parent.name
        destination = args.replay / 'realignment' / sample / 'acoustic.json'
        acoustic = load(path)
        if destination.exists() and load(destination)['audio_sha256'] == acoustic['audio_sha256']:
            continue
        if not any(needs_alignment(turn['alignment']) for turn in acoustic['turns']):
            continue
        if model is None:
            model = Qwen3ASRModel.from_pretrained(os.environ['HEARTBEAT_ASR_MODEL'], dtype=torch.bfloat16,
                device_map='cuda:0', max_inference_batch_size=1, max_new_tokens=1536,
                forced_aligner=os.environ['HEARTBEAT_ALIGNER'],
                forced_aligner_kwargs=dict(dtype=torch.bfloat16, device_map='cuda:0'))
        audio, sr = sf.read(path.parent / 'output_media.wav', dtype='float32')
        if sr != SR:
            raise ValueError(f'Unexpected sample rate in {sample}')
        save(destination, repair(model, audio, load(path.parent / 'run.json'), acoustic, np))
        print(f'Realigned {sample}', flush=True)


if __name__ == '__main__':
    main()
