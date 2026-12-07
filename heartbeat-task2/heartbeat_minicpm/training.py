"""Checkpoint I/O shared by event-weighted LoRA training and replay."""
import json
import time

from .common import CONFIG, write_json
from .online_data import FORMAT


def attach_adapter(model, path, trainable=False):
    from peft import PeftModel
    metadata = json.loads((path/'heartbeat_online.json').read_text())
    if (metadata['format'] != FORMAT or metadata['model_revision'] != CONFIG['model_revision']
            or metadata['source_commit'] != CONFIG['source_commit']):
        raise ValueError('Online adapter/model/format mismatch')
    manager = PeftModel.from_pretrained(model.llm, str(path), is_trainable=trainable, local_files_only=True)
    model.llm = manager.get_base_model()
    return manager


def save(output, manager, optimizer, scheduler, state, config, signature):
    import torch
    target = output/f'checkpoint-{state["global_step"]:06d}'
    if target.exists():
        raise ValueError('Checkpoint already exists')
    temporary = target.with_name(target.name+'.incomplete')
    # A killed checkpoint write must not prevent a later resume from an older
    # complete checkpoint. Keep the partial files for inspection, then retry.
    if temporary.exists():
        temporary.rename(temporary.with_name(temporary.name+f'.abandoned-{time.time_ns()}'))
    temporary.mkdir()
    manager.save_pretrained(temporary/'adapter', safe_serialization=True, save_embedding_layers=False)
    write_json(temporary/'adapter/heartbeat_online.json', {'format': FORMAT,
               'model_revision': CONFIG['model_revision'], 'source_commit': CONFIG['source_commit'],
               'audio_encoder_trainable': False, 'tts_trainable': False,
               'training_objective': 'causal_streaming_listen_speak_text_turn_end',
               'global_step': state['global_step']})
    write_json(temporary/'state.json', {'state': state, 'config': config, 'signature': signature})
    torch.save({'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()},
               temporary/'training_state.pt')
    temporary.rename(target)
    write_json(output/'latest.json.tmp', {'checkpoint': target.name})
    (output/'latest.json.tmp').replace(output/'latest.json')
    return target
