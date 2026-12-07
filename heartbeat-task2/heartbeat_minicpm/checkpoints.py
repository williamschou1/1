"""Find a published checkpoint even if interruption left latest.json stale."""
import json
from pathlib import Path
import re
from .common import ROOT, write_json

def resolve_latest(output, repair=False):
    output=Path(output).resolve()
    if output == ROOT or not output.is_relative_to(ROOT):
        raise ValueError('Checkpoint output must stay within this deployment')
    candidates=[]
    for path in output.glob('checkpoint-*'):
        if not re.fullmatch(r'checkpoint-\d+',path.name) or path.resolve().parent != output:
            continue
        required=['state.json','training_state.pt','adapter/adapter_model.safetensors',
                  'adapter/adapter_config.json','adapter/heartbeat_online.json']
        if not all((path/name).is_file() and (path/name).stat().st_size > 0 for name in required):
            continue
        try:
            step=json.loads((path/'state.json').read_text())['state']['global_step']
        except (ValueError,KeyError,TypeError):
            continue
        if step == int(path.name.split('-')[1]):
            candidates.append((step,path))
    if not candidates:
        raise ValueError(f'No complete checkpoint found in {output}')
    latest=max(candidates)[1]
    if repair:
        temporary=output/'latest.json.tmp'
        write_json(temporary,{'checkpoint':latest.name})
        temporary.replace(output/'latest.json')
    return latest
