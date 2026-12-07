from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'configs/deployment.json').read_text())
# Executable model code comes from the pinned HF snapshot.
CONFIG['source_commit'] = CONFIG['model_revision']
MODEL = Path(os.environ.get('MINICPM_MODEL_DIR', ROOT / CONFIG['model_dir'])).expanduser().resolve()
TRAIN_DATA = Path(os.environ.get('HEARTBEAT_TRAIN_DATA', ROOT / 'data/train')).expanduser().resolve()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def json_lines(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def require_cuda_and_weights():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: run on the GPU host with NVIDIA devices accessible.')
    index = MODEL / 'model.safetensors.index.json'
    if not index.is_file():
        raise RuntimeError('Model incomplete; download the pinned base model described in README.md.')
    for shard in set(json.loads(index.read_text())['weight_map'].values()):
        if not (MODEL / shard).is_file():
            raise RuntimeError(f'Model shard missing: {shard}')


def load_model(model_dir=MODEL):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True,
        attn_implementation='sdpa', torch_dtype=torch.bfloat16,
        init_vision=False, init_audio=True, init_tts=False).eval().cuda()
    return model, tokenizer
