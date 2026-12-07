"""MiniCPM native duplex replay with the calibrated interruption head."""

import base64
import hashlib
from types import SimpleNamespace

import librosa
import numpy as np
import torch
from transformers import AutoModel

from .artifacts import digest
from .common import MODEL
from .event_data import system_prompt
from .training import attach_adapter


def vector(hidden):
    return torch.nn.functional.normalize(hidden.float(), dim=-1) * hidden.shape[-1] ** .5


def load_yield_head(path, adapter):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['adapter_sha256'] != digest(adapter / 'adapter_model.safetensors'):
        raise ValueError('The interruption head was fitted with a different LoRA adapter')
    return state


class Backend:
    def __init__(self, adapter, head):
        state = load_yield_head(head, adapter)
        self.adapter = adapter
        self.model = AutoModel.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True,
            attn_implementation='sdpa', torch_dtype=torch.bfloat16, init_vision=False, init_audio=True,
            init_tts=True).eval().cuda()
        attach_adapter(self.model, adapter)
        self.model.eval().requires_grad_(False)
        self.duplex = self.model.as_duplex(generate_audio=True, n_timesteps=10)
        self.reference_audio = MODEL / 'assets/HT_ref_audio.wav'
        self.voice, _ = librosa.load(self.reference_audio, sr=16000, mono=True)
        self.weight = state['weight'].to(self.model.device)
        self.bias = state['bias']
        self.threshold = state['threshold']
        self.score = None
        self.end_protocol = None
        self.delegate_disabled_ids = []
        self.config = SimpleNamespace(model_dump=self.config_dict)

    def config_dict(self):
        return dict(backend='MiniCPM-o-4.5 native streaming', adapter=str(self.adapter), decode_mode='greedy',
                    max_new_speak_tokens_per_chunk=20, force_listen_count=0, chunk_ms=1000, sample_rate=16000,
                    vocoder_steps=10, yield_threshold=self.threshold,
                    playback_policy='learned interruption head plus model textless EOS; cancel queued old speech')

    @torch.inference_mode()
    def prepare(self, sample_id, history):
        torch.manual_seed(int(hashlib.sha256(sample_id.encode()).hexdigest()[:8], 16))
        self.system_prompt = system_prompt(history)
        self.model.reset_session()
        self.duplex.prepare(prefix_system_prompt=self.system_prompt, ref_audio=self.voice,
                            prompt_wav_path=str(self.reference_audio))
        torch.cuda.synchronize()

    def prefill(self, pcm):
        decoder = self.duplex.decoder
        feed = decoder.feed
        last_hidden = None

        def observe(*args, **kwargs):
            nonlocal last_hidden
            result = feed(*args, **kwargs)
            if result is not None:
                last_hidden = result[1][0, -1]
            return result

        decoder.feed = observe
        try:
            prefill = self.duplex.streaming_prefill(audio_waveform=pcm)
        finally:
            decoder.feed = feed
        if not prefill['success']:
            raise RuntimeError(str(prefill))
        self.score = None if last_hidden is None else float(vector(last_hidden) @ self.weight + self.bias)

    @torch.inference_mode()
    def step(self, pcm, force_listen=False):
        if force_listen:
            raise RuntimeError('Delegate requests are unsupported in this replay')
        self.prefill(pcm)
        output = self.duplex.streaming_generate(decode_mode='greedy', max_new_speak_tokens_per_chunk=20)
        waveform = output.get('audio_waveform')
        if torch.is_tensor(waveform):
            waveform = waveform.float().cpu().numpy()
        packet = None
        if waveform is not None and not output['is_listen']:
            pcm_24k = np.asarray(waveform, dtype=np.float32).reshape(-1)
            if not np.isfinite(pcm_24k).all():
                raise RuntimeError('Nonfinite speech waveform')
            packet = base64.b64encode(pcm_24k.tobytes()).decode('ascii')
        torch.cuda.synchronize()
        return SimpleNamespace(is_listen=bool(output['is_listen']), end_of_turn=bool(output['end_of_turn']),
            text=output.get('text') or '', audio_data=packet, is_delegate=False, delegate_text=None,
            preferred_listen=False, yield_score=self.score,
            yield_requested=self.score is not None and self.score >= self.threshold)

    def finalize(self):
        pass
