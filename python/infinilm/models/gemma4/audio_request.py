"""Reject unsupported audio requests before loading weights or allocating GPU memory."""
import json
from pathlib import Path


def validate_audio_request(config, *, input_ids=None, audio_payload=None):
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text())
    supported = config.get('has_audio_tower', config.get('audio_config') is not None)
    token = config.get('audio_token_id', config.get('effective_token_ids', {}).get('audio_token_id', 258881))
    if not supported and (audio_payload is not None or (input_ids is not None and token in input_ids)):
        raise ValueError('[Gemma4Audio] audio input requested for a model without an audio tower')


def encode_audio(model, features, out, *, valid_frames, stream=0, tower_out=0):
    """Encode already-device-resident features once at the caller's Prefill boundary."""
    return model.encode(features.data_ptr(), out.data_ptr(), features.shape[-2], valid_frames, stream, tower_out)


def generate_checked(model, config, input_ids, *, audio_payload=None, **kwargs):
    validate_audio_request(config,input_ids=input_ids,audio_payload=audio_payload)
    if audio_payload is not None:
        raise ValueError('[Gemma4Audio] encode audio separately before multimodal integration')
    return model.generate(input_ids,**kwargs)


class AudioPrefillState:
    """Own the caller's encoded audio through simulated or external Decode steps."""
    def __init__(self, model):
        self.model = model
        self.embeddings = None

    def prefill(self, features, out, *, valid_frames, stream=0, tower_out=0):
        if self.embeddings is not None:
            raise ValueError('[Gemma4Audio] audio is already encoded for this request')
        encode_audio(self.model, features, out, valid_frames=valid_frames,
                     stream=stream, tower_out=tower_out)
        self.embeddings = out
        return out

    def decode_audio_embeddings(self):
        if self.embeddings is None:
            raise ValueError('[Gemma4Audio] Prefill audio must be encoded before Decode')
        return self.embeddings
