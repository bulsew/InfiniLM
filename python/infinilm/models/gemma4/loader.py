"""Pointer-based BF16 checkpoint loading; no NumPy conversion or GPU Torch math."""
from pathlib import Path
import json
import re
from safetensors import safe_open
import torch
import _infinilm


def load_model(model_dir, max_seq_len=512):
    model_dir = Path(model_dir)
    model = _infinilm.Gemma4ForCausalLM(str(model_dir/'config.json'), max_seq_len)
    config = _infinilm.gemma4_parse_config(str(model_dir/'config.json'))
    expected = model.expected_weights()
    counts = dict(loaded_text_weights=0, skipped_shared_projections=0,
                  skipped_shared_norms=0, skipped_multimodal=0, skipped_tied_head=0)
    with safe_open(str(model_dir/'model.safetensors'), framework='pt', device='cpu') as archive:
        for name in archive.keys():
            if name in expected:
                tensor = archive.get_tensor(name)
                if tensor.dtype != torch.bfloat16:
                    raise TypeError(f'Expected BF16 checkpoint tensor: {name}: {tensor.dtype}')
                tensor = tensor.contiguous().reshape(expected[name])
                model.allocate_weight_on_device(name, list(tensor.shape))
                model.copy_weight_slice_h2d(name, tensor.data_ptr(), 0, tensor.numel()*tensor.element_size())
                counts['loaded_text_weights'] += 1
            elif name == 'lm_head.weight' and config['tie_word_embeddings']:
                counts['skipped_tied_head'] += 1
            elif name.startswith('model.language_model.layers.'):
                match = re.fullmatch(r'model.language_model.layers\.(\d+)\.self_attn\.(k_proj|v_proj|k_norm|v_norm)\.weight', name)
                if not match or config['layer_specs'][int(match[1])]['owns_kv']:
                    raise ValueError('Unrecognized text checkpoint weight: '+name)
                counts['skipped_shared_projections' if match[2].endswith('proj') else 'skipped_shared_norms'] += 1
            elif name.startswith(('model.vision_tower.', 'model.audio_tower.', 'model.multi_modal_projector.',
                                  'model.embed_vision.', 'model.embed_audio.')):
                counts['skipped_multimodal'] += 1
            else:
                raise ValueError('Unrecognized checkpoint weight: '+name)
    model.assert_all_resident_on_metax0()
    audit = dict(model.audit(), **counts)
    audit['tied_lm_head_alias'] = config['tie_word_embeddings']
    print('GEMMA4_WEIGHT_RESIDENCY', json.dumps(audit), flush=True)
    return model, audit


def load_vision_model(model_dir, tensors=None):
    """Independent vision tower; default text loader retains its text-only contract.

    Optional tensors is a CPU BF16 mapping for deterministic architecture tests.
    Every tensor is copied once by address; scalar buffers expand to shape [1].
    """
    model_dir = Path(model_dir)
    model = _infinilm.Gemma4VisionEncoder(str(model_dir/'config.json'))
    expected = model.expected_weights()
    def copy(name, tensor):
        if tensor.device.type != 'cpu' or tensor.dtype != torch.bfloat16:
            raise TypeError(f'Expected CPU BF16 load source: {name}')
        tensor = tensor.contiguous().reshape(expected[name])
        model.allocate_weight_on_device(name, list(tensor.shape))
        model.copy_weight_slice_h2d(name, tensor.data_ptr(), 0, tensor.numel()*2)
    if tensors is not None:
        if set(tensors) != set(expected):
            raise ValueError('vision tensor keys differ from native expected weights')
        for name in expected:
            copy(name, tensors[name])
    else:
        with safe_open(str(model_dir/'model.safetensors'), framework='pt', device='cpu') as archive:
            missing=set(expected)-set(archive.keys())
            if missing: raise ValueError(f'Missing vision checkpoint tensors: {sorted(missing)}')
            for name in expected:
                copy(name, archive.get_tensor(name))
    audit=model.audit()
    assert audit['weights']['cpu_tensors'] == 0
    return model, audit


def load_audio_model(model_dir):
    """Load the independent audio tower and close the checkpoint tensor ledger."""
    from .audio_request import validate_audio_request
    model_dir=Path(model_dir)
    validate_audio_request(model_dir/'config.json',audio_payload=True)
    model=_infinilm.Gemma4AudioEncoder(str(model_dir/'config.json'))
    expected=model.expected_weights()
    with safe_open(str(model_dir/'model.safetensors'),framework='pt',device='cpu') as archive:
        for name,shape in expected.items():
            tensor=archive.get_tensor(name)
            if tensor.dtype != torch.bfloat16:
                raise TypeError('Expected BF16 audio tensor: '+name)
            tensor=tensor.contiguous().reshape(shape)
            model.allocate_weight_on_device(name,list(tensor.shape))
            model.copy_weight_slice_h2d(name,tensor.data_ptr(),0,tensor.numel()*2)
        keys=set(archive.keys())
    config=_infinilm.gemma4_parse_config(str(model_dir/'config.json'))
    text=_infinilm.Gemma4ForCausalLM(str(model_dir/'config.json'),16)
    text_keys=set(text.expected_weights());del text
    vision=_infinilm.Gemma4VisionEncoder(str(model_dir/'config.json'))
    vision_keys=set(vision.expected_weights());del vision
    remaining=keys-text_keys-vision_keys-set(expected)
    for name in remaining:
        m=re.fullmatch(r'model.language_model.layers\.(\d+)\.self_attn\.(k_proj|v_proj|k_norm|v_norm)\.weight',name)
        if not m or config['layer_specs'][int(m[1])]['owns_kv']:
            raise ValueError('Unaccounted checkpoint tensor: '+name)
    counts=dict(raw=len(keys),text=len(text_keys),vision=len(vision_keys),audio=len(expected),skipped_shared=len(remaining))
    assert sum(counts[k] for k in ['text','vision','audio','skipped_shared'])==counts['raw']
    audit=model.audit();audit['checkpoint_ledger']=counts
    audit['device_clipping_scalars']=sum(k.endswith(('input_min','input_max','output_min','output_max')) for k in expected)
    print('GEMMA4_AUDIO_WEIGHT_RESIDENCY',json.dumps(audit),flush=True)
    return model,audit


def load_multimodal_model(model_dir, max_seq_len=2048):
    """Load every configured tower once, preserving the existing text loader."""
    model_dir=Path(model_dir)
    model=_infinilm.Gemma4ForCausalLM(str(model_dir/'config.json'),max_seq_len)
    model.initialize_multimodal(str(model_dir/'config.json'))
    config=_infinilm.gemma4_parse_config(str(model_dir/'config.json'))
    expected=model.multimodal_expected_weights();skipped=[];loaded=0
    with safe_open(str(model_dir/'model.safetensors'),framework='pt',device='cpu') as archive:
        for name in archive.keys():
            if name in expected:
                t=archive.get_tensor(name)
                if t.dtype!=torch.bfloat16:raise TypeError('Expected BF16 multimodal weight: '+name)
                t=t.contiguous().reshape(expected[name])
                model.allocate_multimodal_weight(name,list(t.shape))
                model.copy_multimodal_weight(name,t.data_ptr(),0,t.numel()*2);loaded+=1
            else:
                m=re.fullmatch(r'model.language_model.layers\.(\d+)\.self_attn\.(k_proj|v_proj|k_norm|v_norm)\.weight',name)
                if name=='lm_head.weight' and config['tie_word_embeddings']:skipped.append(name)
                elif m and not config['layer_specs'][int(m[1])]['owns_kv']:skipped.append(name)
                else:raise ValueError('Unaccounted checkpoint tensor: '+name)
        raw=len(archive.keys())
    if loaded!=len(expected) or loaded+len(skipped)!=raw:raise ValueError('Multimodal checkpoint ledger is incomplete')
    audit=model.multimodal_audit()
    audit['checkpoint_ledger']=dict(raw=raw,active=loaded,skipped_shared=len(skipped),
        text=audit['text']['metax0_tensors'],vision=audit['vision']['weights']['metax0_tensors'] if audit['vision'] else 0,
        audio=audit['audio']['weights']['metax0_tensors'] if audit['audio'] else 0)
    print('GEMMA4_MULTIMODAL_RESIDENCY',json.dumps(audit),flush=True)
    return model,audit
