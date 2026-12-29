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
