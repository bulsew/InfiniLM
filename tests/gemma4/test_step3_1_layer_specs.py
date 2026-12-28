"""Compare the native JSON dispatcher with actual official meta-device modules."""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
import argparse
import copy
import gc
import hashlib
import inspect
import json
from pathlib import Path
import re
import struct
import tempfile

import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
import transformers.models.gemma4.modeling_gemma4 as modeling
import transformers.models.gemma4.configuration_gemma4 as configuration
import _infinilm

ROOT = Path(__file__).resolve().parents[2]
MODELS = [('gemma-4-E2B-it', 35), ('gemma-4-E4B-it', 42),
          ('gemma-4-31B-it', 60), ('gemma-4-26B-A4B-it', 30)]


def read_safetensors_header(path):
    # Header-only: no framework load, no mmap of tensor storage and no GPU copy.
    with open(path, 'rb') as file:
        length = struct.unpack('<Q', file.read(8))[0]
        data = file.read(length)
    assert len(data) == length
    return json.loads(data), length + 8


def audit_sources():
    result = {}
    for module in [configuration, modeling]:
        path = Path(inspect.getfile(module))
        lines = path.read_text().splitlines()
        markers = ['class Gemma4TextConfig', 'def __post_init__', 'def kv_sharing_modes',
                   'class Gemma4Config', 'class Gemma4TextMLP', 'class Gemma4TextAttention',
                   'self.scaling =', 'self.vision_tower =', 'self.audio_tower =',
                   'self.per_layer_input_gate =', 'self.enable_moe_block =']
        result[path.name] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            lines=[dict(line=i, source=s.strip()) for i, s in enumerate(lines, 1) if any(m in s for m in markers)])
    return result


def main(args):
    torch.set_num_threads(8)
    output = Path(args.output_json); output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(torch=torch.__version__, ABI=int(torch._C._GLIBCXX_USE_CXX11_ABI),
                  source_audit=audit_sources(), models=[], failures=[])
    baseline_allocated = torch.cuda.memory_allocated()
    assert baseline_allocated == 0
    def save():
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    checks = 0
    def equal(actual, expected, name):
        nonlocal checks
        checks += 1
        if actual != expected:
            report['failures'].append(dict(field=name, actual=actual, expected=expected)); save()
            raise AssertionError(report['failures'][-1])
    native_configs = {}
    for name, expected_layers in MODELS:
        path = Path(args.models_root) / name / 'config.json'
        data = path.read_bytes(); raw = json.loads(data)
        native = _infinilm.gemma4_parse_config(str(path)); native_configs[name] = native
        config = Gemma4Config.from_dict(raw)
        with torch.device('meta'):
            model = Gemma4ForConditionalGeneration(config)
        assert all(p.device.type == 'meta' for p in model.parameters())
        equal(torch.cuda.memory_allocated(), baseline_allocated, name + '.cuda_allocated')
        lm = model.model.language_model; text = config.text_config
        equal(len(lm.layers), expected_layers, name + '.official_layer_count')
        equal(len(native['layer_specs']), len(lm.layers), name + '.native_layer_count')
        equal(native['has_vision_tower'], model.model.vision_tower is not None, name + '.vision')
        equal(native['has_audio_tower'], model.model.audio_tower is not None, name + '.audio')
        for key in native['special_token_ids']:
            equal(native['special_token_ids'][key], getattr(config, key, None), name + '.top.' + key)
        for key in native['text_token_ids']:
            equal(native['text_token_ids'][key], getattr(text, key), name + '.text.' + key)
        equal(native['tie_word_embeddings'], config.tie_word_embeddings, name + '.tie')
        for key in ['hidden_size', 'vocab_size', 'num_hidden_layers', 'intermediate_size',
                    'max_position_embeddings', 'hidden_size_per_layer_input', 'vocab_size_per_layer_input',
                    'hidden_activation', 'rms_norm_eps', 'final_logit_softcapping', 'use_bidirectional_attention']:
            equal(native[key], getattr(text, key), name + '.' + key)
        for key in ['vision_config', 'audio_config']:
            if native[key] is not None:
                for field in ['hidden_size', 'num_hidden_layers', 'num_attention_heads', 'rms_norm_eps',
                              *(['patch_size', 'head_dim', 'num_key_value_heads', 'intermediate_size',
                                 'pooling_kernel_size', 'position_embedding_size', 'use_clipped_linears', 'standardize']
                                if key == 'vision_config' else ['attention_chunk_size', 'attention_context_left',
                                    'attention_context_right', 'attention_logit_cap', 'conv_kernel_size',
                                    'output_proj_dims', 'subsampling_conv_channels', 'use_clipped_linears'])]:
                    equal(native[key][field], getattr(getattr(config, key), field), name + '.' + key + '.' + field)
        producers = {layer.self_attn.layer_type: i for i, layer in enumerate(lm.layers)
                     if layer.self_attn.store_full_length_kv}
        layers = []
        rotary = lm.rotary_emb
        for i, layer in enumerate(lm.layers):
            attn = layer.self_attn; spec = native['layer_specs'][i]
            q_heads = attn.q_proj.out_features // attn.head_dim
            owns = not attn.is_kv_shared_layer
            layer_config = rotary.config.per_layer_config[i]
            rope = layer_config.rope_parameters[attn.layer_type]
            rope_config = rotary.config.per_layer_config[attn.layer_type]
            fn = rotary.compute_default_rope_parameters if rotary.rope_type[attn.layer_type] == 'default' else ROPE_INIT_FUNCTIONS[rotary.rope_type[attn.layer_type]]
            inv_freq, _ = fn(rope_config, device=torch.device('cpu'), layer_type=attn.layer_type)
            active_pairs = int(torch.count_nonzero(inv_freq))
            expected = dict(layer_idx=i, layer_type=attn.layer_type, is_sliding=attn.is_sliding,
                sliding_window=attn.sliding_window, num_q_heads=q_heads,
                num_kv_heads=q_heads // attn.num_key_value_groups, head_dim=attn.head_dim,
                rotary_half_pairs=active_pairs, rope_theta=rope['rope_theta'],
                partial_rotary_factor=rope.get('partial_rotary_factor', 1.), rope_factor=rope.get('factor', 1.),
                rope_type=rotary.rope_type[attn.layer_type], attn_scaling=attn.scaling,
                attention_k_eq_v=attn.use_alternative_attention, owns_kv=owns,
                kv_source_layer_idx=i if owns else producers[attn.layer_type],
                kv_sharing_mode='reuse' if not owns else ('store' if attn.store_full_length_kv else 'none'),
                has_k_proj=hasattr(attn, 'k_proj'), has_v_proj=getattr(attn, 'v_proj', None) is not None,
                ffn_intermediate_size=layer.mlp.gate_proj.out_features,
                has_ple=hasattr(layer, 'per_layer_input_gate'),
                ple_dim=layer.per_layer_input_gate.out_features if hasattr(layer, 'per_layer_input_gate') else 0,
                has_moe=hasattr(layer, 'experts'),
                num_experts=layer.experts.gate_up_proj.shape[0] if hasattr(layer, 'experts') else 0,
                top_k_experts=layer.router.config.top_k_experts if hasattr(layer, 'router') else 0,
                moe_intermediate_size=layer.experts.gate_up_proj.shape[1] // 2 if hasattr(layer, 'experts') else 0,
                hidden_activation=layer.mlp.config.hidden_activation, rms_norm_eps=layer.input_layernorm.eps,
                rotary_first_start=0, rotary_second_start=attn.head_dim // 2)
            for key, value in expected.items(): equal(spec[key], value, f'{name}.layer[{i}].{key}')
            # Verify the actual official rotate_half slicing, including identity dimensions.
            active = (inv_freq != 0).repeat(2).float().reshape(1, 1, -1)
            rotated = modeling.apply_rotary_pos_emb(torch.ones(1, 1, 1, attn.head_dim),
                torch.ones_like(active), active, unsqueeze_dim=2).flatten()
            expected_indices = list(range(spec['rotary_half_pairs'])) + list(range(spec['rotary_second_start'], spec['rotary_second_start'] + spec['rotary_half_pairs']))
            equal(torch.nonzero(rotated != 1).flatten().tolist(), expected_indices, f'{name}.layer[{i}].rotary_indices')
            layers.append(expected)
        summary = dict(model=name, config_path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
            num_layers=len(layers), hidden_size=native['hidden_size'], q_heads=sorted({s['num_q_heads'] for s in layers}),
            kv_heads_by_type={t:sorted({s['num_kv_heads'] for s in layers if s['layer_type']==t}) for t in {s['layer_type'] for s in layers}},
            head_dims=sorted({s['head_dim'] for s in layers}), owned_layers=sum(s['owns_kv'] for s in layers),
            shared_layers=sum(not s['owns_kv'] for s in layers), producers=producers,
            ffn_widths=sorted({s['ffn_intermediate_size'] for s in layers}), ple_dim=native['hidden_size_per_layer_input'],
            has_moe=native['enable_moe_block'], num_experts=native['num_experts'], top_k_experts=native['top_k_experts'],
            moe_intermediate_size=native['moe_intermediate_size'], has_vision_tower=native['has_vision_tower'],
            has_audio_tower=native['has_audio_tower'], layer_specs=layers,
            ignored_checkpoint_prefixes=list(lm._keys_to_ignore_on_load_unexpected))
        report['models'].append(summary); save()
        print('OFFICIAL_META_LAYER_MAPPING_PASS', name, len(layers), flush=True)
        del model, lm, layer, attn, rotary, config
        gc.collect()
    total = sum(m['num_layers'] for m in report['models']); equal(total, 167, 'total_layers')
    # Read physical tensor metadata only, including ABSENCE of shared projections.
    header, header_bytes = read_safetensors_header(Path(args.models_root) / MODELS[0][0] / 'model.safetensors')
    native = native_configs[MODELS[0][0]]; shape_checks = []; physical_presence_mismatches = []
    for spec in native['layer_specs']:
        prefix = f"model.language_model.layers.{spec['layer_idx']}."
        h = native['hidden_size']; d = spec['head_dim']; kv = spec['num_kv_heads']
        expected = {'self_attn.q_proj.weight': [spec['num_q_heads'] * d, h],
                    'self_attn.k_proj.weight': [kv * d, h] if spec['has_k_proj'] else None,
                    'self_attn.v_proj.weight': [kv * d, h] if spec['has_v_proj'] else None,
                    'self_attn.o_proj.weight': [h, spec['num_q_heads'] * d],
                    'mlp.gate_proj.weight': [spec['ffn_intermediate_size'], h],
                    'per_layer_input_gate.weight': [spec['ple_dim'], h] if spec['has_ple'] else None}
        for suffix, shape in expected.items():
            key = prefix + suffix
            actual = header[key]['shape'] if key in header else None
            if shape is None and actual is not None:
                physical_presence_mismatches.append(key)
                # Audit the real redundant tensor without treating absence as PASS.
                equal(actual, [kv * d, h], 'redundant_physical.shape.' + key)
                relative = key.removeprefix('model.language_model.')
                equal(any(relative.startswith(p + '.') for p in report['models'][0]['ignored_checkpoint_prefixes']), True,
                      'official_ignore_prefix.' + key)
            else: equal(actual, shape, 'physical.' + key)
            if actual is not None: equal(header[key]['dtype'], 'BF16', 'physical.dtype.' + key)
            shape_checks.append(dict(key=key, runtime_shape=shape, physical_shape=actual))
    report['physical_header'] = dict(bytes_read=header_bytes, tensor_storage_bytes_read=0,
        checked_layers=35, shape_or_absence_checks=len(shape_checks), tensors=shape_checks,
        original_absence_gate='FAIL' if physical_presence_mismatches else 'PASS',
        acceptance_policy='official_unused_shared_kv (user approved)',
        official_checkpoint_gate='PASS',
        physical_presence_mismatches=physical_presence_mismatches)
    # Whole directory scan, including all earlier source files.
    banned = re.compile(r'E2B|E4B|31B|26B|INFINI_DEVICE_CPU', re.I)
    matches = []
    for path in (ROOT / 'csrc/models/gemma4').rglob('*'):
        if path.is_file():
            for line, text in enumerate(path.read_text().splitlines(), 1):
                if banned.search(text): matches.append(dict(path=str(path), line=line, text=text))
    equal(matches, [], 'production_static_scan')
    report['static_scan'] = dict(model_name_matches=0, cpu_fallback_matches=0)
    # All malformed inputs must be reported as RuntimeError by the native parser.
    raw = json.loads((Path(args.models_root) / MODELS[0][0] / 'config.json').read_text())
    bad = [('corrupt_json', '{bad'), ('wrong_model_type', json.dumps({**raw, 'model_type':'other'}))]
    for name, modify in [
        ('layer_length', lambda j: j['text_config']['layer_types'].pop()),
        ('missing_kv_producer', lambda j: j['text_config'].update(num_kv_shared_layers=34)),
        ('all_shared', lambda j: j['text_config'].update(num_kv_shared_layers=35)),
        ('negative_heads', lambda j: j['text_config'].update(num_attention_heads=-1)),
        ('non_integer_dimension', lambda j: j['text_config'].update(head_dim=256.5)),
        ('invalid_override_source', lambda j: j['text_config'].update(per_layer_config={'20': {'kv_source_layer_idx':99}})),
        ('invalid_partial', lambda j: j['text_config']['rope_parameters']['full_attention'].update(partial_rotary_factor=1.5))]:
        mutated = copy.deepcopy(raw); modify(mutated); bad.append((name, json.dumps(mutated)))
    errors = []
    with tempfile.TemporaryDirectory(prefix='gemma4-config-') as directory:
        for name, content in [('missing_file', None), *bad]:
            path = Path(directory) / (name + '.json')
            if content is not None: path.write_text(content)
            try: _infinilm.gemma4_parse_config(str(path))
            except RuntimeError as error:
                assert '[Gemma4Config]' in str(error)
                errors.append(dict(case=name, error=str(error)))
            else: raise AssertionError('Malformed input accepted: ' + name)
    report['invalid_configs'] = errors
    report['checked_layers'] = total; report['field_assertions'] = checks
    report['cuda_allocated_before'] = baseline_allocated
    report['cuda_allocated_after'] = torch.cuda.memory_allocated()
    equal(report['cuda_allocated_after'], baseline_allocated, 'zero_gpu_allocation')
    save(); print(json.dumps({k:v for k,v in report.items() if k in ['checked_layers','field_assertions','static_scan','cuda_allocated_before','cuda_allocated_after']}, indent=2))
    # The user approved checking physical redundant shapes and the official
    # ignore list separately from absence in the actual runtime modules.
    equal(len(physical_presence_mismatches), 40, 'official_unused_shared_kv_count')
    save()
    print('STEP_3_1_LAYER_SPEC_GATES_PASS', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--models-root', default='/data/models')
    parser.add_argument('--output-json', default='build/gemma4-step3.1/layer_specs.json')
    main(parser.parse_args())
