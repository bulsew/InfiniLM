"""Read safetensors JSON headers only. No torch/safetensors import or data mmap."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import struct
import time


def audit(model_path, buffer_seq_len=None):
    start = time.perf_counter()
    root = Path(model_path)
    config = json.loads((root / 'config.json').read_bytes())
    text = config.get('text_config', config)
    index = root / 'model.safetensors.index.json'
    weight_map = json.loads(index.read_bytes())['weight_map'] if index.exists() else None
    paths = sorted(set(weight_map.values())) if weight_map else ['model.safetensors']
    tensors, files = {}, []
    dtype_count, dtype_bytes = Counter(), Counter()
    sizes = {'BOOL': 1, 'U8': 1, 'I8': 1, 'F8_E4M3': 1, 'F8_E5M2': 1,
             'I16': 2, 'U16': 2, 'BF16': 2, 'F16': 2, 'F32': 4,
             'I32': 4, 'U32': 4, 'I64': 8, 'U64': 8, 'F64': 8}
    for name in paths:
        p = (root / name).resolve()
        assert p.is_relative_to(root.resolve()), name
        with p.open('rb') as f:
            length = f.read(8)
            assert len(length) == 8, f'truncated length: {p}'
            hlen, = struct.unpack('<Q', length)
            assert 0 < hlen <= 100_000_000, hlen
            header = f.read(hlen)
            assert len(header) == hlen, f'truncated header: {p}'
        entries = json.loads(header)
        intervals = []
        for key, meta in entries.items():
            if key == '__metadata__':
                continue
            assert key not in tensors, f'duplicate key: {key}'
            begin, end = meta['data_offsets']
            assert 0 <= begin <= end
            shape = meta['shape']
            assert all(isinstance(x, int) and x >= 0 for x in shape)
            expected = math.prod(shape) * sizes[meta['dtype']]
            assert end - begin == expected, key
            intervals.append((begin, end, key))
            dtype_count[meta['dtype']] += 1
            dtype_bytes[meta['dtype']] += expected
            tensors[key] = {**meta, 'file': name, 'bytes': expected}
        cursor = 0
        for begin, end, key in sorted(intervals):
            assert begin == cursor, f'gap/overlap: {key}'
            cursor = end
        actual = p.stat().st_size
        assert actual == 8 + hlen + cursor, (str(p), actual, 8 + hlen + cursor)
        files.append({'file': name, 'actual_bytes': actual, 'header_len': hlen,
                      'max_data_end': cursor, 'exact_size': True})
    if weight_map:
        assert set(weight_map) == set(tensors)
        assert all(tensors[k]['file'] == v for k, v in weight_map.items())
    layers = []
    types = text['layer_types']
    first_shared = len(types) - text.get('num_kv_shared_layers', 0)
    for i, typ in enumerate(types):
        full = typ == 'full_attention'
        override = text.get('per_layer_config', {}).get(str(i), {})
        rope = text['rope_parameters'][typ]
        layers.append(dict(layer=i, layer_type=typ,
            sliding_window=None if full else text['sliding_window'],
            head_dim=override.get('head_dim', text.get('global_head_dim', 512) if full else text['head_dim']),
            partial_rotary_factor=rope.get('partial_rotary_factor', 1.0),
            theta=rope['rope_theta'],
            attention_k_eq_v=bool(full and text.get('attention_k_eq_v', False)),
            is_kv_shared=i >= first_shared,
            per_layer_input_dim=text.get('hidden_size_per_layer_input', 0),
            enable_moe_block=text.get('enable_moe_block', False)))
    # Explicit downstream planning convention, not an assertion about HF's lazy buffers.
    # Two full-width BF16 cos/sin tables per distinct text layer type at this length.
    seq = buffer_seq_len or text['max_position_embeddings']
    by_type = {row['layer_type']: row for row in layers}
    buffers = [{'name': typ + '_' + fn, 'shape': [seq, row['head_dim']],
                'dtype': 'BF16', 'bytes': seq * row['head_dim'] * 2}
               for typ, row in sorted(by_type.items()) for fn in ['cos', 'sin']]
    experts = [v for k, v in tensors.items() if len(v['shape']) == 3 and '.experts.' in k]
    summary = dict(raw_safetensors_weights=len(tensors), dtype_counts=dict(dtype_count),
        dtype_bytes=dict(dtype_bytes), **{'0d_scalar_count': sum(v['shape'] == [] for v in tensors.values())},
        **{'3d_expert_count': len(experts), '3d_expert_bytes_gib': sum(v['bytes'] for v in experts) / 2**30},
        total_bf16_bytes_gib=dtype_bytes['BF16'] / 2**30,
        precomputed_device_buffers_count=len(buffers),
        precomputed_device_buffers_bytes=sum(v['bytes'] for v in buffers),
        weights_plus_planned_buffers_count=len(tensors) + len(buffers),
        weights_plus_planned_buffers_gib=(sum(dtype_bytes.values()) + sum(v['bytes'] for v in buffers)) / 2**30,
        buffer_estimate_note='Downstream BF16 text RoPE cos/sin tables only, full head width. HF computes cos/sin lazily; KV cache, activations and audio/vision scratch are excluded.',
        elapsed_seconds=time.perf_counter() - start)
    return dict(summary=summary, files=files, layers=layers, planned_buffers=buffers,
                tie_word_embeddings=config.get('tie_word_embeddings', text.get('tie_word_embeddings')),
                vision_config_is_null=config.get('vision_config') is None,
                audio_config_is_null=config.get('audio_config') is None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-path', required=True)
    p.add_argument('--output-json')
    p.add_argument('--buffer-seq-len', type=int)
    p.add_argument('--assert-e2b', action='store_true')
    args = p.parse_args()
    report = audit(args.model_path, args.buffer_seq_len)
    if args.assert_e2b:
        assert report['summary']['0d_scalar_count'] == 928, report['summary']
        assert 9.53 < report['summary']['total_bf16_bytes_gib'] < 9.55
        assert report['summary']['elapsed_seconds'] < 0.5, report['summary']['elapsed_seconds']
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
