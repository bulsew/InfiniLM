"""Exercise the installed InfiniLM MACA kernels against real E2B data."""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import ctypes
import gc
import hashlib
import inspect
import json
from pathlib import Path
import re
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
import _infinilm as native

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/gemma4'))


def metrics(actual, reference):
    assert actual.shape == reference.shape
    a, b = actual.detach().float(), reference.detach().float()
    ab, bb = actual.to(torch.bfloat16).contiguous(), reference.to(torch.bfloat16).contiguous()
    # Monotonic signed BF16 code, with signed zeros at the same numerical value.
    def ordered(x):
        raw = x.view(torch.int16).to(torch.int32)
        return torch.where(raw < 0, -32768 - raw, raw)
    ulp = (ordered(ab) - ordered(bb)).abs()
    raw_a = actual.contiguous().view(torch.uint8)
    raw_b = reference.to(actual.dtype).contiguous().view(torch.uint8)
    exact = (raw_a.reshape(-1, actual.element_size()) == raw_b.reshape(-1, actual.element_size())).all(-1)
    return dict(max_abs=float((a - b).abs().max()), max_bf16_ulp=int(ulp.max()),
                bitwise_equal_ratio=int(exact.sum()) / exact.numel(),
                cos_sim=float(F.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0)),
                finite=bool(torch.isfinite(a).all()), elements=actual.numel())


def audit_formulas():
    import transformers
    import transformers.models.gemma4.modeling_gemma4 as module
    path = Path(inspect.getfile(module))
    text = path.read_text()
    selected = {}
    for name in ['Gemma4TextScaledWordEmbedding', 'Gemma4RMSNorm', 'Gemma4ClippableLinear']:
        lines, start = inspect.getsourcelines(getattr(module, name))
        selected[name] = {'first_line': start, 'last_line': start + len(lines) - 1,
                          'source': ''.join(lines)}
    selected['softcap_lines'] = [{'line': i, 'text': line.strip()}
        for i, line in enumerate(text.splitlines(), 1)
        if ('logits = logits /' in line or 'logits = torch.tanh(logits)' in line
            or 'logits = logits *' in line or 'attn_weights = attn_weights / self.softcap' in line
            or 'attn_weights = torch.tanh(attn_weights)' in line or 'attn_weights = attn_weights * self.softcap' in line)]
    return dict(path=str(path), transformers=transformers.__version__,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), implementations=selected)


class Calls:
    def __init__(self):
        self.guard = ctypes.CDLL(None)
        for name in ['step21_guard_begin', 'step21_guard_end', 'step21_guard_d2h_count', 'step21_guard_h2d_count']:
            assert hasattr(self.guard, name), 'Run with metax_copy_guard preloaded'
        self.guard.step21_guard_d2h_count.restype = ctypes.c_uint64
        self.guard.step21_guard_h2d_count.restype = ctypes.c_uint64
        self.counts = {}

    def run(self, name, *args):
        self.guard.step21_guard_begin()
        try:
            getattr(native, name)(*args, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
        finally:
            self.guard.step21_guard_end()
        self.counts[name] = self.counts.get(name, 0) + 1

    def copy_report(self):
        return dict(active=True, device_to_host=self.guard.step21_guard_d2h_count(),
                    host_to_device=self.guard.step21_guard_h2d_count(), calls=self.counts)


def capture_norm_inputs(model_dir, golden, output):
    """Replay the exact Step 1.2 text input; preserve the existing golden file."""
    from transformers import AutoProcessor, Gemma4ForConditionalGeneration
    from hf_common import cases, on_device, prepare
    suite = json.loads((ROOT / 'artifacts/gemma4_golden/E2B/golden_suite_E2B.json').read_text())
    mode = suite['attn_implementation']
    model = Gemma4ForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation={'text_config': mode, 'vision_config': mode, 'audio_config': 'eager'}).eval().to('cuda')
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    batch = prepare(processor, cases()['text'][0], 'text')
    n = batch['input_ids'].shape[1]
    inputs = {k: v[:, :16] for k, v in batch.items()
              if isinstance(v, torch.Tensor) and v.ndim == 2 and v.shape[1] == n}
    assert torch.equal(inputs['input_ids'], golden['text_s16.input_ids'])
    inputs = on_device(inputs, 'cuda', torch.bfloat16)
    captured, hooks = {}, []
    def hook(key):
        def record(mod, args, out):
            captured[key] = dict(x=args[0].detach().cpu().contiguous(), y=out.detach().cpu().contiguous(),
                                 eps=mod.eps, with_scale=mod.with_scale)
        return record
    for idx in suite['micro_selected_layers']:
        layer = model.model.language_model.layers[idx]
        for kind in ['q_norm', 'k_norm', 'v_norm']:
            if hasattr(layer.self_attn, kind):
                hooks.append(getattr(layer.self_attn, kind).register_forward_hook(hook(f'text_s16.layer_{idx}.{kind}')))
        hooks.append(layer.input_layernorm.register_forward_hook(hook(f'text_s16.layer_{idx}.input_layernorm')))
    try:
        with torch.inference_mode():
            result = model(**inputs, use_cache=False)
        assert torch.equal(result.logits.cpu().contiguous().view(torch.uint8),
                           golden['text_s16.logits_after_softcap'].contiguous().view(torch.uint8)), 'Replay final logits changed'
        for key, item in captured.items():
            if key in golden:
                assert torch.equal(item['y'].view(torch.uint8), golden[key].contiguous().view(torch.uint8)), f'Replay differs from original golden: {key}'
        print('OFFICIAL_REPLAY_MATCHES_SAVED_GOLDEN', flush=True)
    finally:
        for h in hooks: h.remove()
    output['replay'] = dict(saved_golden_norm_outputs=sum(k in golden for k in captured),
                            input_layernorm_outputs=sum(k.endswith('input_layernorm') for k in captured),
                            final_logits_bitwise_equal=True, attn_implementation=mode)
    torch.save(captured, ROOT / 'build/gemma4-step2.2/replayed_norm_inputs.pt')
    del result, model, processor, batch, inputs
    gc.collect(); torch.cuda.empty_cache()
    return captured


def main(args):
    torch.manual_seed(20260404); torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    report = {'torch': torch.__version__, 'ABI': int(torch._C._GLIBCXX_USE_CXX11_ABI),
              'native_module': native.__file__, 'formula_audit': audit_formulas(), 'comparisons': [], 'failures': []}
    assert report['ABI'] == 1
    out = Path(args.output_json); out.parent.mkdir(parents=True, exist_ok=True)
    def save(): out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    def record(name, y, reference, exact=False):
        m = dict(case=name, **metrics(y, reference))
        ok = m['finite'] and m['cos_sim'] > .999999 and m['bitwise_equal_ratio'] >= .999 and m['max_bf16_ulp'] <= 1
        if exact: ok = ok and m['max_abs'] == 0 and m['bitwise_equal_ratio'] == 1
        m['status'] = 'PASS' if ok else 'FAIL'
        report['comparisons'].append(m)
        if not ok: report['failures'].append(name)
        print(json.dumps(m), flush=True); save()
    golden = load_file(str(ROOT / 'artifacts/gemma4_golden/E2B/golden_micro_E2B.safetensors'))
    calls = Calls()
    with safe_open(str(Path(args.model_dir) / 'model.safetensors'), framework='pt', device='cpu') as weights:
        # Real vision/audio 0-D weights; CPU scalar reads below are reporting only.
        prefixes = ['model.vision_tower.encoder.layers.0.self_attn.q_proj.',
                    'model.audio_tower.layers.0.feed_forward1.ffw_layer_1.',
                    'model.audio_tower.layers.1.feed_forward1.ffw_layer_1.']
        report['clamp_weights'] = []
        for prefix in prefixes:
            for pair in ['input', 'output']:
                lo = weights.get_tensor(prefix + pair + '_min').to('cuda')
                hi = weights.get_tensor(prefix + pair + '_max').to('cuda')
                assert lo.ndim == hi.ndim == 0 and lo.dtype == hi.dtype == torch.bfloat16
                report['clamp_weights'].append(dict(prefix=prefix, pair=pair, minimum=float(lo), maximum=float(hi), dtype=str(lo.dtype), ndim=lo.ndim))
                x = torch.linspace(-128, 128, 1100003, device='cuda').bfloat16()
                for mode, lower, upper in [('both', lo, hi), ('lower', lo, None), ('upper', None, hi)]:
                    y = torch.empty_like(x)
                    calls.run('gemma4_clamp_0d_bf16', x.data_ptr(), lower.data_ptr() if lower is not None else 0,
                              upper.data_ptr() if upper is not None else 0, y.data_ptr(), x.numel())
                    ref = torch.clamp(x, min=lower, max=upper)
                    record(prefix + pair + '_' + mode, y, ref, exact=True)
        table = weights.get_tensor('model.language_model.embed_tokens.weight').to('cuda')
        report['embedding_scale'] = dict(hidden_dim=table.shape[1],
            sqrt_fp32=float(torch.tensor(table.shape[1] ** .5)),
            rounded_bf16=float(torch.tensor(table.shape[1] ** .5).bfloat16()))
        reference = golden['text_s16.embed_tokens'].to('cuda')
        for dtype in [torch.int32, torch.int64]:
            ids = golden['text_s16.input_ids'].to(device='cuda', dtype=dtype)
            y = torch.empty_like(reference)
            calls.run('gemma4_embedding_scaled_bf16', table.data_ptr(), ids.data_ptr(), y.data_ptr(),
                      ids.numel(), table.shape[0], table.shape[1], dtype == torch.int64)
            record('golden_embedding_' + str(dtype), y, reference, exact=True)
        del table, reference, x, y, ids
        gc.collect(); torch.cuda.empty_cache()
        captured = capture_norm_inputs(args.model_dir, golden, report)
        report['norm_transfer_layouts'] = []
        for key, item in captured.items():
            transferred = item['x'].to('cuda')
            report['norm_transfer_layouts'].append(dict(case=key, shape=list(transferred.shape),
                transferred_strides=list(transferred.stride()), contiguous_before=transferred.is_contiguous()))
            x = transferred.contiguous(); y = torch.empty_like(x)
            assert x.dtype == torch.bfloat16 and x.is_contiguous(), (key, x.dtype, x.stride())
            idx, kind = re.search(r'layer_(\d+)\.(\w+)', key).groups()
            weight = None
            if item['with_scale']:
                suffix = kind + '.weight' if kind == 'input_layernorm' else 'self_attn.' + kind + '.weight'
                weight = weights.get_tensor(f'model.language_model.layers.{idx}.' + suffix).to('cuda')
            ref = golden[key].to('cuda') if key in golden else item['y'].to('cuda')
            calls.run('gemma4_rmsnorm_bf16', x.data_ptr(), weight.data_ptr() if weight is not None else 0,
                      y.data_ptr(), x.numel() // x.shape[-1], x.shape[-1], item['eps'])
            record(key if key in golden else 'official_replay.' + key, y, ref)
        for hidden in [256, 512, 1536, 2560, 2816, 5376, 257, 769]:
            x = torch.randn(17, hidden, device='cuda', dtype=torch.bfloat16)
            for scaled in [True, False]:
                weight = torch.randn(hidden, device='cuda', dtype=torch.bfloat16) if scaled else None
                y = torch.empty_like(x)
                u = x.float(); ref = u * torch.pow(u.square().mean(-1, keepdim=True) + 1e-6, -.5)
                if scaled: ref = ref * weight.float()
                calls.run('gemma4_rmsnorm_bf16', x.data_ptr(), weight.data_ptr() if scaled else 0,
                          y.data_ptr(), x.shape[0], hidden, 1e-6)
                record(f'rmsnorm_hidden_{hidden}_scale_{scaled}', y, ref.bfloat16())
        # Real logits are BF16. Match all three official rounding boundaries.
        raw = golden['text_s16.logits_before_softcap'].to('cuda')
        for cap in [30., 50.]:
            ref = golden['text_s16.logits_after_softcap'].to('cuda') if cap == 30 else torch.tanh(raw / cap) * cap
            y = torch.empty_like(raw)
            calls.run('gemma4_softcap_bf16', raw.data_ptr(), y.data_ptr(), raw.numel(), cap)
            record(f'golden_logits_softcap_{cap}', y, ref)
            y = raw.clone()
            calls.run('gemma4_softcap_bf16', y.data_ptr(), y.data_ptr(), y.numel(), cap)
            record(f'golden_logits_softcap_{cap}_inplace', y, ref)
        for dtype in [torch.bfloat16, torch.float32]:
            x = torch.linspace(-200, 200, 65537, device='cuda').to(dtype)
            for cap in [30., 50.]:
                y = torch.empty_like(x); ref = torch.tanh(x / cap) * cap
                calls.run('gemma4_softcap_bf16' if dtype == torch.bfloat16 else 'gemma4_softcap_f32',
                          x.data_ptr(), y.data_ptr(), x.numel(), cap)
                # FP32 is checked numerically and with its BF16 projection, whose
                # ULP is the precision criterion requested for common kernels.
                if dtype == torch.float32:
                    report.setdefault('f32_softcap', []).append(dict(cap=cap, max_abs_f32=float((y-ref).abs().max())))
                    assert float((y-ref).abs().max()) < 2e-5
                    record(f'audio_softcap_f32_{cap}', y, ref)
                else: record(f'audio_softcap_bf16_{cap}', y, ref)
    # Invalid host metadata must throw before attempting a device launch.
    errors = []
    invalid = [lambda: native.gemma4_softcap_bf16(1, 1, 1, 0., 0),
               lambda: native.gemma4_softcap_f32(1, 1, 1, float('inf'), 0),
               lambda: native.gemma4_rmsnorm_bf16(1, 0, 1, 1, 0, 1e-6, 0),
               lambda: native.gemma4_rmsnorm_bf16(1, 0, 1, 1, 256, -1., 0),
               lambda: native.gemma4_embedding_scaled_bf16(1, 1, 1, 1, 262144, -1, True, 0),
               lambda: native.gemma4_clamp_0d_bf16(1, 0, 0, 1, 1, 0)]
    for function in invalid:
        try: function()
        except (ValueError, RuntimeError) as e: errors.append(str(e))
        else: raise AssertionError('Invalid parameters were silently accepted')
    report['invalid_parameter_errors'] = errors
    source = (ROOT / 'csrc/models/gemma4/kernels/gemma4_common_kernels.maca').read_text()
    launch_count = source.count('<<<'); check_count = source.count('GEMMA4_CHECK_KERNEL_LAUNCH(')
    assert launch_count == check_count == 6
    wrappers = re.findall(r'void (softcap_bf16|softcap_f32|clamp_0d_bf16|rmsnorm_bf16|embedding_scaled_bf16)\([^)]*\)\s*\{([^}]+)\}', source)
    assert len(wrappers) == 6
    assert all(body.rfind('GEMMA4_CHECK_KERNEL_LAUNCH(') > body.rfind('<<<') for _, body in wrappers)
    assert 'INFINI_DEVICE_CPU' not in source
    report['checked_launches'] = dict(launch_sites=launch_count, check_sites=check_count)
    report['copy_guard'] = calls.copy_report()
    assert report['copy_guard']['device_to_host'] == 0 and report['copy_guard']['host_to_device'] == 0
    report['library_paths'] = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                                     if any(lib in line for lib in ['libinfiniops.so', 'libinfinirt.so', 'libinfiniccl.so'])})
    assert len(report['library_paths']) == 3 and all(p.startswith('/data/.infini/lib/') for p in report['library_paths'])
    save()
    assert not report['failures'], report['failures']
    print('STEP_2_2_COMMON_KERNEL_GATES_PASS', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', default='/data/models/gemma-4-E2B-it')
    parser.add_argument('--output-json', default='build/gemma4-step2.2/operators.json')
    main(parser.parse_args())
