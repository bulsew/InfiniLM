"""Direct native attention calls, exact chunk boundaries and real HF generation."""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import json
from pathlib import Path
import re
import torch
import torch.nn.functional as F
import _infinilm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'build/gemma4-step4.2'


def metric(a, b):
    a, b = a.detach().float().cpu().flatten(), b.detach().float().cpu().flatten()
    return dict(cos_sim=float(F.cosine_similarity(a.double(), b.double(), dim=0)),
                max_abs=float((a-b).abs().max()), finite=bool(torch.isfinite(a).all()))


def reference(q, k, v, window, q_start=0, kv_start=0, positions=None):
    """FP32 QK, FP32 softmax and FP32 PV, with bounded reference memory."""
    T, Q, D = q.shape
    S, K, _ = k.shape
    y = torch.empty_like(q)
    keypos = torch.arange(kv_start, kv_start+S, device='cuda') if positions is None else positions
    for h in range(Q):
        kh, vh = k[:, h//(Q//K)].float(), v[:, h//(Q//K)].float()
        for off in range(0, T, 512):
            qt = q[off:off+512, h].float()
            scores = qt @ kh.T
            qp = torch.arange(q_start+off, q_start+off+len(qt), device='cuda')[:, None]
            visible = (keypos[None] >= 0) & (keypos[None] <= qp)
            if window:
                visible &= qp-keypos[None] < window
            scores.masked_fill_(~visible, -float('inf'))
            probs = torch.softmax(scores, dim=-1).nan_to_num(0.)
            y[off:off+len(qt), h] = (probs @ vh).bfloat16()
    return y


def native(q, k, v, window, unchunked=False, q_start=0, kv_start=0, positions=None, attention=None):
    a = attention or _infinilm.Gemma4EagerAttention()
    y = torch.empty_like(q)
    torch.cuda.synchronize()
    a.run(q.data_ptr(), k.data_ptr(), v.data_ptr(), y.data_ptr(), len(q), len(k), q.shape[1],
          k.shape[1], q.shape[2], q_start, kv_start, window, 1.,
          torch.cuda.current_stream().cuda_stream, 0 if positions is None else positions.data_ptr(), 0, unchunked)
    return y, a.audit()


def fixtures(T, Q, K, D):
    # Unit-normalized Q/K avoids exp overflow; V retains standard normal scale.
    q = (torch.randn(T, Q, D, device='cuda') / D**.5).bfloat16()
    k = (torch.randn(T, K, D, device='cuda') / D**.5).bfloat16()
    v = torch.randn(T, K, D, device='cuda').bfloat16()
    return q, k, v


def ops():
    result = dict(large=[], boundaries=[], decode=[])
    def save(): (OUT/'ops.json').write_text(json.dumps(result, indent=2)+'\n')
    for K, D, W in [(4, 512, 0), (16, 256, 1024)]:
        q, k, v = fixtures(4096, 32, K, D)
        y, audit = native(q, k, v, W)
        ref = reference(q, k, v, W)
        full, full_audit = native(q, k, v, W, unchunked=True)
        assert torch.equal(y.view(torch.int16), full.view(torch.int16))
        assert full_audit['peak_workspace_bytes'] == 2147483648
        m = metric(y, ref)
        row = dict(full_workspace_bytes=full_audit['peak_workspace_bytes'], compression_ratio=8,
                   materialized_bitwise_equal=True, Q=32, K=K, D=D, T=4096, S=4096, window=W, audit=audit, **m)
        result['large'].append(row); save(); print('LARGE_ATTENTION', json.dumps(row), flush=True)
        assert audit['peak_workspace_bytes'] == 268435456 and audit['workspace_bytes'] <= 260*1024**2
        assert audit['zero_copy_gqa'] and audit['kv_expansion_bytes'] == audit['separate_probs_bytes'] == 0
        assert m['cos_sim'] > .99999 and m['finite'], row
        del q, k, v, y, ref, full
        gc.collect(); torch.cuda.empty_cache()
    for D in [256, 512]:
        for G in [8, 2]:
            for W in [512, 1024]:
                for T in [511, 512, 513, 1023, 1024, 1025, 2048, 2560]:
                    q, k, v = fixtures(T, 2*G, 2, D)
                    y, audit = native(q, k, v, W)
                    full, _ = native(q, k, v, W, unchunked=True)
                    ref = reference(q, k, v, W)
                    bitwise = torch.equal(y.view(torch.int16), full.view(torch.int16))
                    diff = float((y.float()-full.float()).abs().max())
                    row = dict(D=D, G=G, W=W, T=T, bitwise_equal=bitwise, chunk_max_abs=diff,
                               audit=audit, **metric(y, ref))
                    result['boundaries'].append(row); save(); print('CHUNK_BOUNDARY', json.dumps(row), flush=True)
                    assert bitwise and diff == 0. and row['cos_sim'] > .99999 and row['finite'], row
                    del q, k, v, y, full, ref
    # Explicit physical Ring and offset linear decode, including fully masked rows.
    for D, G, W in [(256, 8, 512), (512, 2, 1024)]:
        q, k, v = fixtures(W, 2*G, 2, D); q = q[:1].contiguous()
        total = 2*W+19
        chronological = torch.arange(total-W, total, device='cuda', dtype=torch.int32)
        slots = chronological.remainder(W).long()
        pk, pv = torch.empty_like(k), torch.empty_like(v)
        positions = torch.empty(W, device='cuda', dtype=torch.int32)
        pk[slots] = k; pv[slots] = v; positions[slots] = chronological
        y, _ = native(q, pk, pv, W, q_start=total-1, positions=positions)
        ref = reference(q, pk, pv, W, q_start=total-1, positions=positions)
        linear, _ = native(q, k, v, W, q_start=total-1, kv_start=total-W)
        empty_pos = torch.full_like(positions, -1)
        masked, _ = native(q, pk, pv, W, q_start=total-1, positions=empty_pos)
        row = dict(D=D, G=G, W=W, **metric(y, ref), ring_linear=metric(y, linear),
                   all_masked_zero=bool((masked==0).all()))
        result['decode'].append(row); save(); print('DECODE_POSITION', json.dumps(row), flush=True)
        assert row['cos_sim'] > .99999 and row['finite'] and row['all_masked_zero']
    print('STEP_4_2_OPS_PASS', flush=True)


def model_test():
    from infinilm.models import load_model
    from transformers import Gemma4ForConditionalGeneration
    from test_step3_2_layerwise_dense import download
    from test_step4_1_ring_and_shared_kv import Guard
    model, audit = load_model('/data/models/gemma-4-E2B-it', max_seq_len=2560)
    hf = Gemma4ForConditionalGeneration.from_pretrained('/data/models/gemma-4-E2B-it', local_files_only=True,
        dtype=torch.bfloat16, attn_implementation={'text_config':'eager','vision_config':'eager','audio_config':'eager'}).eval().to('cuda')
    suite = json.loads((ROOT/'artifacts/gemma4_golden/E2B/golden_suite_E2B.json').read_text())
    base = next(c for c in suite['cases'] if c['id']=='T01')['prompt_token_ids']
    result = dict(weight_audit=audit, cases=[])
    guard = Guard()
    for length in [511, 512, 513, 1023, 1024, 1025, 1280, 2048]:
        prompt = ([base[0]]+base[1:-4]*(length//len(base[1:-4])+2))[:length]
        model.reset_cursor_only()
        logits = download(model.forward_logits_at_last_token(prompt), [262144])
        ids = torch.tensor([prompt], device='cuda', dtype=torch.int64)
        with torch.inference_mode():
            ref = hf(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].cpu()
            gen = hf.generate(input_ids=ids, max_new_tokens=16, do_sample=False, use_cache=True)
        expected = gen[0, length:].cpu().tolist()
        guard.begin(); actual = model.generate(prompt, 16, [1, 106]); copies = guard.end()
        row = dict(length=length, hf_tokens=expected, native_tokens=actual, exact_token_match=expected==actual,
                   first_logits=metric(logits, ref), copy_audit=copies, workspace=model.attention_workspace_audit())
        for name, tensor in [('native_top5', logits), ('hf_top5', ref)]:
            val, idx = tensor.float().topk(5)
            ulp = torch.nextafter(val.bfloat16(), torch.full_like(val.bfloat16(), float('inf'))).float()-val
            row[name] = dict(token_ids=idx.tolist(), logits=val.tolist(), ulp=ulp.tolist(),
                             top_gap=float(val[0]-val[1]), gap_in_top_ulp=float((val[0]-val[1])/ulp[0]))
        result['cases'].append(row)
        (OUT/'model.json').write_text(json.dumps(result, indent=2)+'\n')
        print('HF_BOUNDARY', json.dumps(row), flush=True)
        assert copies['max_d2h'] == 8 and copies['d2h_bytes'] == len(actual)*8
    assert all(c['exact_token_match'] for c in result['cases']), 'HF eager token mismatch: inspect model.json top5 and ULP gaps'
    del hf, model; gc.collect(); torch.cuda.empty_cache()
    print('STEP_4_2_MODEL_PASS', flush=True)


def source_audit():
    launches = checks = 0
    for path in (ROOT/'csrc/models/gemma4').rglob('*'):
        if not path.is_file(): continue
        text = path.read_text()
        assert not re.search(r'E2B|E4B|31B|26B|INFINI_DEVICE_CPU', text, re.I), path
        if path.suffix == '.maca':
            count = text.count('<<<')
            checked = len(re.findall(r'>>>\s*\([^;]*;\s*GEMMA4_CHECK_KERNEL_LAUNCH\(', text))
            assert count == checked, (path, count, checked)
            launches += count; checks += checked
    result = dict(model_name_matches=0, cpu_matches=0, launch_sites=launches, checked_launch_sites=checks)
    (OUT/'source_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print('SOURCE_AUDIT', json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--part', choices=['ops','model','source','all'], default='all'); args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20260442); torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.use_deterministic_algorithms(True)
    if args.part in ['source','all']: source_audit()
    if args.part in ['ops','all']: ops()
    if args.part in ['model','all']: model_test()
