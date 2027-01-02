"""Offline same-prefix numerical audit. Never changes strict generation gates.

Each path runs in a fresh process. Native FP32 exports are exact expansions of
BF16 outputs, not a claim of FP32 native computation. HF_FP32 is true FP32.
"""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import json
import math
import re
from pathlib import Path
import subprocess
import sys
import threading
import time
import types

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/gemma4'))
sys.path.insert(0, str(ROOT / 'tests/gemma4'))
PATHS = ['HF_FP32', 'HF_BF16_cached', 'HF_BF16_full_sdpa',
         'HF_BF16_full_eager', 'InfiniLM_BF16_cached', 'InfiniLM_BF16_full']
RAW_FULL = 'InfiniLM_BF16_full_raw'
DEFAULT_CASES = 'V06@13,V15@7,V17@3,V22@13,V01@0,V07@3,A_LONG_30S@7'


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def configure():
    torch.set_num_threads(8)
    torch.manual_seed(20260404)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def selected_jobs(args):
    """Accept saved processor tensors, including text/image/audio/mixed batches."""
    ref = json.loads(Path(args.reference).read_text())
    rows = {r['id']: r for r in ref['rows']}
    jobs = []
    seen = set()
    with safe_open(args.packet, framework='pt', device='cpu') as archive:
        for item in args.cases.split(','):
            name, step = item.rsplit('@', 1)
            step = int(step)
            if name in seen:
                raise ValueError('Duplicate case name would overwrite saved tensors: '+name)
            seen.add(name)
            row = rows[name]
            assert 0 <= step < len(row['tokens'])
            pre = name + '.input.'
            batch = {k[len(pre):]: archive.get_tensor(k) for k in archive.keys() if k.startswith(pre)}
            assert batch and batch['input_ids'][0].tolist() == row['input_ids']
            jobs.append((name, step, row, batch))
    return jobs


def extend_batch(batch, prefix):
    result = dict(batch)
    if prefix:
        result['input_ids'] = torch.cat([batch['input_ids'], torch.tensor([prefix], dtype=torch.long)], -1)
        result['attention_mask'] = torch.ones_like(result['input_ids'])
        if 'mm_token_type_ids' in result:
            result['mm_token_type_ids'] = torch.cat([result['mm_token_type_ids'], torch.zeros(1, len(prefix), dtype=torch.long)], -1)
    return result


class DevicePeak:
    """Sample board memory and also read allocator peak, including short peaks."""
    def __enter__(self):
        def smi_mib():
            raw = subprocess.check_output(['mx-smi'], text=True)
            return int(re.search(r'(\d+)\s*/\s*\d+\s*MiB', raw).group(1))
        self.read = smi_mib
        self.baseline = self.read()
        self.peak = self.baseline
        self.stop = threading.Event()
        def poll():
            while not self.stop.wait(.1):
                self.peak = max(self.peak, self.read())
        torch.cuda.reset_peak_memory_stats()
        self.thread = threading.Thread(target=poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        self.peak = max(self.peak, self.read())
        self.stop.set()
        self.thread.join()
        self.allocator_peak = torch.cuda.max_memory_allocated()

    def report(self):
        return dict(baseline_mib=self.baseline, peak_board_mib=self.peak,
                    peak_torch_allocated_bytes=self.allocator_peak)


class StreamingFP32:
    """CPU weight staging; all floating-point model arithmetic executes on GPU.

    Blocks execute their unmodified official forward. Large embedding tables
    stage only referenced weight rows. Vocabulary projection uses GPU panels.
    No full checkpoint or full embedding table is ever made GPU-resident.
    """
    BLOCKS = {'Gemma4TextDecoderLayer', 'Gemma4VisionEncoderLayer', 'Gemma4AudioLayer'}

    def __init__(self, model, vocab_panel=65536):
        self.handles = []
        self.calls = []
        self.vocab_panel = vocab_panel
        self.staged_peak_bytes = 0
        self.attention_panels = 0
        from transformers.models.gemma4 import modeling_gemma4 as hf
        official_attention = hf.eager_attention_forward
        def panel_attention(module, query, key, value, attention_mask, **kwargs):
            if type(module).__name__ != 'Gemma4VisionAttention' or query.shape[-2] <= 4096:
                return official_attention(module, query, key, value, attention_mask, **kwargs)
            assert module.num_key_value_groups == 1
            outputs = []
            for head in range(query.shape[1]):
                mask = attention_mask
                if mask is not None and mask.shape[1] != 1:
                    mask = mask[:,head:head+1]
                output, probabilities = official_attention(module, query[:,head:head+1], key[:,head:head+1], value[:,head:head+1], mask, **kwargs)
                outputs.append(output)
                del probabilities
                self.attention_panels += 1
            return torch.cat(outputs, dim=2), None
        # Process-local diagnostic override only. Each panel uses the original
        # FP32 eager math, all keys/values and the corresponding original mask.
        hf.eager_attention_forward = panel_attention
        for module in model.modules():
            if isinstance(module, torch.nn.Embedding):
                self.embedding(module)
        self.head(model.lm_head)
        self.walk(model, '')

    def embedding(self, module):
        weight = module.weight.detach()
        scale = getattr(module, 'scalar_embed_scale', None)
        class OffloadedEmbeddingWeight(torch.Tensor):
            """Preserve official direct PAD-row access without a full GPU table."""
            @staticmethod
            def __new__(cls, cpu):
                return torch.Tensor._make_subclass(cls, cpu, False)

            def __getitem__(this, key):
                with torch._C.DisableTorchFunctionSubclass():
                    selected = this.as_subclass(torch.Tensor).__getitem__(key)
                return selected.to(device='cuda', dtype=torch.float32)

        module._parameters['weight'] = torch.nn.Parameter(OffloadedEmbeddingWeight(weight), requires_grad=False)
        def forward(this, ids):
            # Index selection on host is checkpoint weight staging, not a CPU
            # embedding/activation fallback. Lookup and scaling occur on GPU.
            unique, inverse = torch.unique(ids.detach().cpu(), sorted=True, return_inverse=True)
            rows = weight.index_select(0, unique.reshape(-1)).to(device='cuda', dtype=torch.float32)
            result = torch.nn.functional.embedding(inverse.to('cuda'), rows)
            if scale is not None:
                result = result * torch.tensor(scale, device='cuda', dtype=torch.float32)
            self.staged_peak_bytes = max(self.staged_peak_bytes, rows.numel() * 4)
            torch.cuda.synchronize()
            return result
        module.forward = types.MethodType(forward, module)
        module._diagnostic_stream_special = True

    def head(self, module):
        weight = module.weight.detach()
        def forward(this, hidden):
            outputs = []
            for start in range(0, len(weight), self.vocab_panel):
                panel = weight[start:start+self.vocab_panel].to(device='cuda', dtype=torch.float32)
                outputs.append(torch.nn.functional.linear(hidden, panel))
                torch.cuda.synchronize()
                self.staged_peak_bytes = max(self.staged_peak_bytes, panel.numel() * 4)
                del panel
            return torch.cat(outputs, -1)
        module.forward = types.MethodType(forward, module)
        module._diagnostic_stream_special = True

    def stage(self, module, name, recurse):
        owners = list(module.modules()) if recurse else [module]
        state = []
        for owner in owners:
            for attr in ['_parameters', '_buffers']:
                for key, value in getattr(owner, attr).items():
                    if value is not None:
                        state.append((owner, attr, key, value))
        if not state:
            return
        size = sum(t.numel()*t.element_size() for _, _, _, t in state)
        self.staged_peak_bytes = max(self.staged_peak_bytes, size)
        def pre(mod, inputs):
            for owner, attr, key, cpu in state:
                gpu = cpu.to('cuda')
                if attr == '_parameters':
                    gpu = torch.nn.Parameter(gpu, requires_grad=False)
                getattr(owner, attr)[key] = gpu
            self.calls.append(name)
        def post(mod, inputs, output):
            torch.cuda.synchronize()
            for owner, attr, key, cpu in state:
                getattr(owner, attr)[key] = cpu
            # Release cached block storage, not just live tensor references.
            torch.cuda.empty_cache()
        self.handles.extend([module.register_forward_pre_hook(pre), module.register_forward_hook(post, always_call=True)])

    def walk(self, module, name):
        if getattr(module, '_diagnostic_stream_special', False):
            return
        block = type(module).__name__ in self.BLOCKS
        self.stage(module, name, block)
        if not block:
            for key, child in module.named_children():
                self.walk(child, name+'.'+key)


def top5(x):
    v, i = x.float().topk(5)
    return dict(selected_token=int(x.argmax()), ids=i.tolist(), logits=v.tolist(),
                top1_top2_margin=float(v[0]-v[1]))


def metrics(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
    return dict(cos_sim=float(torch.dot(a,b)/(a.norm()*b.norm())), max_abs=float((a-b).abs().max()))


def worker(args):
    configure()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    jobs = selected_jobs(args)
    packet, rows = {}, []
    native = args.worker.startswith('InfiniLM')
    stream = args.worker == 'HF_FP32_streaming'
    with DevicePeak() as peak:
        if native:
            from infinilm.models.gemma4.loader import load_multimodal_model
            from infinilm.models.gemma4.multimodal_request import MultimodalRequest
            model, audit = load_multimodal_model(args.model, 2048)
            if args.linear_reference:
                model.set_linear_reference(True)
        else:
            from transformers import Gemma4ForConditionalGeneration
            dtype = torch.float32 if args.worker.startswith('HF_FP32') else torch.bfloat16
            impl = 'sdpa' if args.worker.endswith('sdpa') else 'eager'
            model = Gemma4ForConditionalGeneration.from_pretrained(args.model, local_files_only=True, dtype=dtype,
                attn_implementation={'text_config':impl, 'vision_config':impl, 'audio_config':'eager'}).eval()
            streaming = StreamingFP32(model, args.vocab_panel) if stream else None
            if not stream:
                model.to('cuda')
            precap = []
            model.lm_head.register_forward_hook(lambda mod, inp, output: precap.append(output[0,-1].detach().float().cpu()))
        for name, step, reference, batch in jobs:
            print('DIAGNOSTIC_START', args.worker, name, step, flush=True)
            prefix = reference['tokens'][:step]
            start = time.monotonic()
            with torch.inference_mode():
                if native:
                    request = MultimodalRequest(Path(args.model)/'config.json', batch)
                    result = model.diagnostic_teacher_forced(request.ids, request.mm_types, request.images,
                        request.audios, prefix, args.worker.endswith('cached'), args.worker != RAW_FULL)
                    execution = result.get('execution')
                    before = torch.tensor(result['before_softcap'], dtype=torch.float32)
                    after = torch.tensor(result['after_softcap'], dtype=torch.float32)
                    model.trim_memory(True)
                    model.reset_cache(2048)
                    del request
                else:
                    from hf_common import on_device
                    precap.clear()
                    if args.worker == 'HF_BF16_cached':
                        from transformers import LogitsProcessor
                        class ForcePrefix(LogitsProcessor):
                            def __call__(self, ids, scores):
                                t = ids.shape[-1]-batch['input_ids'].shape[-1]
                                if t < len(prefix):
                                    forced = torch.full_like(scores, -torch.inf)
                                    forced[:,prefix[t]] = 0
                                    return forced
                                return scores
                        inputs = on_device(batch, 'cuda', dtype)
                        result = model.generate(**inputs, max_new_tokens=step+1, do_sample=False, num_beams=1,
                            use_cache=True, output_logits=True, return_dict_in_generate=True, logits_processor=[ForcePrefix()])
                        generated = result.sequences[0,batch['input_ids'].shape[-1]:].tolist()
                        assert generated[:step] == prefix and len(result.logits)==step+1
                        after = result.logits[-1][0].detach().float().cpu()
                    else:
                        inputs = on_device(extend_batch(batch,prefix), 'cuda', dtype)
                        result = model(**inputs, use_cache=False, logits_to_keep=1)
                        after = result.logits[0,-1].detach().float().cpu()
                    before = precap[-1]
                    del result, inputs
            assert before.shape == after.shape == (262144,)
            packet[name+'.before_softcap'] = before.contiguous()
            packet[name+'.after_softcap'] = after.contiguous()
            if not args.worker.startswith('HF_FP32'):
                packet[name+'.before_softcap_bf16'] = before.bfloat16()
                packet[name+'.after_softcap_bf16'] = after.bfloat16()
            row = dict(case=name, step=step, prefix_gen_ids=prefix, top5=top5(after),
                       before_softcap_top5=top5(before), seconds=time.monotonic()-start)
            if native:
                row['execution'] = dict(forward_calls=int(execution[0]), prompt_rows=int(execution[1]),
                                        prefix_rows=int(execution[2]), fixed_full_geometry=bool(execution[3]))
            rows.append(row)
            print('DIAGNOSTIC_RESULT', args.worker, name, json.dumps(row), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        if stream:
            stream_audit = dict(staged_peak_bytes=streaming.staged_peak_bytes, module_calls=streaming.calls,
                                vocab_panel=args.vocab_panel, attention_panels=streaming.attention_panels,
                                vision_head_serial_above=4096, cpu_model_arithmetic=False)
        else:
            stream_audit = None
    save_file(packet, str(out/(args.worker+'.safetensors')))
    write_json(out/(args.worker+'.json'), dict(path=args.worker, rows=rows, memory=peak.report(), streaming=stream_audit))
    print('DIAGNOSTIC_WORKER_PASS',args.worker,peak.report(),flush=True)


def bf16_ulp(value):
    value = abs(float(value))
    if value < 2**-126:
        return 2**-133
    return 2**(math.floor(math.log2(value))-7)


def classify(values):
    fp, hf, eager, cached, full = [values[k] for k in [PATHS[0],PATHS[1],PATHS[3],PATHS[4],PATHS[5]]]
    u, v, f = int(hf.argmax()), int(cached.argmax()), int(fp.argmax())
    ulp = bf16_ulp(max(abs(float(fp[u])),abs(float(fp[v]))))
    fp_margin = abs(float(fp[u]-fp[v]))/ulp
    pairs = {label:metrics(cached,values[p]) for label,p in [('5_vs_6',PATHS[5]),('5_vs_4',PATHS[3]),('5_vs_2',PATHS[1]),('5_vs_1',PATHS[0])]}
    # Compare each path's Top-1/Top-2 margin, and also the SAME signed
    # candidate pair if selection reverses (sorted margins would conceal it).
    ctop=cached.topk(2).values;ftop=full.topk(2).values
    scale=bf16_ulp(max(abs(float(ctop[0])),abs(float(ftop[0]))))
    gap=abs(float((ctop[0]-ctop[1])-(ftop[0]-ftop[1])))/scale
    if int(cached.argmax())!=int(full.argmax()):
        a,b=int(cached.argmax()),int(full.argmax())
        pair_scale=bf16_ulp(max(abs(float(cached[a])),abs(float(cached[b])),abs(float(full[a])),abs(float(full[b]))))
        gap=max(gap,abs(float((cached[a]-cached[b])-(full[a]-full[b])))/pair_scale)
    cache_ok = pairs['5_vs_6']['cos_sim'] > .99998 and gap < 1.
    if not cache_ok:
        verdict='CACHE_BUG'
    elif pairs['5_vs_4']['cos_sim'] <= .9999 or (fp_margin>2 and float(fp[u])>float(fp[v]) and f!=v):
        verdict='IMPL_BUG'
    elif u==v:
        verdict='STRICT_MATCH'
    elif all(pairs[k]['cos_sim']>.9999 for k in ['5_vs_4','5_vs_2','5_vs_1']) and (fp_margin<=2 or f==v):
        verdict='BF16_NARROW_MARGIN'
    else:
        verdict='UNATTRIBUTED'
    return dict(verdict=verdict,hf_token=u,native_token=v,fp32_token=f,fp32_Lu=float(fp[u]),fp32_Lv=float(fp[v]),
        bf16_ulp_M=ulp,fp32_margin_ulp=fp_margin,fp32_top5=top5(fp),pairs=pairs,
        cache_top_pair_margin_difference_ulp=gap,cache_consistent=cache_ok,strict_rc=0 if u==v else 1)


def aggregate(args):
    configure()
    out=Path(args.output)
    paths=PATHS+[RAW_FULL]+(['HF_FP32_streaming'] if args.streaming_fp32 else [])
    packets={p:load_file(str(out/(p+'.safetensors'))) for p in paths}
    summaries={p:json.loads((out/(p+'.json')).read_text()) for p in paths}
    rows=[]
    for name,step,reference,batch in selected_jobs(args):
        values={p:packets[p][name+'.after_softcap'] for p in paths}
        result=classify(values)
        result.update(case=name,step=step,paths={p:top5(values[p]) for p in paths})
        raw_values=dict(values);raw_values[PATHS[5]]=values[RAW_FULL]
        raw=classify(raw_values)
        result['raw_full_comparison']=dict(metrics=raw['pairs']['5_vs_6'],
            cache_margin_difference_ulp=raw['cache_top_pair_margin_difference_ulp'],
            original_cache_gate='PASS' if raw['cache_consistent'] else 'FAIL')
        if args.streaming_fp32:
            result['streaming_equivalence']=metrics(values['HF_FP32_streaming'],values['HF_FP32'])
        rows.append(result)
    report=dict(cases=rows,confirmed_impl_bugs=sum(r['verdict'] in ['CACHE_BUG','IMPL_BUG'] for r in rows),
        unattributed_divergences=sum(r['verdict']=='UNATTRIBUTED' for r in rows),
        paths_memory={p:summaries[p]['memory'] for p in paths},
        reference_sha256=hashlib.sha256(Path(args.reference).read_bytes()).hexdigest(),
        controlled_full_method='User approved: one full forward, every layer recomputed, original prompt block plus single-token prefix blocks; no imported past KV or incremental Decode. Raw matrix full retained separately.',
        strict_thresholds_unchanged=True)
    write_json(out/'audit.json',report)
    target=Path(args.report)
    write_json(target.with_suffix('.json'),report)
    lines=['# M14.5 六路同前缀数值归因报告','',
        'HF_FP32 使用官方 FP32 eager 完整前缀；原生 FP32 表示是 BF16 结果的精确扩展。',
        '所有路径使用同一 Prompt、多模态输入和 HF 教师前缀。严格 RC=1 原样保留。','',
        '路径⑥采用用户批准的单次全前缀重算：逐层按原 Prompt 块和逐 Token 前缀块计算；不调用增量 Decode，不导入过去 KV。原始整矩阵 full 另列为 raw 对照，其原判据 FAIL 保留。','',
        '流式 FP32 仅在当前模型实测；未进行 31B 真实权重验证。','',
        '| 用例 | 步 | HF词 | 原生词 | FP32词 | FP32 Margin ULP | cached/full cos | 内部间距差ULP | 裁决 |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in rows:
        lines.append(f"| {r['case']} | {r['step']} | {r['hf_token']} | {r['native_token']} | {r['fp32_token']} | {r['fp32_margin_ulp']:.9f} | {r['pairs']['5_vs_6']['cos_sim']:.12f} | {r['cache_top_pair_margin_difference_ulp']:.6f} | {r['verdict']} |")
    for r in rows:
        lines.extend(['',f"## {r['case']}@{r['step']}",'','```json',json.dumps({k:v for k,v in r.items() if k!='paths'},ensure_ascii=False,indent=2),'```','',
                      '| 路径 | 选中ID | Top-5 ID | Top-5 Logits |','| --- | --- | --- | --- |'])
        for p,t in r['paths'].items():lines.append(f"| {p} | {t['selected_token']} | {t['ids']} | {t['logits']} |")
    target.write_text('\n'.join(lines)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='/data/models/gemma-4-E2B-it')
    p.add_argument('--cases',default=DEFAULT_CASES)
    p.add_argument('--reference',default='build/gemma4-step5.3/reference.json')
    p.add_argument('--packet',default='build/gemma4-step5.3/reference.safetensors')
    p.add_argument('--output',default='build/gemma4-step6.1/run')
    p.add_argument('--report',default='artifacts/diagnostics/m14_5_divergence_audit_report.md')
    p.add_argument('--worker',choices=PATHS+[RAW_FULL,'HF_FP32_streaming'])
    p.add_argument('--streaming-fp32',action='store_true')
    p.add_argument('--vocab-panel',type=int,default=65536)
    p.add_argument('--aggregate-only',action='store_true')
    p.add_argument('--strict',action='store_true',help='Return RC=1 for any retained strict token mismatch')
    p.add_argument('--linear-reference',action='store_true',help='Offline Ring-vs-linear cache isolation; not a six-way path substitute')
    args=p.parse_args()
    os.chdir(ROOT)
    if args.worker:return worker(args)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if not args.aggregate_only:
        for path in PATHS+[RAW_FULL]+(['HF_FP32_streaming'] if args.streaming_fp32 else []):
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker',path,'--model',args.model,'--cases',args.cases,
                '--reference',args.reference,'--packet',args.packet,'--output',args.output,'--vocab-panel',str(args.vocab_panel)]
            with (out/(path+'.log')).open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    report=aggregate(args)
    if args.strict and any(x['strict_rc'] for x in report['cases']):
        raise SystemExit(1)


if __name__=='__main__':main()
