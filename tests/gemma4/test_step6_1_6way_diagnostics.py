"""Quantitative gates for actual saved six-way GPU diagnostic executions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/gemma4'))
from diagnose_6way_teacher_forced import PATHS,RAW_FULL,aggregate,selected_jobs


def rope_table_regression():
    """The repaired native tables must match reference configuration math."""
    import gc
    import torch,_infinilm
    from transformers import Gemma4Config
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
    from test_step5_3_multimodal_e2e import read_device
    model_dir='/data/models/gemma-4-E2B-it'
    config=Gemma4Config.from_pretrained(model_dir,local_files_only=True)
    reference=Gemma4TextRotaryEmbedding(config.text_config).to('cuda')
    elements=0
    for capacity in [512,2048,4096]:
        model=_infinilm.Gemma4ForCausalLM(model_dir+'/config.json',capacity)
        for name,(ptr,shape) in model.rope_table_views().items():
            kind,layer_type=name.split('.',1)
            cos,sin=reference(torch.empty(1,device='cuda',dtype=torch.bfloat16),
                              torch.arange(capacity,device='cuda')[None],layer_type)
            truth=(cos if kind=='cos' else sin)[0].cpu()
            actual=read_device(ptr,shape)
            assert torch.equal(actual,truth),(capacity,name,int((actual!=truth).sum()))
            elements+=actual.numel()
        del model
        gc.collect();torch.cuda.empty_cache()
    print('STEP_6_1_ROPE_TABLES_PASS',elements,flush=True)


def chronological_view_regression():
    import torch,_infinilm
    for slots,heads,dim in [(512,1,256),(1024,8,128),(512,2,512)]:
        first=3*slots+17
        sequence=torch.arange(slots,device='cuda',dtype=torch.int64)
        order=(sequence+first)%slots
        k=(torch.arange(slots*heads*dim,device='cuda',dtype=torch.float32)%31-15).bfloat16().reshape(slots,heads,dim)
        v=(k.float()*.5).bfloat16()
        positions=(first+(sequence-first%slots)%slots).int()
        positions[order[7]]=-1
        out_k=torch.empty_like(k);out_v=torch.empty_like(v);out_pos=torch.empty_like(positions)
        torch.cuda.synchronize()
        _infinilm.gemma4_cache_read_chronological(k.data_ptr(),v.data_ptr(),positions.data_ptr(),out_k.data_ptr(),out_v.data_ptr(),out_pos.data_ptr(),slots,heads,dim,first,slots)
        assert torch.equal(out_k,k[order]) and torch.equal(out_v,v[order])
        assert torch.equal(out_pos,positions[order]) and int(out_pos[7])==-1
        visible=torch.empty(1,slots,device='cuda',dtype=torch.uint8)
        _infinilm.gemma4_multimodal_mask(visible.data_ptr(),1,slots,first+slots-1,0,slots,0,out_pos.data_ptr())
        assert torch.equal(visible.bool()[0],out_pos>=0)
    print('STEP_6_1_CHRONOLOGICAL_KV_VIEW_PASS',flush=True)


def verify(args):
    out=Path(args.output)
    r=json.loads((out/'audit.json').read_text())
    sys.path.insert(0,str(ROOT/'tests/gemma4'))
    rope_table_regression()
    chronological_view_regression()
    paths=PATHS+[RAW_FULL,'HF_FP32_streaming']
    # A report cannot pass on metadata or truncated Top-5 alone: all full
    # vocabulary tensors are reread and the numerical verdict is recomputed.
    from safetensors.torch import load_file
    from diagnose_6way_teacher_forced import classify,metrics,configure
    configure()
    packets={p:load_file(str(out/(p+'.safetensors'))) for p in paths}
    jobs=selected_jobs(args)
    assert {x['case'] for x in r['cases']}=={j[0] for j in jobs}
    assert {'V06','V15','V17','V22'} <= {j[0] for j in jobs}
    assert any(j[0] not in {'V06','V15','V17','V22'} for j in jobs)
    rows={x['case']:x for x in r['cases']}
    for name,step,reference,batch in jobs:
        values={p:packets[p][name+'.after_softcap'] for p in paths}
        assert all(x.shape==(262144,) for x in values.values())
        result=classify(values)
        assert result=={k:rows[name][k] for k in result}
        eq=metrics(values['HF_FP32_streaming'],values['HF_FP32'])
        assert eq['cos_sim']>.999999 and eq['max_abs']<1e-4,(name,'streaming',eq)
        assert result['pairs']['5_vs_6']['cos_sim']>.99998,(name,result)
        assert result['cache_top_pair_margin_difference_ulp']<1,(name,result)
        assert result['verdict'] in ['STRICT_MATCH','BF16_NARROW_MARGIN'],(name,result)
        if result['verdict']=='BF16_NARROW_MARGIN':
            assert result['strict_rc']==1
            assert result['pairs']['5_vs_4']['cos_sim']>.9999
            assert result['fp32_margin_ulp']<=2 or result['fp32_token']==result['native_token']
        for p in paths:
            meta=json.loads((out/(p+'.json')).read_text())
            item=next(x for x in meta['rows'] if x['case']==name)
            assert item['step']==step and item['prefix_gen_ids']==reference['tokens'][:step]
            assert item['top5']==rows[name]['paths'][p]
            if p.startswith('InfiniLM'):
                expected=step+1 if p.endswith('cached') else 1
                assert item['execution']['forward_calls']==expected,(name,p,item['execution'])
                assert item['execution']['fixed_full_geometry']==(p==PATHS[5])
    assert r['confirmed_impl_bugs']==r['unattributed_divergences']==0
    full=r['paths_memory']['HF_FP32'];stream=r['paths_memory']['HF_FP32_streaming']
    assert stream['peak_board_mib']<full['peak_board_mib']
    # Includes the board's 860 MiB baseline, plus actual SDK/allocator memory.
    assert stream['peak_board_mib']<4096,stream
    assert stream['peak_torch_allocated_bytes']<4*1024**3,stream
    stream_meta=json.loads((out/'HF_FP32_streaming.json').read_text())['streaming']
    assert stream_meta['module_calls'] and stream_meta['cpu_model_arithmetic'] is False
    assert stream_meta['staged_peak_bytes']<4*1024**3
    # Audit every current nonmatching endpoint, not just a hardcoded shortlist.
    e2e=json.loads(Path('build/gemma4-step5.3/e2e.json').read_text())
    divergence={x['id'] for x in e2e['rows'] if x.get('divergence') is not None}
    assert divergence <= set(rows),(divergence,set(rows))
    for case in e2e['rows']:
        d=case.get('divergence')
        if d is not None:
            audit=rows[case['id']]
            assert audit['step']==d['step'],(case['id'],'unaudited divergence step')
            assert (audit['hf_token'],audit['native_token'])==(d['hf_token'],d['native_token'])
    assert r['reference_sha256']==hashlib.sha256(Path(args.reference).read_bytes()).hexdigest()
    report=Path(args.report)
    assert report.is_file() and report.with_suffix('.json').is_file()
    print('STEP_6_1_DIAGNOSTICS_PASS',len(rows),'confirmed_impl_bugs=0','unattributed_divergences=0',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='build/gemma4-step6.1/final')
    p.add_argument('--reference',default='build/gemma4-step5.3/reference.json')
    p.add_argument('--packet',default='build/gemma4-step5.3/reference.safetensors')
    p.add_argument('--cases',default='V06@13,V15@7,V17@3,V22@13,V01@0,V07@3,A_LONG_30S@7')
    p.add_argument('--report',default='artifacts/diagnostics/m14_5_divergence_audit_report.md')
    args=p.parse_args()
    verify(args)


if __name__=='__main__':main()
