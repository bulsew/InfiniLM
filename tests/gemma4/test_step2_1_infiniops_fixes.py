"""Real GPU tensors passed through a C transport into installed InfiniOps."""
import argparse
import ctypes as C
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F


class View(C.Structure):
    _fields_=[('data',C.c_void_p),('dtype',C.c_int),('ndim',C.c_int),
              ('shape',C.POINTER(C.c_int64)),('strides',C.POINTER(C.c_int64)),('device',C.c_int)]


class Ops:
    def __init__(self, path):
        self.lib=C.CDLL(str(Path(path).resolve()))
        p=C.POINTER(View)
        self.lib.step21_error.restype=C.c_char_p
        self.lib.step21_metax_calls.restype=C.c_uint64
        self.lib.step21_softmax.argtypes=[p,p,C.c_int64,C.c_void_p]
        self.lib.step21_gemm.argtypes=[p,p,p,p,C.c_float,C.c_float,C.c_void_p]
        self.lib.step21_cast.argtypes=[p,p,C.c_void_p]
    def view(self,t):
        assert t.is_cuda and t.device.index==0
        dtypes={torch.float32:0,torch.bfloat16:1,torch.float16:2,torch.int32:3,torch.int64:4}
        shape=(C.c_int64*t.ndim)(*t.shape);strides=(C.c_int64*t.ndim)(*t.stride())
        v=View(t.data_ptr(),dtypes[t.dtype],t.ndim,shape,strides,t.device.index)
        v._keepalive=(t,shape,strides)
        return v
    def check(self,ret):
        if ret:raise RuntimeError(self.lib.step21_error().decode())
    def softmax(self,x,dim=-1):
        y=torch.empty_like(x);a,b=self.view(x),self.view(y)
        self.check(self.lib.step21_softmax(C.byref(a),C.byref(b),dim,torch.cuda.current_stream().cuda_stream));return y
    def gemm(self,a,b,dtype=None,alpha=1.0,beta=0.0,c=None):
        out=torch.empty((*torch.broadcast_shapes(a.shape[:-2],b.shape[:-2]),a.shape[-2],b.shape[-1]),device=a.device,dtype=dtype or a.dtype)
        av,bv,ov=self.view(a),self.view(b),self.view(out);cv=self.view(c) if c is not None else None
        self.check(self.lib.step21_gemm(C.byref(av),C.byref(bv),C.byref(cv) if cv else None,C.byref(ov),alpha,beta,torch.cuda.current_stream().cuda_stream));return out
    def cast(self,x,dtype):
        out=torch.empty_like(x,dtype=dtype);a,b=self.view(x),self.view(out)
        self.check(self.lib.step21_cast(C.byref(a),C.byref(b),torch.cuda.current_stream().cuda_stream));return out


def metrics(actual,expected):
    a,b=actual.float(),expected.float()
    torch.cuda.synchronize()
    finite=bool(torch.isfinite(a).all())
    diff=(a-b).abs()
    return dict(cos_sim=float(F.cosine_similarity(a.flatten().double(),b.flatten().double(),dim=0)),
                max_abs=float(diff.max()),mean_signed_error=float((a-b).mean()),finite=finite)


def main(args):
    torch.manual_seed(20260404);torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    ops=Ops(args.bridge)
    report={'baseline':args.baseline,'device':torch.cuda.get_device_name(0),'softmax':[],
            'gemm':[],'casts':[],'cast_metax_slots':ops.lib.step21_cast_slots()}
    failures=[]
    def gate(ok,name):
        if not ok:failures.append(name)
    with torch.inference_mode():
        for rows,cols in [(32,2048),(16,4096)]:
            x=torch.full((rows,cols),8.,device='cuda',dtype=torch.bfloat16)
            x[torch.arange(rows,device='cuda'),(torch.arange(rows,device='cuda')*127)%cols]=12.
            x[-1].fill_(-float('inf'))
            y=ops.softmax(x)
            expected=torch.softmax(x[:-1].float(),-1).bfloat16()
            m=metrics(y[:-1],expected)
            # Positive BF16 probabilities are monotonic in their 16-bit encoding.
            ulp=(y[:-1].contiguous().view(torch.int16).int()-expected.contiguous().view(torch.int16).int()).abs()
            m.update(shape=[rows,cols],max_bf16_ulp=int(ulp.max()),masked_nonzero=int(torch.count_nonzero(y[-1])),
                     masked_finite=bool(torch.isfinite(y[-1]).all()),masked_nan_count=int(torch.isnan(y[-1]).sum()))
            report['softmax'].append(m)
            gate(m['cos_sim']>.99999 and m['max_bf16_ulp']<=1 and m['masked_nonzero']==0 and m['masked_finite'],f'softmax_{cols}')
        a=torch.randn(128,5376,device='cuda',dtype=torch.bfloat16)*.125
        b=torch.randn(5376,5376,device='cuda',dtype=torch.bfloat16)*.125
        reference=(a.float()@b.float()).bfloat16()
        actual=ops.gemm(a,b)
        m=metrics(actual,reference);m['shape']=[128,5376,5376];report['gemm'].append(m)
        gate(m['cos_sim']>.99999 and m['finite'],'gemm_5376')
        del a,b,actual,reference
        for dtype in [torch.bfloat16,torch.float16]:
            a=torch.randn(2,9,17,device='cuda',dtype=dtype)
            b=torch.randn(2,17,11,device='cuda',dtype=dtype)
            y=ops.gemm(a,b,alpha=.75,beta=0.)
            ref=(.75*(a.float()@b.float())).to(dtype)
            m=metrics(y,ref);m.update(case='batched_alpha_0.75_beta_0',dtype=str(dtype));report['gemm'].append(m)
            gate(m['cos_sim']>.99999 and m['finite'],'batched_'+str(dtype))
        # Compose only installed MetaX GEMM and MetaX Softmax for attention.
        s,d=2048,64
        q=torch.randn(s,d,device='cuda',dtype=torch.bfloat16)*.25
        k=torch.randn(s,d,device='cuda',dtype=torch.bfloat16)*.25
        v=torch.randn(s,d,device='cuda',dtype=torch.bfloat16)*.25
        scores=ops.gemm(q,k.T,alpha=d**-.5)
        probabilities=ops.softmax(scores)
        y=ops.gemm(probabilities,v)
        ref=torch.softmax((q.float()@k.float().T)*d**-.5,-1)@v.float()
        report['attention']=metrics(y,ref)
        gate(report['attention']['cos_sim']>.99998 and report['attention']['finite'],'attention')
        base=torch.linspace(-10,10,4097,device='cuda').bfloat16()
        conversions=[('bf16_to_f32',base,torch.float32),
                     ('f16_to_f32',torch.linspace(-10,10,4097,device='cuda').half(),torch.float32),
                     ('f32_to_f16',torch.linspace(-10,10,4097,device='cuda'),torch.float16),
                     ('f32_to_bf16',torch.linspace(-10,10,4097,device='cuda'),torch.bfloat16)]
        conversions.append(('f32_to_bf16_grid_stride',torch.linspace(-3,3,1100003,device='cuda'),torch.bfloat16))
        conversions.append(('bf16_strided_to_f32',torch.randn(17,33,device='cuda').bfloat16().T,torch.float32))
        integers=[-2147483647,-65537,-257,-1,0,1,127,128,129,255,256,257,65535,65536,16777217,2147483647]
        for dtype in [torch.int32,torch.int64]:
            x=torch.tensor(integers,device='cuda',dtype=dtype)
            if dtype==torch.int64:x=torch.cat((x,torch.tensor([2**40+1,-2**40-1,2**55+2**46,2**40+2**32+1,-2**40-2**32-1],device='cuda',dtype=dtype)))
            for outtype in [torch.float32,torch.bfloat16]:conversions.append((str(dtype)+'_to_'+str(outtype),x,outtype))
        for name,x,dtype in conversions:
            try:
                y=ops.cast(x,dtype);torch.cuda.synchronize()
                expected=x.to(dtype)
                if x.dtype in [torch.int32,torch.int64] and dtype==torch.bfloat16:
                    # Exact integer RNE oracle, including values just above BF16 midpoints.
                    # torch's integer->BF16 may itself round through FP32 on some devices.
                    def integer_bf16_bits(value):
                        sign=0x8000 if value<0 else 0;n=abs(value)
                        if n==0:return sign
                        exponent=n.bit_length()-1
                        shift=exponent-7
                        if shift<=0:rounded=n<<(-shift)
                        else:
                            rounded,remainder=divmod(n,1<<shift)
                            halfway=1<<(shift-1)
                            if remainder>halfway or (remainder==halfway and rounded&1):rounded+=1
                        if rounded==256:rounded=128;exponent+=1
                        return sign|((exponent+127)<<7)|(rounded-128)
                    raw=torch.tensor([integer_bf16_bits(v) for v in x.cpu().tolist()],dtype=torch.uint16)
                    expected=raw.view(torch.bfloat16).to(x.device)
                match=bool(torch.equal(y,expected));report['casts'].append(dict(case=name,exact=match,max_abs=float((y.float()-expected.float()).abs().max())))
                gate(match,name)
            except RuntimeError as e:
                report['casts'].append(dict(case=name,error=str(e)));gate(False,name)
        try:
            back=ops.cast(ops.cast(base,torch.float32),torch.bfloat16)
            report['roundtrip']=dict(bitwise_equal=bool(torch.equal(back.view(torch.int16),base.view(torch.int16))),max_abs=float((back-base).abs().max()))
            gate(report['roundtrip']['bitwise_equal'] and report['roundtrip']['max_abs']==0,'bf16_roundtrip')
        except RuntimeError as e:report['roundtrip']={'error':str(e)};gate(False,'bf16_roundtrip')
    report['metax_calls']=ops.lib.step21_metax_calls()
    guard=C.CDLL(None)
    if hasattr(guard,'step21_guard_d2h_count'):
        guard.step21_guard_d2h_count.restype=C.c_uint64
        guard.step21_guard_h2d_count.restype=C.c_uint64
        report['cast_copy_guard']={'active':True,'device_to_host':guard.step21_guard_d2h_count(),
                                   'host_to_device_metadata':guard.step21_guard_h2d_count()}
        gate(report['cast_copy_guard']['device_to_host']==0,'cast_cpu_copy_fallback')
    else:
        report['cast_copy_guard']={'active':False}
        if not args.baseline:gate(False,'copy_guard_not_preloaded')
    paths=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if 'libinfiniops.so' in line})
    report['library_paths']=paths
    assert paths==['/data/.infini/lib/libinfiniops.so'],paths
    report['failures']=failures
    Path(args.output_json).write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=True)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=True),flush=True)
    if not args.baseline:assert not failures,failures
    print('BASELINE_RECORDED' if args.baseline else 'STEP_2_1_OPERATOR_GATES_PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bridge',default='build/gemma4-step2.1/libstep21_bridge.so')
    p.add_argument('--output-json',required=True);p.add_argument('--baseline',action='store_true')
    main(p.parse_args())
