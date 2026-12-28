"""Small real-format fixtures for the header parser and offline asset contracts."""
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/gemma4'))
from audit_weights_and_configs import audit


def write_tensor(path,key,dtype,shape,size):
    header=json.dumps({key:dict(dtype=dtype,shape=shape,data_offsets=[0,size])}).encode()
    header+=b' '*((-len(header))%8)
    path.write_bytes(struct.pack('<Q',len(header))+header+bytes(size))


def main():
    config=dict(model_type='gemma4',text_config=dict(layer_types=['sliding_attention','full_attention'],
        num_kv_shared_layers=0,head_dim=4,global_head_dim=8,sliding_window=8,max_position_embeddings=16,
        rope_parameters={'sliding_attention':{'rope_theta':10000},'full_attention':{'rope_theta':1e6,'partial_rotary_factor':.25}}))
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);(d/'config.json').write_text(json.dumps(config))
        write_tensor(d/'model.safetensors','scalar','F32',[],4)
        assert audit(d)['summary']['0d_scalar_count']==1
        (d/'model.safetensors').unlink()
        write_tensor(d/'a.safetensors','scalar','F32',[],4)
        write_tensor(d/'b.safetensors','model.layers.0.experts.gate_up_proj','BF16',[1,2,3],12)
        (d/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'scalar':'a.safetensors','model.layers.0.experts.gate_up_proj':'b.safetensors'}}))
        result=audit(d)['summary']
        assert result['raw_safetensors_weights']==2 and result['3d_expert_count']==1
        original=(d/'b.safetensors').read_bytes()
        for bad in [original[:-1],original+b'x']:
            (d/'b.safetensors').write_bytes(bad)
            try:audit(d)
            except AssertionError:pass
            else:raise AssertionError('truncation or trailing byte was accepted')
    print('HEADER_SINGLE_SHARD_TRUNCATION_TRAILING_TESTS_PASS')


if __name__=='__main__':main()
