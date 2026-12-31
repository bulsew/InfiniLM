"""Validate host request metadata and retain device inputs for native Prefill."""
import json
from pathlib import Path
import torch
from .audio_request import validate_audio_request


class MultimodalRequest:
    def __init__(self, config, batch):
        if isinstance(config,(str,Path)):
            config=json.loads(Path(config).read_text())
        ids=batch['input_ids']
        if ids.device.type!='cpu' or ids.ndim!=2 or len(ids)!=1:
            raise ValueError('[Gemma4Multimodal] expected one CPU token-metadata row')
        self.ids=ids[0].tolist()
        validate_audio_request(config,input_ids=self.ids,audio_payload=batch.get('input_features'))
        types=batch.get('mm_token_type_ids')
        self.mm_types=types[0].tolist() if types is not None else []
        self.images=[];self.audios=[];self.device_inputs=[]
        if 'pixel_values' in batch:
            if config.get('vision_config') is None:
                raise ValueError('[Gemma4Multimodal] model has no vision tower')
            for pixels,positions in zip(batch['pixel_values'],batch['image_position_ids']):
                if pixels.device.type!='cpu' or positions.device.type!='cpu':
                    raise ValueError('[Gemma4Multimodal] image preprocessing metadata must be on CPU')
                valid=(positions>=0).all(-1)
                if not valid.any():raise ValueError('[Gemma4Multimodal] empty image')
                width=int(positions[valid,0].max())+1;height=int(positions[valid,1].max())+1
                p=pixels.to(torch.bfloat16).float().to('cuda').contiguous()
                xy=positions.to(device='cuda',dtype=torch.int32).contiguous()
                self.device_inputs.extend([p,xy]);self.images.append([p.data_ptr(),xy.data_ptr(),len(p),width,height])
        if 'input_features' in batch:
            for features,mask in zip(batch['input_features'],batch['input_features_mask']):
                if mask.device.type!='cpu':raise ValueError('[Gemma4Audio] valid length must be host metadata')
                valid=int(mask.sum());f=features.to(device='cuda',dtype=torch.float32).contiguous()
                self.device_inputs.append(f);self.audios.append([f.data_ptr(),len(f),valid])
        image_id=config.get('image_token_id',258880);audio_id=config.get('audio_token_id',258881)
        image_count=sum(x[3]*x[4]//9 for x in self.images)
        audio_count=sum((x[2]+3)//4 for x in self.audios)
        if self.ids.count(image_id)!=image_count or self.ids.count(audio_id)!=audio_count:
            raise ValueError('[Gemma4Multimodal] placeholder count differs from encoder output count')
        torch.cuda.synchronize()

    def prefill(self,model):
        return model.prefill_multimodal(self.ids,self.mm_types,self.images,self.audios)

    def generate(self,model,max_new_tokens=16,eos_token_ids=()):
        return model.generate_multimodal(self.ids,self.mm_types,self.images,self.audios,max_new_tokens,list(eos_token_ids))
