"""Offline, font-independent images and float32 audio, deterministic bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageDraw

SEED = 20260404
GLYPHS = {
    '0': ['111','101','101','101','111'], '1': ['010','110','010','010','111'],
    '2': ['111','001','111','100','111'], '3': ['111','001','111','001','111'],
    '4': ['101','101','111','001','001'], '5': ['111','100','111','001','111'],
    '6': ['111','100','111','101','111'], '7': ['111','001','010','010','010'],
    '8': ['111','101','111','101','111'], '9': ['111','101','111','001','111'],
    'A': ['010','101','111','101','101'], 'B': ['110','101','110','101','110'],
}


def lettering(draw, text, width, height, color):
    scale = max(1, min(width//(len(text)*4+2), height//7))
    x = (width-(len(text)*4-1)*scale)//2
    y = (height-5*scale)//2
    for char in text:
        for row, line in enumerate(GLYPHS[char]):
            for col, bit in enumerate(line):
                if bit == '1':
                    draw.rectangle([x+col*scale,y+row*scale,x+(col+1)*scale-1,y+(row+1)*scale-1],fill=color)
        x += 4*scale


def picture(path, width, height, number, background, plain=None, detail=False):
    im = Image.new('RGB',(width,height),background)
    d = ImageDraw.Draw(im)
    if plain:
        lettering(d,plain,width,height,(255,255,255) if plain=='A1' else (255,255,0))
    else:
        step = 14 if detail else max(16,min(width,height)//8)
        for x in range(0,width,step):d.line((x,0,x,height-1),fill=(30,30,30),width=1)
        for y in range(0,height,step):d.line((0,y,width-1,y),fill=(30,30,30),width=1)
        d.rectangle((width//20,height//20,width//3,height//3),fill=(255,255,0),outline=(0,0,0),width=3)
        d.ellipse((width*2//3,height//20,width*19//20,height//3),fill=(0,255,255),outline=(0,0,0),width=3)
        d.polygon([(width//10,height*9//10),(width//3,height*2//3),(width//2,height*9//10)],fill=(255,255,255))
        lettering(d,str(number),width,height,(0,0,0))
        for x in range(0,width,step):d.line((x,height-1,x,height-1-max(3,step//3)),fill=(255,255,255),width=2)
    im.save(path,format='PNG',compress_level=9,optimize=False)


def write_audio(root, ident, signal):
    signal = np.asarray(signal,dtype='<f4')
    assert signal.ndim==1 and np.isfinite(signal).all()
    np.save(root/(ident+'.npy'),signal,allow_pickle=False)
    # RIFF IEEE_FLOAT, format 3, mono, 16000 Hz, 32 bits; no timestamps/chunks.
    data = signal.tobytes()
    header = struct.pack('<4sI4s4sIHHIIHH4sI',b'RIFF',36+len(data),b'WAVE',b'fmt ',16,3,1,16000,64000,4,32,b'data',len(data))
    (root/(ident+'.wav')).write_bytes(header+data)
    return dict(id=ident,npy=str(root/(ident+'.npy')),wav=str(root/(ident+'.wav')),
                samples=len(signal),sampling_rate=16000,channels=1,dtype='float32')


def dump(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')


def build(asset_dir, index_dir):
    root, index = Path(asset_dir), Path(index_dir)
    root.mkdir(parents=True,exist_ok=True);index.mkdir(parents=True,exist_ok=True)
    prompts = [
        ('facts_science','为什么月球上的自由落体加速度小于地球？给出近似值与单位。'),
        ('facts_science','At sea level, why does water boil near 100 degrees Celsius? State the pressure assumption.'),
        ('facts_science','区分病毒与细菌，分别说明抗生素是否直接有效。'),
        ('facts_science','Name the SI units of force, energy, and power, and one equation connecting energy and power.'),
        ('code','Write Python stable_unique(items), preserving first occurrence order. Return code only.'),
        ('code','Write C++17 code using std::lower_bound to find the first index with value >= x in a sorted vector.'),
        ('code','Write SQL: from sales(customer_id, amount), select customers whose SUM(amount)>100, ordered by total descending.'),
        ('code','Give a regular expression matching exactly a nonnegative decimal integer without leading zeros, except 0 itself.'),
        ('math','求解 3x+7=22，写出代入检验。'),
        ('math','If f(x)=x^3-2x, compute f\'(2) and state the differentiation rule.'),
        ('math','化简 (a+b)^2-(a-b)^2，并说明展开后的抵消项。'),
        ('math','A fair die is rolled twice. What is the probability that the sum is 7? Give an exact fraction.'),
        ('bilingual','将“他很可能已经走了”翻译为自然英语，保留推测语气。'),
        ('bilingual','Explain in English how “实际的” differs from English “actual”; then give one Chinese example.'),
        ('bilingual','先用中文解释 precision 与 recall 的区别，再用一句英文概括。'),
        ('bilingual','Translate “I used to work here” into Chinese and distinguish it from “I am used to working here”.'),
        ('format','只输出紧凑JSON，键按name,count,ok排序，值分别为测试、3、true；不要代码围栏。'),
        ('format','Output only a Markdown table with columns Symbol and Value, rows pi/3.14 and e/2.72.'),
        ('format','仅输出LaTeX公式，表示从1到n的整数和，不要代码围栏或解释。'),
        ('format','严格原样输出一行，不添加其他内容：中文“引号”、全角：；英文!? — ✅🚀'),
    ]
    dump(index/'prompts_20.json',dict(seed=SEED,cases=[dict(id=f'T{i:02}',category=cat,prompt=q) for i,(cat,q) in enumerate(prompts,1)]))
    dims=[(512,512),(640,480)]*5+[(1344,192),(192,1344),(960,288),(288,960)]+[(560,560)]*4+[(560,560)]*4
    budgets=[n for n in [70,140,280,560,1120] for _ in range(2)]+[1120]*4+[1120]*4+[280]*4
    vision=[]
    for i,((w,h),budget) in enumerate(zip(dims,budgets),1):
        ident=f'V{i:02}';path=root/(ident+'.png')
        bg=[(255,0,0),(0,0,255),(0,200,0)][(i-1)%3]
        if i==19:bg=(255,0,0)
        if i==20:bg=(0,0,255)
        if i==21:bg=(0,200,0)
        if i==22:bg=(0,0,255)
        picture(path,w,h,1 if i==1 else (3 if i==21 else (2 if i==22 else i)),bg,'A1' if i==19 else ('B2' if i==20 else None),detail=15<=i<=18)
        case=dict(id=ident,width=w,height=h,images=[str(path)],max_soft_tokens=budget,
                  prompt='描述图中的大号数字、主要色块与几何图形，并指出横纵方向。')
        if i==12:
            case['preprocess']=dict(integer_upscale=3,resample='nearest',do_resize=False,
                                    source_size=[192,1344],processor_size=[576,4032],
                                    reason='Installed official auto-resize gives 1056 at budget1120. Explicit aspect-preserving 3x input gives exactly 1008 valid pooled tokens.')
        if i in [19,20]:
            case['images']=[str(root/'V19.png'),str(root/'V20.png')]
            case['prompt']='只报告第1张图的底色和字母数字，不要描述第2张。' if i==19 else '分别描述两张图的底色、文字颜色和文字内容。'
        if i in [21,22]:
            case['images']=[str(root/'V01.png'),str(root/'V21.png'),str(root/'V22.png')]
            case['multi_turn']=True
            case['prompt']='依次回顾三张图，按红、绿、蓝背景列出大号数字。' if i==21 else '比较上一张蓝底图和最早的红底图，分别说出数字与共同几何图形。'
        vision.append(case)
    assert len(vision)==22 and len(list(root.glob('*.png')))==22
    dump(index/'vision_22.json',dict(seed=SEED,budget_parameter='images_kwargs.max_soft_tokens',
        asset_policy='22 PNG files; multi-image and multi-turn rows reuse those assets',cases=vision))
    rng=np.random.default_rng(SEED)
    audio=[]
    boundaries=[160,399,400,401,559,560,561,1599,1600,1601]
    for i,n in enumerate(boundaries,1):
        t=np.arange(n,dtype=np.float64)/16000
        a=write_audio(root,f'A_FE_{i:02}',0.2*np.sin(2*np.pi*440*t));a['kind']='frontend_boundary';audio.append(a)
    extra=[np.zeros(16000),rng.standard_normal(16000)*1e-7,np.eye(1,16000,800,dtype=np.float32).ravel()]
    t=np.arange(32000,dtype=np.float64)/16000
    extra.append(0.25*np.sin(2*np.pi*(100*t+0.5*(7500-100)/2*t*t)))
    for i,a in enumerate(extra,11):
        row=write_audio(root,f'A_FE_{i:02}',a);row['kind']=['silence','tiny_noise','unit_impulse_at_800','linear_chirp_100_7500'][i-11];audio.append(row)
    for i,duration in enumerate([2.0,2.5,3.0,4.0],1):
        t=np.arange(int(duration*16000),dtype=np.float64)/16000
        if i==1:
            a=0.3*np.sin(2*np.pi*np.where(t<1,440*t,440+880*(t-1)))
        elif i==2:
            a=np.zeros_like(t)
            for j,(lo,hi) in enumerate([(697,1209),(770,1336),(852,1477),(941,1209)]):
                m=(t>=j*0.6)&(t<j*0.6+0.4);a[m]=0.15*(np.sin(2*np.pi*lo*t[m])+np.sin(2*np.pi*hi*t[m]))
        elif i==3:
            a=np.zeros_like(t)
            for f,amp in [(120,.10),(600,.15),(1200,.08),(2500,.04)]:a+=amp*np.sin(2*np.pi*f*t)
            a*=0.5-0.5*np.cos(2*np.pi*np.minimum(t/duration,1))
        else:
            a=np.zeros_like(t)
            for center in [0.3,0.7,1.1,2.0,2.4,3.2]:a+=0.6*np.exp(-((t-center)/0.012)**2)*np.sin(2*np.pi*300*t)
        row=write_audio(root,f'A_E2E_{i:02}',a);row['kind']=['two_tones','dtmf','vowel_formants','pulse_rhythm'][i-1]
        row['prompt']='描述这段合成音频中的音高变化、节奏和静音，不要臆造说话内容。';audio.append(row)
    t=np.arange(480000,dtype=np.float64)/16000
    a=np.zeros_like(t)
    for start in [0,10,20]:
        m=(t>=start)&(t<start+4);u=t[m]-start;a[m]=0.2*np.sin(2*np.pi*(200*u+0.5*1000*u*u))
        m=(t>=start+5)&(t<start+9);u=t[m]-start-5
        f=np.take([220,330,440,550],np.minimum(u.astype(int),3));a[m]=.15*np.sin(2*np.pi*f*u)+.04*np.sin(4*np.pi*f*u)
    row=write_audio(root,'A_LONG_30S',a);row.update(kind='long_30s',duration_seconds=30.0,prompt='概括这段30秒合成音频的扫频、谐波音阶和静音段。');audio.append(row)
    assert len(audio)==19 and len(list(root.glob('*.wav')))==19 and len(list(root.glob('*.npy')))==19
    dump(index/'audio_cases.json',dict(seed=SEED,sampling_rate=16000,wav_format='IEEE_FLOAT (3), mono float32 little-endian',cases=audio))
    paths=sorted(list(root.glob('*.png'))+list(root.glob('*.wav'))+list(root.glob('*.npy'))+list(index.glob('*.json')))
    manifest={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert len(manifest)==63,len(manifest)
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--asset-dir',default='artifacts/gemma4_benchmarks');p.add_argument('--index-dir',default='tests/gemma4/benchmarks');p.add_argument('--manifest',required=True);a=p.parse_args()
    manifest=build(a.asset_dir,a.index_dir);dump(Path(a.manifest),manifest)
    print('BENCHMARKS_READY',json.dumps(dict(json=3,png=22,audio_groups=19,total_files=len(manifest),seed=SEED)))
