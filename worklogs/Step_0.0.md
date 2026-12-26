# **工作日志：Step 0.0 — 沐曦环境检查、仓库备份、Gemma 4 下载与日志规范**

## **1. 基本信息**

| 字段 | 内容 |
| ---- | -------------------------------------- |
| 所属阶段 | Phase 0（初始化，暂记 M0，项目未提供正式里程碑编号） |
| 执行状态 | 已完成 |
| 运行环境 | Ubuntu 24.04.1 LTS，x86_64 处理器，1 张 MetaX C550 显卡，MACA 开发套件 3.10.2.6，Python 解释器 3.12.11，mxcc 编译器 1.0.0 |
| 前置依赖 | 无前置 Step。已满足容器登录、显卡访问、持久化存储和 GitHub 账户认证条件。 |

## **2. 这一步干了什么（目标与结果摘要）**

- 确认现有容器能访问沐曦显卡。将源码、安装前缀和模型分开放在持久化盘 `/data`，未启动新容器。
- 沿用镜像内的 PyTorch 张量计算库和 Transformers 模型加载库。为项目单独安装下载工具、编译工具和 Python 绑定头文件。
- 从个人 Fork（GitHub 上的个人仓库副本）拉取源码，校验递归子模块的固定提交，并在开发分支保存日志规范和环境恢复脚本。
- 从魔搭下载 Google 的 E2B 指令模型，校验全部 10 个文件。权重内 2,011 个张量均使用 BF16，即 16 位浮点格式 bfloat16。
- 若直接在原环境执行 Step 1.1 的构建检查，调用缺失的命令预计会报 `cmake: command not found` 或 `xmake: command not found`。本步没有编译推理库或执行模型推理。

## **3. 具体怎么干的（按执行顺序逐项记录）**

### **3.1 确认容器、设备、软件和工作盘**

- **目的**：用容器标记和进程信息判断运行位置。mx-smi 是沐曦显卡状态查询程序，df 显示挂载盘的容量和剩余空间。
- **执行命令**：

```bash
uname -m; ls -l /.dockerenv; cat /proc/1/cgroup; ps -p 1 -o comm; mx-smi
ls -ld /opt/{maca*,hpcc*}; for t in mxcc htcc cmake xmake git python3; do command -v "$t" && "$t" --version | head -4; done
df -h | head -30; df -h / /root /data; ls -la /data; ls /opt/maca; echo "$CONDA_PREFIX"; command -v conda; python3 -m pip --version
python3 - <<'PY'
from importlib.metadata import version,PackageNotFoundError
for p in 'torch transformers modelscope safetensors pybind11 Pillow numpy'.split():
 try: print(p,version(p))
 except PackageNotFoundError: print(p,'missing')
import torch
print(torch.__version__,torch.__file__,torch.cuda.is_available(),torch.cuda.get_device_name(0),torch._C._GLIBCXX_USE_CXX11_ABI)
from transformers import Gemma4ForConditionalGeneration
print(Gemma4ForConditionalGeneration)
PY
```

- **涉及文件与改动说明**：只读检查 `/.dockerenv`、`/proc/1/cgroup`、`/opt/maca/Version.txt` 和现有 Python 包。
- **关键参数与决策依据**：`/.dockerenv` 存在，控制组为 `0::/`，进程 1 为 `entrypoint.sh`。驱动 3.100.1，显存占用 860/65536 MiB。平台登录提示明确列出 `/data` 为持久化目录，`/dev/loop7` 总计 196G、可用 186G，超过 100 GB。根文件系统仅余 30G。已具备 MACA，未执行宿主机容器启动检查。未找到备用 HPCC 目录或 htcc 编译器。

### **3.2 创建持久化目录并补齐 Python 包**

- **目的**：INFINI_ROOT 指定 InfiniCore 计算库的安装前缀。venv 是 Python 自带的独立包环境创建程序。
- **执行命令**：

```bash
cat /opt/maca/Version.txt | head; ls /opt/maca/etc; echo "$MACA_PATH $MACA_HOME $LD_LIBRARY_PATH"; ls /etc/profile.d; command -v ssh; ls -l /opt/conda/etc/profile.d/conda.sh
export INFINI_ROOT=/data/.infini; mkdir -p /data/InfiniLM "$INFINI_ROOT" /data/models
python3 -m venv --system-site-packages /data/.venvs/gemma4 && source /data/.venvs/gemma4/bin/activate
python3 -m pip install -U modelscope pybind11 --disable-pip-version-check --progress-bar off > /data/.venvs/gemma4/install.log 2>&1 &
```

- **涉及文件与改动说明**：`/data/InfiniLM` 存源码，`/data/.infini` 预留安装目录，`/data/models` 存权重。`/data/.venvs/gemma4` 安装 ModelScope 1.40.3 下载客户端和 pybind11 3.1.0 绑定工具。
- **关键参数与决策依据**：`--system-site-packages` 允许复用 `/opt/conda` 中的 torch 2.10.0+metax3.10.2.6、transformers 5.24.1、safetensors 0.8.0、Pillow 11.2.1 和 numpy 1.26.4。Gemma4ForConditionalGeneration 是 Gemma 4 条件生成类，原环境已能导入。未升级 Transformers，也未卸载或覆盖 torch。

### **3.3 核实模型与 SSH 身份，启动下载和克隆**

- **目的**：SSH 是用于向 GitHub 认证并传输代码的协议。对照魔搭文件清单与 Google 发布的元数据，避免下载量化版本。
- **执行命令**：

```bash
python3 - <<'PY'
import requests,concurrent.futures
def check(u):
 try:
  r=requests.get(u,timeout=12); print(u,r.status_code)
  if 'repo/files' in u:
   if r.ok and r.json().get('Data'):print([(f['Name'],f['Size'],f.get('Sha256','') if f['Name'].endswith('safetensors') else '') for f in r.json()['Data']['Files']])
   else:print(r.text[:150])
  elif 'meta' in u:print(r.json()['ssh_key_fingerprints'])
  elif r.ok:print([(f['rfilename'], f.get('lfs')) for f in r.json()['siblings'] if f['rfilename'].endswith('safetensors')])
 except Exception as e: print(str(e)[:180])
with concurrent.futures.ThreadPoolExecutor() as ex:list(ex.map(check,['https://www.modelscope.cn/api/v1/models/'+i+'/gemma-4-E2B-it/repo/files?Revision=master&Recursive=true' for i in ['google','LLM-Research']]+['https://api.github.com/meta','https://huggingface.co/api/models/google/gemma-4-E2B-it?blobs=true']))
PY
ssh-keyscan -T 6 -t ed25519 github.com 2>/dev/null | ssh-keygen -lf -
python3 - <<'PY'
import requests
u='https://www.modelscope.cn/models/google/gemma-4-E2B-it/resolve/master/config.json'
r=requests.get(u,timeout=10); print(r.status_code)
c=r.json();print({k:c.get(k) for k in ['architectures','model_type','dtype','quantization_config']},c['text_config'].get('dtype'))
PY
ssh -T -o BatchMode=yes -o ConnectTimeout=10 -o HostKeyAlgorithms=ssh-ed25519 -o StrictHostKeyChecking=accept-new git@github.com; echo "ssh_rc=$?"
export GEMMA4_E2B_DIR=/data/models/gemma-4-E2B-it
mkdir -p /data/.step0
nohup modelscope download --model google/gemma-4-E2B-it --local_dir "$GEMMA4_E2B_DIR" > /data/.step0/download.log 2>&1 </dev/null & dl=$!
nohup git clone --recursive git@github.com:bulsew/InfiniLM.git /data/InfiniLM > /data/.step0/clone.log 2>&1 </dev/null & cl=$!
```

- **涉及文件与改动说明**：`/data/.step0/download.log` 和 `clone.log` 分别保存两个后台任务的输出。GEMMA4_E2B_DIR 指定本地模型目录。
- **关键参数与决策依据**：`google/gemma-4-E2B-it` 返回 200，配置为 `gemma4`、`bfloat16`，无量化配置。备选 `LLM-Research` 路径返回 404。GitHub 公布的 ED25519 主机指纹与连接目标一致，返回 `Hi bulsew! You've successfully authenticated`。该服务不提供交互式 Shell，退出码 1 符合认证成功响应。仅从魔搭下载模型。

### **3.4 补齐构建工具并配置分支**

- **目的**：CMake 和 Xmake 是后续生成并运行编译任务的程序。origin 指向个人备份仓，upstream 指向官方仓。
- **执行命令**：

```bash
cd /data/InfiniLM
(set -e; cd /data/.step0; python3 -m pip install 'cmake>=3.28,<4' --disable-pip-version-check --progress-bar off; curl -fsSL --retry 2 --max-time 120 -o xmake.bundle https://github.com/xmake-io/xmake/releases/download/v3.1.3/xmake-bundle-v3.1.3.linux.x86_64; echo '7bafe5bfde5cd57bc961c4fd6fe1b8bc20b349ee02cdbc9b45d63f44daa621af  xmake.bundle' | sha256sum -c -; install -m 755 xmake.bundle /data/.venvs/gemma4/bin/xmake; xmake --root --version | head -1) >/data/.step0/build-tools.log 2>&1 &
git remote add upstream https://github.com/InfiniTensor/InfiniLM.git && git checkout -b feat/gemma4-metax
mkdir -p worklogs scripts/gemma4
cat >> .gitignore <<'EOF'

# Gemma 4 weights, generated data and temporary logs
artifacts/
*.safetensors
*.bin
*.pt
*.pth
*.wav
*.npy
*.log.*
logs/
*.tmp
*.out

# Keep the recovery script and project records under version control
!/scripts/gemma4/env_setup.sh
!/AGENTS.md
!/worklogs/
!/worklogs/*.md
EOF
git remote -v; git branch --show-current; tail -5 /data/.step0/build-tools.log; tail -4 /data/.step0/clone.log; du -sh .git/modules/third_party/*
(set -e; cd /data/.step0; python3 - <<'PY'
import requests,hashlib,pathlib
r=requests.get('https://api.github.com/repos/xmake-io/xmake/releases/tags/v3.1.3',timeout=15)
a=next(f for f in r.json()['assets'] if f['name']=='xmake-v3.1.3.tar.gz')
res=requests.get(a['browser_download_url'],timeout=60)
res.raise_for_status()
assert 'sha256:'+hashlib.sha256(res.content).hexdigest()==a['digest']
print(a['digest'])
pathlib.Path(a['name']).write_bytes(res.content)
PY
tar xzf xmake-v3.1.3.tar.gz; cd xmake-3.1.3; ./configure --prefix=/data/.venvs/gemma4; make -j4; make install; xmake --root --version) >/data/.step0/xmake-source.log 2>&1 &
```

- **涉及文件与改动说明**：保留 `.gitignore` 的 `build/` 和 `*.log`，追加生成数据、临时日志和脚本例外。新建 `AGENTS.md`，完整写入七节模板、门禁表及每步提交要求。创建 `worklogs/` 和 `scripts/gemma4/`。
- **关键参数与决策依据**：基线 `origin/main` 为 `422b08cb67c3918372e9c3d4696e56f59d73a2d5`。原有 `*.sh` 会排除恢复脚本，因此只放行该路径。CMake 3.31.10 和从官方源码构建的 Xmake 3.1.3 都安装在项目环境。源码先按发布清单验证 SHA-256 文件校验值，再用 4 个并行编译任务构建。

### **3.5 按锁定版本恢复子模块**

- **目的**：子模块是主仓库通过提交编号引用的独立代码仓库。完整拉取本次构建需要的源码并核对固定版本。
- **执行命令**：

```bash
pin_module() {
  local dir=$1 url=$2 sha=$3
  test ! -e "$dir/.git" && git init -q "$dir" && git -C "$dir" remote add origin "$url" && git -C "$dir" fetch --depth=1 origin "$sha" && git -C "$dir" checkout --detach "$sha"
}
for n in json spdlog; do p=third_party/$n; pin_module "$p" "$(git config -f .gitmodules --get submodule.$p.url)" "$(git rev-parse HEAD:$p)" >"/data/.step0/$n.log" 2>&1 & done
python3 - <<'PY' > /data/.step0/core-pins
import requests
a=requests.get('https://api.github.com/repos/InfiniTensor/InfiniCore/git/trees/73955cce5615741c70458bdc5c6aac91d7e721d3?recursive=1',timeout=12).json()
for f in a['tree']:
 if f['type']=='commit': print(f['path'].split('/')[-1],f['sha'])
PY
while read -r n sha; do pin_module "/data/.step0/$n" "https://github.com/InfiniTensor/$n.git" "$sha" > "/data/.step0/$n.log" 2>&1 </dev/null & done </data/.step0/core-pins
pin_module /data/.step0/InfiniCore https://github.com/InfiniTensor/InfiniCore.git "$(git rev-parse HEAD:third_party/InfiniCore)" >/data/.step0/InfiniCore.log 2>&1 &
for p in .ci third_party/ops-transformer; do d=/data/.step0/InfiniOps; pin_module "$d/$p" "$(git -C "$d" config -f .gitmodules --get submodule.$p.url)" "$(git -C "$d" rev-parse HEAD:$p)" >"/data/.step0/${p##*/}.log" 2>&1 & done
mv -T /data/.step0/InfiniCore third_party/InfiniCore
for n in InfiniRT InfiniOps; do test "$(git -C /data/.step0/$n rev-parse HEAD)" = "$(git -C third_party/InfiniCore rev-parse HEAD:submodules/$n)" && mv -T "/data/.step0/$n" "third_party/InfiniCore/submodules/$n"; done
pin_module /data/.step0/CCL-ssh git@github.com:InfiniTensor/InfiniCCL.git "$(git -C third_party/InfiniCore rev-parse HEAD:submodules/InfiniCCL)" >/data/.step0/CCL-ssh.log 2>&1 &
git submodule status --recursive; git -C third_party/InfiniCore/submodules/InfiniOps submodule status; git -C third_party/InfiniCore submodule init; git -C third_party/InfiniCore/submodules/InfiniOps submodule init
git -C /data/.step0/CCL-ssh remote set-url origin https://github.com/InfiniTensor/InfiniCCL.git && test "$(git -C /data/.step0/CCL-ssh rev-parse HEAD)" = "$(git -C third_party/InfiniCore rev-parse HEAD:submodules/InfiniCCL)" && mv -T /data/.step0/CCL-ssh third_party/InfiniCore/submodules/InfiniCCL
```

- **涉及文件与改动说明**：`third_party/InfiniCore` 包含运行时 InfiniRT、算子库 InfiniOps 和通信库 InfiniCCL。InfiniOps 下还有 `.ci` 和 `third_party/ops-transformer`。另两个顶层依赖为 `third_party/json` 和 `third_party/spdlog`。
- **关键参数与决策依据**：`--depth=1` 只取指定提交及其完整工作树，省去历史版本。InfiniOps 将 ops-transformer 的更新策略设为 `none`，已单独取回该提交。未改变 `.gitmodules` 或父仓库记录的版本。

### **3.6 恢复环境并验收模型**

- **目的**：用可重复加载的脚本激活编译环境，通过文件清单、大小、校验值和张量头信息检查模型。
- **执行命令**：

```bash
chmod +x scripts/gemma4/env_setup.sh
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
python3 -u /data/.step0/verify.py
cd "$GEMMA4_E2B_DIR"
sha256sum model.safetensors
cd /data/InfiniLM
```

- **涉及文件与改动说明**：`scripts/gemma4/env_setup.sh` 激活 Conda 基础环境和项目 venv，按镜像配置设置 MACA_PATH、MACA_CLANG_PATH、PATH、LIBRARY_PATH 和运行时动态库搜索路径 LD_LIBRARY_PATH。`_gemma4_prepend` 避免重复添加目录。`/data/.step0/verify.py` 是仓库外的验收脚本，源码见第 5 节。
- **关键参数与决策依据**：使用 `source` 让变量在当前 Bash 进程中生效。恢复脚本没有登录信息。`safe_open` 读取权重文件头并校验数据范围，不把完整权重载入显存。实测 9.54291 GiB，目标 9.5–10 GiB。

### **3.7 提交和备份**

- **目的**：只保存四份项目文件，并把本地开发分支关联到个人仓库。
- **执行命令**：

```bash
git add -- .gitignore AGENTS.md scripts/gemma4/env_setup.sh worklogs/Step_0.0.md
git diff --cached --check && git diff --cached --stat
git ls-files --stage .gitignore AGENTS.md scripts/gemma4/env_setup.sh worklogs/Step_0.0.md
git commit -m "chore(gemma4): prepare MetaX environment and Step 0.0 worklog"
git push -u origin feat/gemma4-metax
```

- **涉及文件与改动说明**：`worklogs/Step_0.0.md` 记录本步操作、测试和故障。用显式文件名单限制暂存范围。
- **关键参数与决策依据**：`-u` 为开发分支设置远程跟踪关系。提交后通过第 5 节的命令比对远端提交号，不在本次提交内预填自身哈希。

## **4. 文件变更清单**

| 文件路径 | 操作类型（新建/修改/删除） | 作用说明 |
| ----- | -------------- | ---- |
| `/data/InfiniLM/.gitignore` | 修改 | 排除模型、构建输出、音频、数组和临时日志，保留恢复脚本与文档 |
| `/data/InfiniLM/AGENTS.md` | 新建 | 保存每步必须遵循的日志、提交和推送规范 |
| `/data/InfiniLM/scripts/gemma4/env_setup.sh` | 新建 | 恢复 Python 环境、编译器和模型路径，权限 755 |
| `/data/InfiniLM/worklogs/Step_0.0.md` | 新建 | 本步工作日志 |
| `/data/InfiniLM/.git/config`、`third_party/` | 新建 | 本地远程地址及依赖检出，未更新仓库中的依赖指针 |
| `/data/.infini/` | 新建 | 仅创建安装前缀，尚未安装 InfiniCore |
| `/data/.venvs/gemma4/` | 新建 | 独立 Python 环境、构建工具和安装日志 |
| `/data/models/gemma-4-E2B-it/` | 新建 | 完整模型快照，保存在仓库外 |
| `/data/.step0/` | 新建 | 诊断日志、Xmake 源码和构建产物、临时检出、验收脚本 |

## **5. 验收测试与定量门禁核对**

- **验证命令**：

```bash
uname -m; ls -l /.dockerenv; cat /proc/1/cgroup; ps -p 1 -o comm
mx-smi; cat /opt/maca/Version.txt; mxcc --version; git --version; python3 --version
df -h / /root /data; ls -ld /data/{InfiniLM,.infini,models}
git remote -v; git branch --show-current
git check-ignore build/a artifacts/a a.safetensors a.bin a.pt a.pth a.wav a.npy a.log a.log.1 logs/a a.tmp | wc -l
git check-ignore --no-index AGENTS.md worklogs/Step_0.0.md scripts/gemma4/env_setup.sh; echo "exempt_rc=$?"
bash -n scripts/gemma4/env_setup.sh && test -x scripts/gemma4/env_setup.sh
env -i HOME=/root PATH=/usr/bin:/bin bash --noprofile --norc <<'SH'
set -e
source scripts/gemma4/env_setup.sh
source scripts/gemma4/env_setup.sh
echo "$INFINI_ROOT $GEMMA4_E2B_DIR $MACA_PATH $VIRTUAL_ENV"
echo "$LD_LIBRARY_PATH"
command -v mxcc python3 modelscope
cmake --version | head -1
xmake --root --version | head -1
python3 -m pip check
python3 - <<'PY'
import os,torch,transformers
from transformers import Gemma4ForConditionalGeneration,AutoConfig
from importlib.metadata import version
for p in 'torch transformers modelscope safetensors pybind11 Pillow numpy'.split(): print(p,version(p))
print(torch.__file__,torch.cuda.is_available(),torch.cuda.get_device_name(0),torch._C._GLIBCXX_USE_CXX11_ABI)
print(Gemma4ForConditionalGeneration.__name__,AutoConfig.from_pretrained(os.environ['GEMMA4_E2B_DIR'],local_files_only=True).model_type)
assert torch.__version__=='2.10.0+metax3.10.2.6' and torch.cuda.is_available()
PY
SH
echo "env_rc=$?"
git submodule absorbgitdirs
git submodule sync --recursive
git submodule update --init --recursive
git submodule status --recursive
git submodule foreach --recursive 'test "$(git rev-parse HEAD)" = "$sha1" && test -z "$(git status --porcelain)" && git fsck --connectivity-only --no-dangling'
echo "submodule_rc=$?"
git submodule status --recursive | wc -l
git status -sb
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
python3 -u /data/.step0/verify.py
cd "$GEMMA4_E2B_DIR"
sha256sum model.safetensors
cd /data/InfiniLM
git status -sb
git rev-parse HEAD
git ls-remote origin refs/heads/feat/gemma4-metax
test "$(git rev-parse HEAD)" = "$(git ls-remote origin refs/heads/feat/gemma4-metax | cut -f1)" && echo REMOTE_OK
```

验收脚本 `/data/.step0/verify.py` 的实际内容如下。SHA-256 是用于逐字节核对文件的摘要算法。固定值取自 Google 发布的权重文件元数据。

```python
import hashlib, json, os, collections
from pathlib import Path
from safetensors import safe_open
import requests
d = Path(os.environ['GEMMA4_E2B_DIR'])
u = 'https://www.modelscope.cn/api/v1/models/google/gemma-4-E2B-it/repo/files'
r = requests.get(u, params={'Revision':'master','Recursive':'true'},timeout=30)
r.raise_for_status()
files = [f for f in r.json()['Data']['Files'] if f['Type'] == 'blob']
print('manifest',len(files))
assert files
for f in files:
    p = d / f['Path']
    assert p.is_file() and p.stat().st_size == f['Size'] > 0, p
    with p.open('rb') as h:
        digest = hashlib.file_digest(h,'sha256').hexdigest()
    print(p.name,p.stat().st_size,digest if p.suffix=='.safetensors' else '')
    if f.get('Sha256'): assert digest == f['Sha256'], p
    if p.name == 'model.safetensors':
        assert digest == '2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550'
for name in ['config.json','tokenizer.json','tokenizer_config.json','processor_config.json']:
    json.loads((d/name).read_bytes())
c = json.loads((d/'config.json').read_bytes())
print(c['model_type'],c['dtype'],c['architectures'])
assert c['model_type']=='gemma4' and c['dtype']=='bfloat16' and not c.get('quantization_config')
bad = [str(p) for p in d.rglob('*') if p.is_file() and (p.stat().st_size==0 or '.incomplete' in p.name)]
weights = list(d.rglob('*.safetensors'))
size = sum(p.stat().st_size for p in weights)
print('bad',bad,'weights',len(weights),'bytes',size,'GiB',round(size/2**30,6))
assert not bad and len(weights)==1 and 9.5<=size/2**30<=10
with safe_open(weights[0],framework='pt',device='cpu') as f:
    counts = collections.Counter(f.get_slice(k).get_dtype() for k in f.keys())
    print('dtypes',counts)
    assert counts['BF16']>0
print('MODEL_OK')
```

- **门禁核对表**：

| 序号 | 验收项 | 目标标准 | 实测结果（附关键原始输出） | 结论 |
| -- | --- | ---- | ------------- | ----------- |
| 1 | 容器和设备 | 原容器可见 C550 | `0::/`，`Attached GPUs : 1`，`MetaX C550`，`Available`，`860/65536 MiB` | PASS |
| 2 | 工作盘 | 持久化且可用 ≥100 GB | `/dev/loop7 196G 36K 186G 1% /data`，完成下载后可用 176G | PASS |
| 3 | 编译及版本管理 | 命令可执行 | `mxcc version 1.0.0 (a4e493749b)`，`cmake version 3.31.10`，`xmake v3.1.3+20261226`，`git version 2.43.0` | PASS |
| 4 | Python 及显卡 | 保留沐曦库和设备可见性 | `/opt/conda/lib/python3.12/site-packages/torch/__init__.py`，`2.10.0+metax3.10.2.6`，`True MetaX C550 True`，末项表示 C++ 标准库二进制接口 ABI 为 1 | PASS |
| 5 | 依赖与模型类 | 依赖完整，离线配置可读 | `No broken requirements found.`，`Gemma4ForConditionalGeneration gemma4` | PASS |
| 6 | GitHub 与远程配置 | 账户、地址和分支符合要求 | `Hi bulsew!`，`origin git@github.com:bulsew/InfiniLM.git`，`upstream https://github.com/InfiniTensor/InfiniLM.git`，`feat/gemma4-metax` | PASS |
| 7 | 子模块 | 逐项匹配且工作树干净 | `8`，`submodule_rc=0`。InfiniCore 73955cc、InfiniCCL 41d3cd0、InfiniOps 664ad7a、.ci b45d360、ops-transformer e1e99f4、InfiniRT d648fe2、json 5ed0709、spdlog 88a0e07 | PASS |
| 8 | 忽略规则 | 12 个示例命中，3 个例外均可跟踪 | `12`，排除项查询无输出且 `exempt_rc=1` | PASS |
| 9 | 模型文件 | 10 个文件与清单一致，配置可解析 | `manifest 10`，config.json 4954 B，tokenizer.json 32155733 B，tokenizer_config.json 3082 B，processor_config.json 1689 B | PASS |
| 10 | 权重 | gemma4、BF16、9.5–10 GiB、无残缺 | `bad [] weights 1 bytes 10246621918 GiB 9.54291`，`dtypes Counter({'BF16': 2011})`，`MODEL_OK` | PASS |
| 11 | 文件摘要 | 本地、魔搭和 Google 三方一致 | `2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550` | PASS |
| 12 | 环境恢复 | 脚本可执行，干净环境中可重复加载 | `755 scripts/gemma4/env_setup.sh`，两次加载后 `env_rc=0` | PASS |

## **6. 遇到的问题与解决记录**

- **报错现象**：连接算力平台时，客户端提示 `server gave bad signature for RSA key 0: incorrect signature`。
- **直接原因**：客户端未能验证服务器提供的附加 RSA 主机密钥证明。平台端原因未确认。
- **处理方法**：未关闭主机密钥检查。原 SSH 会话正常建立，未采信该附加密钥。此告警仍待平台侧核实。GitHub 的主机指纹另行核对，认证通过。

- **报错现象**：远端读取 Google 发布页元数据时出现 `ConnectTimeoutError`。
- **直接原因**：容器到外部元数据接口连接超时。魔搭的 Google 模型清单正常返回 200。
- **处理方法**：在本地仅请求发布清单，返回 200，未从该接口下载权重。执行命令如下。

```powershell
python -c "import requests; r=requests.get('https://huggingface.co/api/models/google/gemma-4-E2B-it?blobs=true',timeout=8);print(r.status_code);print([(f['rfilename'],f.get('lfs')) for f in r.json()['siblings'] if f['rfilename'].endswith('safetensors')])"
```

- **报错现象**：Xmake 二进制程序报告 `libncurses.so.6: cannot open shared object file` 和 `GLIBC_2.43' not found`。
- **直接原因**：系统 C 运行库版本为 2.39，预编译包依赖 2.43，且默认路径缺少终端显示库。
- **处理方法**：改用校验过的同版本源码构建，未替换系统库。执行 `xmake --root --version` 返回 `v3.1.3+20261226`。

- **报错现象**：首次递归克隆在 InfiniCore 停滞，停止该下载后出现 `Terminated` 和 `clone_rc=143`。InfiniCCL 的 HTTPS 请求也未完成，停止后显示 `git-remote-https died of signal 15`。
- **直接原因**：InfiniCore 临时包持续停在 10,485,759 字节。网络端原因未确认。首次并行准备 json 和 spdlog 时，目录已存在，原先的目录判断返回 1。
- **处理方法**：改查目录中的 `.git`，按父仓库指定版本浅拉取。InfiniCCL 改走 SSH 拉取后恢复官方地址。执行 `git submodule absorbgitdirs` 统一管理本地元数据，再同步地址、递归更新并逐项核验。默认跳过的 ops-transformer 也已匹配。

## **7. 下一步衔接**

- **已就绪的输出物**：开发分支、8 个固定版本的子模块、日志规范、恢复脚本和 E2B 完整模型。新会话执行 `cd /data/InfiniLM && source scripts/gemma4/env_setup.sh`。当前为 root 账户，调用 Xmake 时使用 `--root`。该脚本依赖现有镜像的 `/opt/conda` 和 `/opt/maca`。
- **下一步计划**：Step 1.1 尚未执行。先复核 C550 可见性、MACA 工具链、模型路径以及 C++ ABI=1，再按确认的 Step 1.1 任务推进。未编译 InfiniCore 或 InfiniLM，未做推理测试，未下载其他型号。
