# 全项目工作日志

## 步骤总览目录表

| Step 编号 | 状态 | 对应提交 |
| --- | --- | --- |
| Step 0.0 | 已完成 | aadccae |
| Step 1.1 | 已完成 | c58724c |
| Step 1.1-R1 | 已完成 | 恢复记录提交后回填 |

---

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

---

# **工作日志：Step 1.1 — InfiniCore 安装、双栈错误检查与硬件探针**

## **1. 基本信息**

| 字段 | 内容 |
| ---- | -------------------------------------- |
| 所属阶段 | Phase 1（基础编译与硬件验证，正式 M 编号未提供） |
| 执行状态 | 已完成 |
| 运行环境 | Ubuntu 24.04.1 / x86_64 / MetaX C550 / MACA 3.10.2.6 / mxcc 1.0.0 / Python 3.12.11 / PyTorch 2.10.0+metax3.10.2.6 / ABI=1 |
| 前置依赖 | Step 0.0（提交 aadccae，确认已满足） |

## **2. 这一步干了什么（目标与结果摘要）**

- 将日志改为单文件顺序追加，Step 0.0 的 24,662 字节正文原样迁入 WORKLOG.md，并删除原独立日志文件。
- 将 InfiniCore 的运行时库 InfiniRT、算子库 InfiniOps、通信库 InfiniCCL 安装到 /data/.infini/lib，统一使用 ABI=1。ABI 是 C++ 程序与库之间必须一致的二进制接口设置。
- 新增 MACA/HPCC 双栈头文件、每次发射都执行的错误检查、.maca 编译规则和 BF16 加法探针。BF16 是使用 16 位存储的 bfloat16 浮点格式。
- 通过 Pybind11 将探针暴露为 infinilm.gemma4_check_hardware_probe，使用项目 Python 环境安装 InfiniLM，保留镜像原有 PyTorch。
- 四项硬门禁全部通过。若省略本步，后续会在链接时缺失底层库，或在核函数发射失败后无法及时获得带上下文的错误。

## **3. 具体怎么干的（按执行顺序逐项记录）**

### **3.1 迁移日志并复核运行环境**

- **目的**：先统一后续记录位置，再取得显存基线和 ABI 实测值。
- **执行命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
git status -sb
cat AGENTS.md
mx-smi > build/gemma4-step1.1/baseline.log
export ABI_FLAG=$(python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
echo ABI_FLAG=$ABI_FLAG
git rm worklogs/Step_0.0.md
git check-ignore worklogs/WORKLOG.md
```

迁移程序读取原文件字节，写入总览表、分隔线和完整原文。复核时实际执行以下命令。

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
python3 - <<'PY'
from pathlib import Path
import subprocess
old = subprocess.check_output(['git', 'show', 'aadccae:worklogs/Step_0.0.md'])
current = Path('worklogs/WORKLOG.md').read_bytes()
assert old in current
print('STEP_0_0_MIGRATION_EXACT', len(old))
PY
```

- **涉及文件与改动说明**：AGENTS.md 改用 worklogs/WORKLOG.md，保留原有四项写作要求和七节模板。WORKLOG.md 顶部增加 Step 编号、状态、对应提交三列表。
- **关键参数与决策依据**：实测 ABI_FLAG=1，显存基线 860/65536 MiB，无 GPU 计算进程。WORKLOG.md 未被忽略。所有构建脚本均先加载 env_setup.sh。

### **3.2 按依赖顺序编译安装三个底层库**

- **目的**：检查真实构建入口，完整安装 InfiniLM 链接所需的动态库。
- **执行命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
sed -n '170,270p' third_party/InfiniCore/README.md
find third_party/InfiniCore -maxdepth 3 -name CMakeLists.txt -o -name xmake.lua
bash scripts/gemma4/build_infinicore.sh
ls -lh /data/.infini/lib/*.so*
```

- **涉及文件与改动说明**：
  - scripts/gemma4/build_infinicore.sh 新建。依次配置、构建和安装 InfiniRT、InfiniOps、InfiniCCL，默认并行数为 8。
  - scripts/gemma4/patches/infiniops-aten-constant-pad.patch 新建。为固定版本补齐常量 Pad 的 CPU/MetaX 实现，调用镜像内 ATen 的 constant_pad_nd_out。ATen 是 PyTorch 的底层张量算子接口。
  - scripts/gemma4/patches/infiniops-optional-api.patch 新建。为主仓库引用但当前设备没有实现的算子生成真实基类接口和空实现列表，调用时仍报告不支持。
  - 两份补丁在构建时应用，脚本退出时撤销本次应用的补丁。未改变任何子模块提交号。
- **关键参数与决策依据**：
  - 三个组件均使用 CMake，生成器为 Ninja。共同设置 Release、WITH_METAX=ON、WITH_CPU=ON、CMAKE_INSTALL_PREFIX=/data/.infini、CMAKE_INSTALL_LIBDIR=lib。
  - CMAKE_C_FLAGS 和 CMAKE_CXX_FLAGS 都显式带 -D_GLIBCXX_USE_CXX11_ABI=1。
  - InfiniOps 指定 INFINI_RT_ROOT=/data/.infini，GENERATE_PYTHON_BINDINGS=OFF，WITH_TORCH=ON，INFINI_OPS_TORCH_OPS=pad，并增加 /opt/maca/tools/cu-bridge/include。
  - InfiniOps 显式保留 /opt/maca/mxgpu_llvm/lib/libomp.so 的链接依赖，解决 __kmpc_fork_call 未定义符号。
  - InfiniCCL 指定 WITH_MCCL=ON、AUTO_DETECT_BACKENDS=OFF。MCCL 是 MACA 提供的显卡集合通信库。
  - INFINI_OPS_DECLARE_ONLY 从主仓库实际引用和固定版本的 base 头文件交集生成。未实现算子的 active_implementation_indices 为空，未增加虚假计算实现。

### **3.3 实现双栈兼容和受检错误宏**

- **目的**：统一 SDK 接口、浮点转换和核函数错误处理。
- **执行命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
find /opt/maca/include /opt/maca/mxgpu_llvm -iname '*bf16*' -o -iname '*bfloat*'
mxcc -x hpcc -O3 -std=c++17 -fPIC -D_GLIBCXX_USE_CXX11_ABI=1   -c csrc/models/gemma4/kernels/gemma4_probe.maca   -o build/gemma4-step1.1/probe-smoke.o
mxcc -x maca -O3 -std=c++17 -fPIC -D_GLIBCXX_USE_CXX11_ABI=1   -c csrc/models/gemma4/kernels/gemma4_probe.maca   -o build/gemma4-step1.1/probe-smoke.o
```

- **涉及文件与改动说明**：
  - csrc/models/gemma4/kernels/gemma4_maca_compat.h 新建。使用 USE_HPCC_MARS / __HPCC__ 和 __has_include 选择 HPCC/Mars 或 MACA 头文件。
  - 映射 BF16 类型、stream 类型、错误查询、流同步、异步复制、复制方向和异步清零。补充探针所需的设备属性、显存分配释放和流创建销毁接口。
  - kMetaXWavefrontSize=64。bf16_to_f32 调用 __bfloat162float，f32_to_bf16 调用 __float2bfloat16_rn，实现最接近值且中点取偶数的 RNE 舍入。
  - is_sync_debug_enabled 使用静态缓存，只有 GEMMA4_SYNC_DEBUG 严格等于字符串 "1" 时开启。
  - GEMMA4_CHECK_KERNEL_LAUNCH 永久查询 GetLastError，错误时抛出带 [Gemma4 Kernel Launch Error]、上下文和 SDK 错误字符串的异常。调试开启后另行同步，执行错误使用 [Gemma4 Kernel Exec Error]。
- **关键参数与决策依据**：当前 SDK 头文件为 mcr/mc_runtime.h 和 common/maca_bfloat16.h，类型为 __maca_bfloat16。mxcc 实测拒绝 -x hpcc，报 language not recognized，改用同仓库底层构建采用的 -x maca 后通过。HPCC 分支保留 -x hpcc，当前机器没有 HPCC，未实机测试该分支。

### **3.4 接入编译规则、Python 绑定并安装 InfiniLM**

- **目的**：让 .maca 对象真正进入目标库，并提供可在 Python 中调用的硬件验证接口。
- **执行命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
python3 -m pip install janus xxhash --disable-pip-version-check --progress-bar off
bash scripts/gemma4/build_infinilm.sh
nm -D python/_infinilm*.so | c++filt | grep 'gemma4::check_hardware_probe'
```

build_infinilm.sh 实际调用以下构建和安装命令，并设置当前环境的 Pybind11 与 Python 头文件路径。

```bash
xmake f -y -m release --cxx11-abi="$ABI_FLAG"
xmake build -v -j "${GEMMA4_BUILD_JOBS:-8}" _infinilm
python3 -m pip install -e . --no-build-isolation --no-deps --disable-pip-version-check
```

- **涉及文件与改动说明**：
  - xmake.lua 注册 maca.kernel，探测 mxcc 或 /opt/hpcc/bin/htcc，使用 C++17、O3、fPIC、ABI=1。HPCC 额外定义 USE_HPCC_MARS。
  - 通过 table.insert(target:objectfiles(), objectfile) 将探针对象加入最终链接，记录源文件和两个本地头文件的依赖，链接当前 SDK 的运行库。
  - gemma4_probe.maca 查询设备属性，以独立 stream 和自动释放对象执行 BF16 加法。非法 block_dim 直接交给真实 SDK 发射并由错误宏拦截。
  - gemma4_probe.h 定义返回结果，gemma4_probe_bindings.cpp 将结果转换为 Python 字典。csrc/pybind11/bindings.cc 注册接口，python/infinilm/__init__.py 对外暴露接口。
  - env_setup.sh 增加原有 PyTorch 动态库路径，重复加载后仍将 /data/.infini/lib 放在最前。
- **关键参数与决策依据**：新增依赖 janus 2.1.1 和 xxhash 4.1.0。使用 --no-build-isolation --no-deps 安装 InfiniLM，安装过程没有解析或替换 PyTorch。当前为 root，脚本设置 XMAKE_ROOT=y。

### **3.5 执行门禁、兼容测试和最终重建确认**

- **目的**：用真实设备证明接口、计算、错误拦截、库来源和显存释放符合要求。
- **执行命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
bash scripts/gemma4/build_infinicore.sh > build/gemma4-step1.1/rebuild-confirm.log 2>&1
bash scripts/gemma4/build_infinilm.sh > build/gemma4-step1.1/reinstall-confirm.log 2>&1
bash scripts/gemma4/validate_step1_1.sh > build/gemma4-step1.1/validation-final.log 2>&1
```

- **涉及文件与改动说明**：
  - tests/gemma4/test_step1_1_env_probe.py 新建。控制进程不导入 GPU 库，以独立子进程测试默认未设置以及 "0"、"1"、"2" 四个同步开关值，检查静态缓存。
  - 对 n=1、257、4097 的输出进行独立 Python 数值比对，测试默认 block_dim=256 和错误参数 4096。错误后再执行合法探针，验证错误状态被消费。
  - 从 /proc/self/maps 读取实际加载路径，并将安装目录内所有底层 .so 都纳入核对。
  - 子进程全部退出后读取 mx-smi，允许最多 15 秒回收等待，偏差必须不超过 2 MiB。
  - tests/gemma4/step1_1_pad_check.cpp 和 Xmake 目标 test_gemma4_pad 新建。CPU 与 MetaX 分别验证 2×2 输入填充为 3×4、填充值 -2，并验证未实现接口保持空实现列表和错误返回。
  - scripts/gemma4/validate_step1_1.sh 新建，统一执行 ABI、依赖、子模块、Pad 测试和四项硬门禁。
- **关键参数与决策依据**：最终验收原始结果保存在 build/gemma4-step1.1/acceptance.json，原始输出位于 validation-final.log。构建产物和临时日志均留在忽略目录。

### **3.6 检查暂存区并推送 GitHub**

- **目的**：将源码、测试、补丁及累计日志共同保存到指定分支。
- **执行命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
git diff --check
git add -- .gitignore AGENTS.md xmake.lua csrc/pybind11/bindings.cc   csrc/models/gemma4 python/infinilm/__init__.py scripts/gemma4   tests/gemma4 worklogs/WORKLOG.md
git diff --cached --name-status
git diff --cached --check
git commit -m "feat(gemma4): complete MetaX Step 1.1 build and hardware probe"
git push origin feat/gemma4-metax
git rev-parse HEAD
git ls-remote origin refs/heads/feat/gemma4-metax
```

- **涉及文件与改动说明**：日志目录表在源码提交后回填实际提交号，再提交目录表更新。源码和本步完整日志已在源码提交中一起保存。
- **关键参数与决策依据**：暂存区不包含 build/、artifacts/、.so、权重或临时日志，子模块指针未改变。推送后核对远程分支与本地 HEAD 一致。

源码与本步完整日志提交为 `c58724c0adb3fec90d5cc2b24b6ae73bbf903a3b`，已推送。远程分支查询返回相同提交号，目录表对应这份源码提交。

## **4. 文件变更清单**

| 文件路径 | 操作类型（新建/修改/删除） | 作用说明 |
| ----- | -------------- | ---- |
| AGENTS.md | 修改 | 单文件追加规则，保留写作要求和七节模板 |
| worklogs/WORKLOG.md | 新建 | 总览表、原始 Step 0.0 和追加的 Step 1.1 |
| worklogs/Step_0.0.md | 删除 | 正文完整迁移 |
| .gitignore | 修改 | 放行 gemma4 构建脚本并忽略 .so 产物 |
| scripts/gemma4/env_setup.sh | 修改 | 安装前缀优先和原有 PyTorch 库路径 |
| scripts/gemma4/build_infinicore.sh | 新建 | 三库构建、ABI 和补丁自动应用撤销 |
| scripts/gemma4/build_infinilm.sh | 新建 | Xmake 编译及 Python 安装 |
| scripts/gemma4/validate_step1_1.sh | 新建 | 统一验收入口 |
| scripts/gemma4/patches/infiniops-aten-constant-pad.patch | 新建 | 固定依赖的常量 Pad 兼容实现 |
| scripts/gemma4/patches/infiniops-optional-api.patch | 新建 | 未实现算子的接口与空调度列表 |
| csrc/models/gemma4/kernels/gemma4_maca_compat.h | 新建 | 双栈、BF16 和受检错误宏 |
| csrc/models/gemma4/kernels/gemma4_probe.h | 新建 | 探针结果结构和函数声明 |
| csrc/models/gemma4/kernels/gemma4_probe.maca | 新建 | 设备查询和 BF16 向量加法 |
| csrc/models/gemma4/gemma4_probe_bindings.cpp | 新建 | Python 探针接口 |
| csrc/pybind11/bindings.cc | 修改 | 注册探针 |
| python/infinilm/__init__.py | 修改 | 导出探针 |
| xmake.lua | 修改 | .maca 编译规则、SDK 链接和 Pad 测试目标 |
| tests/gemma4/test_step1_1_env_probe.py | 新建 | 四项硬门禁 |
| tests/gemma4/step1_1_pad_check.cpp | 新建 | CPU/MetaX Pad 与不可用接口测试 |

## **5. 验收测试与定量门禁核对**

- **验证命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
bash scripts/gemma4/validate_step1_1.sh
readelf -d /data/.infini/lib/libinfiniops.so | grep -E 'NEEDED|RUNPATH'
git -C third_party/InfiniCore status --short
git diff --check
```

- **门禁核对表**：

| 序号 | 验收项 | 目标标准 | 实测结果（附关键原始输出） | 结论 |
| -- | --- | ---- | ------------- | ----------- |
| 1 | 动态库纯净性 | 实际加载的全部 InfiniCore 库位于 /data/.infini/lib/ | libinfinirt.so、libinfiniops.so、libinfiniccl.so 全部从指定目录加载，3/3=100%，文件大小分别为 123240、55239872、121384 字节 | PASS |
| 2 | 硬件参数 | wavefront=64，显存≥64000 MiB | MetaX C550，wavefront_size=64，total_vram_mib=65120，max_threads_per_block=1024 | PASS |
| 3 | 计算与错误拦截 | max_abs_err=0，关闭同步也能拦截非法发射 | n=1/257/4097 均为 0.0，GEMMA4_SYNC_DEBUG=0 时 0.000770 秒内，block_dim=4096 抛出 [Gemma4 Kernel Launch Error] gemma4_probe bf16_vector_add: invalid configuration argument | PASS |
| 4 | 进程退出显存 | 相对基线偏差≤2 MiB | baseline=860 MiB，after_exit=860 MiB，delta=0 MiB，无 GPU 进程 | PASS |
| 5 | ABI 一致 | 所有编译记录 ABI=1 | InfiniRT 3、InfiniOps 26、InfiniCCL 28 条编译记录，ABI1_missing 全为 0，探针返回 cxx11_abi=1 | PASS |
| 6 | 调试开关 | 仅 "1" 为真且缓存 | 未设置/0/1/2 分别 false/false/true/false，进程内修改变量后缓存值保持不变 | PASS |
| 7 | Pad 兼容 | CPU/MetaX 数值正确 | CPU Pad shape=3x4 fill=-2 max_abs_err=0；MetaX 同结果 | PASS |
| 8 | 不可用接口 | 不得误报支持 | CloverBlockConv1d、MatmulWeightNz 实现列表为空，默认 NZ 调用被拒绝 | PASS |
| 9 | 原 PyTorch | 版本和路径保留 | 2.10.0+metax3.10.2.6，/opt/conda/lib/python3.12/site-packages/torch/__init__.py，ABI=1 | PASS |
| 10 | 日志迁移 | Step 0.0 原文无修改 | STEP_0_0_MIGRATION_EXACT 24662 | PASS |
| 11 | 构建可复现性 | 最终脚本可重跑且撤销补丁 | 三库、InfiniLM 重新构建安装完成，子模块工作区干净 | PASS |

HPCC/Mars 分支未执行，当前设备没有对应 SDK。没有故意制造设备执行期间的非法内存访问，因此 [Gemma4 Kernel Exec Error] 分支未做真实故障注入。调试模式的合法同步和发射错误分支均已实际运行。

## **6. 遇到的问题与解决记录**

- **报错现象**：InfiniOps 找不到 cuda_bf16.h。
- **直接原因**：固定版本的 MetaX 算子引用 CUDA 兼容头，构建没有搜索 MACA 的 cu-bridge 目录。
- **处理方法**：增加 -I/opt/maca/tools/cu-bridge/include，重新编译成功。

- **报错现象**：mxcc 报 language not recognized: hpcc。
- **直接原因**：MACA 3.10.2.6 的编译器使用 maca 语言名称。
- **处理方法**：MACA 使用 -x maca，HPCC 保留 -x hpcc，探针成功编译。

- **报错现象**：一次生成脚本时换行误写为字面量，CMake 缓存出现 GENERATE_PYTHON_BINDINGS=OFFn，安装报缺少 ops.cpython-312-x86_64-linux-gnu.so。
- **直接原因**：OFFn 被 CMake 解释为真，误进入 Python 扩展安装路径。
- **处理方法**：修正脚本换行并显式配置 OFF，删除失败安装留下的前缀根目录副本 /data/.infini/libinfiniops.so，正式库安装到 lib/。另一次运行中覆盖脚本造成 unexpected EOF，最终版本已通过 bash -n 和完整重跑。

- **报错现象**：InfiniLM 编译缺少 mcr/mc_runtime.h，随后缺少 Pad 和若干未启用平台的 OperatorFactory。
- **直接原因**：安装后的公共头文件引用 SDK，且生成器只导出当前设备已启用的算子。Pad 没有 ATen .out schema，自动生成器会跳过。
- **处理方法**：增加 SDK 头路径、真实常量 Pad 实现及可选接口生成补丁。CPU/MetaX Pad 测试及不可用接口检查通过。

- **报错现象**：首次导入出现 undefined symbol: __kmpc_fork_call。
- **直接原因**：InfiniOps 的 LLVM OpenMP 调用缺少显式运行库链接。
- **处理方法**：添加 libomp.so 链接参数，安装后的依赖为 libmxomp.so，最终脚本重跑验证通过。

- **报错现象**：首次导入探针出现 undefined symbol: gemma4::check_hardware_probe。
- **直接原因**：自定义规则虽然编译了 .maca，对象没有进入实际链接缓存列表。
- **处理方法**：改用 Xmake 内置规则采用的 target:objectfiles() 登记方式。nm 显示该符号为已定义的 T 类型，重新安装和门禁通过。

- **报错现象**：一次启动测试的远程命令返回缺少 pybind11 及相对路径不存在。
- **直接原因**：后台启动符改变了命令组作用域，后续命令没有沿用已加载环境。
- **处理方法**：将整批远端操作放入同一命令组，所有项目脚本也独立加载恢复脚本，重新执行测试通过。

- **报错现象**：SSH 登录仍提示平台附加 RSA 密钥签名错误。
- **直接原因**：与 Step 0.0 相同的平台附加密钥证明告警，平台侧原因未确认。
- **处理方法**：没有关闭主机密钥检查，已知主机密钥认证下的连接正常使用，GitHub 推送单独验证。

## **7. 下一步衔接**

- **已就绪的输出物**：ABI=1 的三库安装、已安装 InfiniLM、双栈兼容头、受检错误宏、.maca 规则、硬件探针和累计日志。恢复入口仍为 cd /data/InfiniLM && source scripts/gemma4/env_setup.sh。Python 接口为 infinilm.gemma4_check_hardware_probe(n=4097, block_dim=256)。
- **下一步计划**：Step 1.2 尚未执行。进入下一步前加载恢复脚本，确认三库路径与 ABI，并依据正式 Step 1.2 任务继续实现。当前已验证基础编译、探针和 Pad 兼容能力，尚未执行 Gemma 4 模型推理。

---

# **工作日志：Step 1.1-R1 — 新容器恢复至 Step 1.1**

## **1. 基本信息**

| 字段 | 内容 |
| ---- | -------------------------------------- |
| 所属阶段 | Phase 1（Step 1.1 恢复记录，不推进里程碑） |
| 执行状态 | 已完成 |
| 运行环境 | 2026-12-28 UTC / x86_64 / MetaX C550 / MACA 3.10.2.6 / mxcc 1.0.0 / Python 3.12.11 / PyTorch 2.10.0+metax3.10.2.6 / ABI=1 |
| 前置依赖 | Step 0.0、Step 1.1 的源码和累计日志已保存在 GitHub，恢复基线为 71ef99fadb24c927828634f89eb19b981ad2d70d |

## **2. 这一步干了什么（目标与结果摘要）**

- 旧容器销毁后，新容器的 /data 为空，重新取得开发分支和 8 个固定版本子模块。
- 重建独立 Python 环境、CMake 和 Xmake，沿用镜像内沐曦 PyTorch，恢复三套底层库和 InfiniLM 安装。
- 从魔搭重新下载 gemma-4-E2B-it，校验文件大小、SHA-256、配置和全部 BF16 张量。
- 在新 C550 上重跑 Step 1.1 的硬件、计算、错误拦截、动态库路径和显存门禁，并验证 Pad 兼容路径。
- 只在累计日志追加本次恢复记录，功能源码和固定版本子模块不变。若只拉源码而不重建，导入时会缺少 _infinilm 扩展或 InfiniCore 动态库。

## **3. 具体怎么干的（按执行顺序逐项记录）**

### **3.1 新容器检查与认证恢复**

- **目的**：确认镜像、设备和数据盘状态。SSH 是远程登录和向 GitHub 认证的协议。
- **执行命令**：

```bash
uname -m
ls -l /.dockerenv
cat /proc/1/cgroup
mx-smi
cat /opt/maca/Version.txt
df -h / /root /data
ls -la /data
ssh -T -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes git@github.com
ssh-keygen -q -t ed25519 -N '' -C 'bulsew-metax-c550-restore-20261228' -f /root/.ssh/id_ed25519
```

- **涉及文件与改动说明**：初始恢复脚本和仓库尚不存在，先用镜像 Python 检查环境。/root/.ssh/ 中新建本容器密钥和 known_hosts。私钥未写入项目或日志。
- **关键参数与决策依据**：容器标记存在，cgroup 为 0::/。新设备 PCI 地址为 0000:aa:00.0，显存基线 860/65536 MiB，无 GPU 进程。/data 来自 /dev/loop34，容量 196G，可用 186G。用户添加新公钥后返回 Hi bulsew! You've successfully authenticated。GitHub ED25519 主机指纹已与官方 API 核对。

### **3.2 恢复仓库、固定依赖和 Python 工具**

- **目的**：取得已验收源码并复用原有 PyTorch。venv 是 Python 提供的独立包环境。
- **执行命令**：

```bash
git clone --depth 1 --branch feat/gemma4-metax --single-branch git@github.com:bulsew/InfiniLM.git /data/InfiniLM
git -C /data/InfiniLM remote add upstream https://github.com/InfiniTensor/InfiniLM.git
git -C /data/InfiniLM config user.name bulsew
git -C /data/InfiniLM config user.email 981518587@qq.com
python3 -m venv --system-site-packages /data/.venvs/gemma4
source /data/.venvs/gemma4/bin/activate
python3 -m pip install modelscope pybind11 'cmake>=3.28,<4' janus xxhash --disable-pip-version-check --progress-bar off
bash /data/.restore/submodules.sh
```

submodules.sh 根据每个父仓库的 .gitmodules 读取路径、地址和固定提交，逐级执行以下实际操作。GitHub 的下载地址在本地拉取时改用 SSH，跟踪文件保持原样。

```bash
git init -q "$repo/$path"
git -C "$repo/$path" remote add origin "$url"
git -C "$repo/$path" fetch --depth=1 origin "$sha"
git -C "$repo/$path" checkout --detach "$sha"
git submodule init
git submodule foreach --recursive 'git submodule init'
git submodule absorbgitdirs
git submodule sync --recursive
git submodule status --recursive
git submodule foreach --recursive 'test "$(git rev-parse HEAD)" = "$sha1"'
```

- **涉及文件与改动说明**：/data/InfiniLM 恢复分支 feat/gemma4-metax，origin 为个人 SSH 地址，upstream 为官方 HTTPS 地址。/data/.venvs/gemma4 重建工具包。/data/.restore 保存恢复过程的脚本和日志，不提交。
- **关键参数与决策依据**：恢复基线为 71ef99f，子模块仍为 InfiniCore 73955cc、InfiniRT d648fe2、InfiniOps 664ad7a、InfiniCCL 41d3cd0、.ci b45d360、ops-transformer e1e99f4、json 5ed0709、spdlog 88a0e07。浅拉取保留指定提交的完整源码，未恢复无关历史。Python 包为 modelscope 1.40.3、pybind11 3.1.0、CMake 3.31.10、janus 2.1.1、xxhash 4.1.0。PyTorch 原样保留。

### **3.3 恢复 Xmake 和三库构建**

- **目的**：从源码重建本地编译工具，并安装原有项目库。
- **执行命令**：

```bash
source /data/.venvs/gemma4/bin/activate
cd /data/.restore
sha256sum xmake-v3.1.3.tar.gz
tar xzf xmake-v3.1.3.tar.gz
cd xmake-3.1.3
./configure --prefix=/data/.venvs/gemma4
make -j4
make install

cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
cmake -S third_party/json -B build/restore-20261228/json -G Ninja -DJSON_BuildTests=OFF -DJSON_Install=ON -DCMAKE_INSTALL_PREFIX=/data/.infini
cmake --install build/restore-20261228/json
bash scripts/gemma4/build_infinicore.sh
bash scripts/gemma4/build_infinilm.sh
```

- **涉及文件与改动说明**：原有构建脚本未修改。官方 Xmake 发布包由工作机下载后通过 SFTP 传入，SFTP 是 SSH 连接内的文件传输接口。从已固定的 third_party/json 安装 3.12.0 头文件和 CMake 配置，避免构建时访问不可用的 GitHub HTTPS 下载。InfiniCore 安装到 /data/.infini，InfiniLM 安装到项目 Python 环境。
- **关键参数与决策依据**：Xmake 包为 3,390,889 字节，SHA-256 为 b995cc16378bc826661537e1caed2d5b9c25d10581370e80086670b85d6b71ed，与官方发布元数据一致。Xmake 版本为 3.1.3+20261228，日期来自本次源码编译。三个底层库、Xmake 和 mxcc 编译继续统一 ABI=1。原脚本使用 --no-build-isolation --no-deps 安装 InfiniLM，没有安装其他 PyTorch。

### **3.4 模型重新下载与完整校验**

- **目的**：恢复原有 E2B 权重并验证下载内容。
- **执行命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
modelscope download --model google/gemma-4-E2B-it --local_dir /data/models/gemma-4-E2B-it
python3 -u /data/.restore/verify_model.py
```

- **涉及文件与改动说明**：/data/models/gemma-4-E2B-it 重新下载 10 个模型文件。verify_model.py 对照魔搭完整文件清单检查每个文件的字节数与摘要，解析配置，通过 safetensors 文件头检查张量数据类型和文件完整性。SHA-256 是用于核对文件内容的摘要算法。
- **关键参数与决策依据**：model_type=gemma4、dtype=bfloat16、没有量化配置。权重 10,246,621,918 字节，即 9.54291 GiB，2011 个张量全部 BF16，无零字节或 incomplete 文件。权重 SHA-256 仍为 2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550，终端输出 MODEL_OK。

### **3.5 新容器验收与恢复日志备份**

- **目的**：确认恢复到可执行的 Step 1.1 状态，并保存本次恢复结果。
- **执行命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
bash scripts/gemma4/validate_step1_1.sh
git status -sb
git -C third_party/InfiniCore status --porcelain
git diff --check
git add worklogs/WORKLOG.md
git commit -m "docs(worklog): record Step 1.1 recovery on replacement container"
git push origin feat/gemma4-metax
git rev-parse HEAD
git ls-remote origin refs/heads/feat/gemma4-metax
```

- **涉及文件与改动说明**：只在 worklogs/WORKLOG.md 追加 Step 1.1-R1，顶部总览表增加恢复记录。历史 Step 0.0 和 Step 1.1 正文保持不变。恢复前累计日志 SHA-256 为 4e395f0089104860528bbf05cb5a94b22979e65bac6bea4d12fb4820270f43fa。
- **关键参数与决策依据**：恢复记录不代表进入 Step 1.2。验收通过后提交，随后单独回填目录表中的实际记录提交号。

## **4. 文件变更清单**

| 文件路径 | 操作类型（新建/修改/删除） | 作用说明 |
| ----- | -------------- | ---- |
| worklogs/WORKLOG.md | 修改 | 追加恢复记录和总览表，历史正文保留 |
| /data/InfiniLM | 新建 | 从 GitHub 恢复开发分支和固定子模块 |
| /data/.venvs/gemma4 | 新建 | Python 环境、CMake、Xmake 和依赖 |
| /data/.infini | 新建 | InfiniRT、InfiniOps、InfiniCCL 动态库和头文件 |
| /data/models/gemma-4-E2B-it | 新建 | 10 个原版模型文件 |
| /data/.restore、build/restore-20261228 | 新建 | 恢复脚本、构建输出、下载校验和验收记录，未提交 |

## **5. 验收测试与定量门禁核对**

- **验证命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
bash scripts/gemma4/validate_step1_1.sh
python3 -m pip check
cat build/gemma4-step1.1/acceptance.json
git submodule status --recursive
df -h /data
```

- **门禁核对表**：

| 序号 | 验收项 | 目标标准 | 实测结果（附关键原始输出） | 结论 |
| -- | --- | ---- | ------------- | ----------- |
| 1 | 动态库纯净性 | 三库 100% 来自 /data/.infini/lib/ | libinfinirt.so、libinfiniops.so、libinfiniccl.so 全部符合 | PASS |
| 2 | 硬件参数 | wavefront=64，显存≥64000 MiB | MetaX C550，wavefront_size=64，total_vram_mib=65120 | PASS |
| 3 | 计算及非法发射 | max_abs_err=0，调试关闭也能拦截 | n=1/257/4097 均为 0.0，block_dim=4096 在 0.000745 秒内抛出 [Gemma4 Kernel Launch Error] | PASS |
| 4 | 显存退出归零 | 相对基线偏差≤2 MiB | baseline=860 MiB，after_exit=860 MiB，delta=0 MiB | PASS |
| 5 | 依赖和 ABI | 原 PyTorch、全部 ABI=1 | torch 2.10.0+metax3.10.2.6；InfiniRT/InfiniOps/InfiniCCL 为 3/26/28 条编译记录，ABI1_missing 均为 0；No broken requirements found. | PASS |
| 6 | Pad 兼容 | CPU、MetaX 数值正确 | CPU Pad shape=3x4 fill=-2 max_abs_err=0，MetaX 同结果 | PASS |
| 7 | 模型 | 官方原版，全部文件一致 | manifest 10，10246621918 字节，9.54291 GiB，BF16 2011，MODEL_OK | PASS |
| 8 | 固定源码 | 子模块完整且工作区干净 | 8 个子模块匹配原提交，验收后 git status 无改动 | PASS |
| 9 | 存储余量 | ≥100 GB 可用 | /dev/loop34 总计196G，使用11G，可用176G | PASS |

HPCC/Mars 分支及设备执行错误的故障注入未执行，与原 Step 1.1 验收范围一致。Gemma 4 模型推理未执行。

## **6. 遇到的问题与解决记录**

- **报错现象**：新容器没有仓库、模型、项目环境或 GitHub 密钥。
- **直接原因**：更换为新的容器实例，新实例挂载的新数据盘为空。
- **处理方法**：从已推送的开发分支恢复源码、累计日志，重新下载模型和编译。新公钥经用户添加到 GitHub 后认证通过。

- **报错现象**：GitHub HTTPS 克隆和 Xmake 发布包请求出现连接超时，工作机 Git HTTPS 请求也被重置。
- **直接原因**：本次环境中 github.com:443 连接不稳定，具体网络端原因未确认。
- **处理方法**：GitHub 源码及子模块使用 SSH，Xmake 官方包通过工作机下载并核对官方摘要后传入。JSON 依赖使用仓库内已固定源码安装。模型仍从魔搭下载。

## **7. 下一步衔接**

- **已就绪的输出物**：新容器中的开发分支、8 个固定子模块、完整模型、ABI=1 的库和已安装 InfiniLM，均恢复至原 Step 1.1 能力。入口保持 cd /data/InfiniLM && source scripts/gemma4/env_setup.sh。
- **下一步计划**：等待正式 Step 1.2 任务。当前恢复完成不表示模型推理已经实现或验证。
