# 全项目工作日志

## 步骤总览目录表

| Step 编号 | 状态 | 对应提交 |
| --- | --- | --- |
| Step 0.0 | 已完成 | aadccae |
| Step 1.1 | 已完成 | c58724c |
| Step 1.1-R1 | 已完成 | 3a04c0f |
| Step 1.2 | 已完成 | 9f52a48 |
| Step 2.1 | 已完成 | 5759b64 |
| Step 2.2 | 已完成 | 7e36b60 |
| Step 3.1 | 已完成 | 5f3b9ef |
| Step 3.2 | 已完成 | 4a1cb02 |
| Step 4.1 | 已完成 | 682cf17 |
| Step 4.2 | 已完成 | f55025f |
| Step 4.3 | 已完成 | 1322f65 |
| Step 5.1 | 已完成 | 5bd6736 |
| Step 5.2 | 已完成 | 84f002b |
| Step 5.3 | 已完成 | 30fb7a5 |
| Step 6.1 | 已完成 | c0ea4f1 |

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

---

# **工作日志：Step 1.2 — 官方公式、只读审计、离线评测集与 HF Golden**

## **1. 基本信息**

| 字段 | 内容 |
| ---- | -------------------------------------- |
| 所属阶段 | Phase 1（官方基准准备，正式 M 编号未提供） |
| 执行状态 | 已完成 |
| 运行环境 | x86_64 / MetaX C550 / MACA 3.10.2.6 / mxcc 1.0.0 / Python 3.12.11 / torch 2.10.0+metax3.10.2.6 / transformers 5.24.1 / ABI=1 |
| 前置依赖 | Step 1.1 与新容器恢复已满足，开始时分支 feat/gemma4-metax，提交 4bc0b77 |

## **2. 这一步干了什么（目标与结果摘要）**

- 用安装环境中的官方 Gemma4 类和真实张量验证六项公式，记录真实源码路径及行号，未修改 Transformers 或 PyTorch。
- 只读取 safetensors 文件头和配置，确认 2011 个 BF16 权重键、928 个零维标量，磁盘文件没有截断或多余尾部。
- 离线生成 20 条文本、22 组视觉与 19 组音频，63 个文件连续两次生成后的 SHA-256 完全一致。SHA-256 是用于逐字节核对文件内容的摘要算法。
- 用 HF（Hugging Face Transformers 提供的官方模型实现）执行两轮完整 Golden 导出。Golden 是供后续实现对比的参考输出文件。47 个生成用例、746 个生成 Token ID 完全一致，微型包各 48 个张量均有限。
- 五项门禁全部通过。若跳过本步，后续实现可能错误采用 1+weight 归一化、连续切片 RoPE 或错误的共享 KV 来源，并且缺少可重复的逐层数值参考。

## **3. 具体怎么干的（按执行顺序逐项记录）**

### **3.1 环境复核和六项官方公式实测**

- **目的**：以当前安装版本的程序行为确定公式。Forward Hook 是在 PyTorch 模块前向执行时读取输入或输出的回调。
- **执行命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
git status -sb
mx-smi > /data/.restore/step1_2_baseline.log
python3 - <<'PY'
import inspect
import transformers.models.gemma4.modeling_gemma4 as m
import transformers.models.gemma4.processing_gemma4 as p
print(inspect.getfile(m), inspect.getfile(p))
PY
python3 -u scripts/gemma4/verify_hf_formulas.py \
  --model-path "$GEMMA4_E2B_DIR" \
  --output-json build/gemma4-step1.2/formulas.json \
  > build/gemma4-step1.2/formulas-final.log 2>&1
```

- **涉及文件与改动说明**：新建 `scripts/gemma4/verify_hf_formulas.py`。测试 RMSNorm 的有参和无参版本、真实 E2B 的两种 RoPE、独立开启的 K=V 注意力、FP32/BF16 的 PLE、独立小型 MoE Router/Experts 和双支路合并、CausalLM 与 ConditionalGeneration 的 soft-cap。MoE 是每个 Token 选择部分专家计算的前馈网络，Router 决定专家编号与权重。独立 MoE 支路公式测试将注意力输出设为零以隔离前馈支路，完整 Golden 始终调用真实官方模型。
- **关键参数与决策依据**：随机种子 20260404。实测输出 `ALL_6_FORMULAS_PASS`。以下公式中的 H 为文本隐藏维度，P 为每层 PLE 维度，D 为注意力头维度，R 为无参数 RMSNorm，N 为有参数 RMSNorm。

官方模型文件实际路径如下。

```text
/opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py
/opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/processing_gemma4.py
/opt/conda/lib/python3.12/site-packages/transformers/modeling_rope_utils.py
```

| 项目 | 实测确认的精确公式与顺序 | 对应源码行号 |
| --- | --- | --- |
| RMSNorm | `u=FP32(x)`，`r=u*pow(mean(u²)+eps,-0.5)`。有参版本 `cast_input(r*FP32(weight))`，无参版本 `cast_input(r)`。直接乘 weight，eps 在均方之后相加。 | modeling_gemma4.py 196–214，重点 205–214 |
| Proportional RoPE | `n=floor(partial*D/2)`，前 n 个频率 `theta^(-2i/D)/factor`，剩余频率置零。复制频率形成两半，`x*cos + concat(-x_second,x_first)*sin`。E2B 滑窗 D=256、theta=10000，旋转全部维度；全局 D=512、theta=1000000、partial=0.25，旋转 `[0,64)` 和 `[256,320)`，其余维度保持不变。分母仍是 D=512。 | modeling_gemma4.py 761–787、1070–1138；modeling_rope_utils.py 194–267 |
| attention_k_eq_v | `rawK=k_proj(x)`；V 取 `R(rawK)`，无参数且在 K 加权归一化和 RoPE 之前；K 取 `RoPE(N(rawK))`。独立官方模块实测开启全局 K=V 时 v_proj=None。E2B 配置本身为 false。 | modeling_gemma4.py 1141–1188、1190–1251，重点 1214–1225 |
| PLE | 词表分量 `I=reshape(E_layer[id]*cast_weight_dtype(sqrt(P)))`。上下文分量 `C=N(reshape(W*x/sqrt(H)))`。合并 `(I+C)/sqrt(2)`，I 缺省时仅返回 C。主词嵌入同样先将 sqrt(H) 转成权重数据类型再相乘。E2B H=1536、P=256，PLE 词表缩放为 16。FP32 与 BF16 小张量均断言。 | modeling_gemma4.py 1421–1432、1544–1591、1705–1749、1751–1784 |
| Router 与 Dense+MoE | `r=R(x)*scale/sqrt(H)`；`p=softmax(Wr,FP32)`；先 Top-K，再 `w=p_top/sum(p_top)*per_expert_scale[top]`。因此乘专家缩放后不要求总和仍为 1。令 h 为注意力残差后的状态，则 Dense=`N1(MLP(Npre(h)))`，MoE=`N2(Experts(Npre2(h),Router(h)))`，结果 `h+Npost(Dense+MoE)`。Router 输入是 h，不是 Dense 的 pre-norm 输出。专家内部为 `down(act(gate)*up)` 并按 w 累加。 | modeling_gemma4.py 1254–1291、1294–1328、1360–1418，重点 1390–1405 |
| final_logit_softcapping | 先 lm_head，再严格依次 `logits/cap`、tanh、`*cap`，之后进入 loss 或输出。E2B cap=30。该处没有 FP32 上转，lm_head 为 BF16 时 soft-cap 仍为 BF16；FP32 时保持 FP32。 | modeling_gemma4.py 1862–1937、2615–2705，重点 2686–2690 |

### **3.2 单文件与分片权重头部只读审计**

- **目的**：校验原始权重和异构层配置，不加载权重本体。safetensors 是包含 JSON 文件头和连续张量数据区的权重格式。
- **执行命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
python3 scripts/gemma4/audit_weights_and_configs.py \
  --model-path "$GEMMA4_E2B_DIR" --assert-e2b \
  --output-json build/gemma4-step1.2/audit.json \
  > build/gemma4-step1.2/audit.log
python3 tests/gemma4/test_step1_2_tools.py
```

- **涉及文件与改动说明**：新建 `audit_weights_and_configs.py` 与 `test_step1_2_tools.py`。审计程序不导入 torch 或 safetensors，只读取 8 字节长度、头部 JSON 与 config/index。检查每个键的 dtype/shape/偏移字节、重叠和间隙、实际文件大小。存在 index 时按 weight_map 拉齐分片元数据，不把单文件名写死到分片逻辑。测试构造真实格式的单文件与双分片，分别验证截断和额外尾部字节被拒绝。
- **关键参数与决策依据**：下表为本次正式运行结果。

| 项目 | 实测结果 |
| --- | --- |
| raw_safetensors_weights | 2011 |
| 按 dtype 分类 | {'BF16': 2011} |
| 0d_scalar_count | 928 |
| 3d_expert_count / GiB | 0 / 0.0 |
| total_bf16_bytes_gib | 9.542664473876357 |
| header_len | 263952 |
| max_data_end | 10246357958 |
| 实际文件字节数 | 10246621918 |
| 大小等式 | 8 + 263952 + 10246357958 = 10246621918 |
| 审计耗时（秒） | 0.007985856151208282 |

预计算缓冲按后续实现的明确规划估算为两种文本层各一份 BF16 cos/sin 全头宽表，长度采用 config.max_position_embeddings=131072。共 4 个缓冲、402653184 字节（0.375 GiB），与原始权重合计 2015 项、9.917664473876357 GiB。此估算不表示 HF 实际常驻四张大表，HF 在前向中按需计算 cos/sin。KV 缓存、激活、视觉和音频临时工作区不计入只读表规划。

实测 `tie_word_embeddings=true`、`vision_config_is_null=false`、`audio_config_is_null=false`。E2B 第 13、14 层分别保存滑窗和全局共享 KV，第 15 层开始复用。

下表由实际 config.json 的解析结果生成，层号从 0 计数。

| layer | layer_type | sliding_window | head_dim | partial_rotary_factor | attention_k_eq_v | is_kv_shared | per_layer_input_dim | enable_moe_block |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | sliding_attention | 512 | 256 | 1.0 | false | false | 256 | false |
| 1 | sliding_attention | 512 | 256 | 1.0 | false | false | 256 | false |
| 2 | sliding_attention | 512 | 256 | 1.0 | false | false | 256 | false |
| 3 | sliding_attention | 512 | 256 | 1.0 | false | false | 256 | false |
| 4 | full_attention | none | 512 | 0.25 | false | false | 256 | false |
| 5 | sliding_attention | 512 | 256 | 1.0 | false | false | 256 | false |
| 6 | sliding_attention | 512 | 256 | 1.0 | false | false | 256 | false |
| 7 | sliding_attention | 512 | 256 | 1.0 | false | false | 256 | false |
| 8 | sliding_attention | 512 | 256 | 1.0 | false | false | 256 | false |
| 9 | full_attention | none | 512 | 0.25 | false | false | 256 | false |
| 10 | sliding_attention | 512 | 256 | 1.0 | false | false | 256 | false |
| 11 | sliding_attention | 512 | 256 | 1.0 | false | false | 256 | false |
| 12 | sliding_attention | 512 | 256 | 1.0 | false | false | 256 | false |
| 13 | sliding_attention | 512 | 256 | 1.0 | false | false | 256 | false |
| 14 | full_attention | none | 512 | 0.25 | false | false | 256 | false |
| 15 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 16 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 17 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 18 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 19 | full_attention | none | 512 | 0.25 | false | true | 256 | false |
| 20 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 21 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 22 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 23 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 24 | full_attention | none | 512 | 0.25 | false | true | 256 | false |
| 25 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 26 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 27 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 28 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 29 | full_attention | none | 512 | 0.25 | false | true | 256 | false |
| 30 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 31 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 32 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 33 | sliding_attention | 512 | 256 | 1.0 | false | true | 256 | false |
| 34 | full_attention | none | 512 | 0.25 | false | true | 256 | false |

### **3.3 生成离线确定性评测集**

- **目的**：生成可重建的高区分度输入，不下载图像或音频。
- **执行命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
python3 scripts/gemma4/build_deterministic_benchmarks.py \
  --manifest build/gemma4-step1.2/bench1.json
python3 scripts/gemma4/build_deterministic_benchmarks.py \
  --manifest build/gemma4-step1.2/bench2.json
cmp build/gemma4-step1.2/bench1.json build/gemma4-step1.2/bench2.json
```

- **涉及文件与改动说明**：新建生成脚本和三个 JSON 索引。图片只用 PIL.ImageDraw 绘制，数字与 A/B 字形由固定像素矩阵组成，不依赖系统字体。V15–V18 使用 14 像素细网格。V19/V20 与 V21/V22 的多图用例复用 22 张 PNG，不额外生成图片。音频用 numpy 数学函数和固定种子生成，保存 float32 NPY 及 IEEE_FLOAT 格式的单声道 WAV，采样率固定 16000 Hz，未使用外部媒体。
- **关键参数与决策依据**：seed=20260404。20 条文本按事实科学、代码、数学、双语和严格格式各 4 条分组。视觉覆盖 70/140/280/560/1120 预算，极端长宽比、细节、多图与多轮。音频边界点数为 160、399/400/401、559/560/561、1599/1600/1601，另含静音、弱噪声、冲激、扫频、4 条 E2E 与 480000 点长音频。E2E 表示处理器到生成结果的端到端测试。

```text
BENCHMARKS_READY {"json":3,"png":22,"audio_groups":19,"total_files":63,"seed":20260404}
ALL_63_FILE_HASHES_IDENTICAL
```

官方预算控制为 `processor_kwargs.images_kwargs.max_soft_tokens`。预算是上限，实际有效 Token 数受长宽比、16 像素 patch 和 3×3 池化影响，不应把上限直接当产出数。

V12 原始 PNG 始终是宽192×高1344。官方自动缩放在默认预算280时产264，在预算1120时产1056，均不等于1008。当前处理器只接受70/140/280/560/1120，不能把预算伪设为1008。最终显式使用 `max_soft_tokens=1120`、输入时最近邻等比放大3倍至576×4032、`do_resize=false`，官方处理器和真实 vision_tower 均产出1008个有效Token。转换策略完整存入 vision_22.json 的 V12 preprocess 字段，未改官方代码。

30秒音频输入480000点，官方前端和 audio_tower 实测产750个Token。前端边界用单元素批次传入，显式 `padding=false,pad_to_multiple_of=None,max_length=None,truncation=false`，避免补齐掩盖临界点。前端特征数量依次为0、2、2、2、3、3、3、9、9、10、99、99、99、199帧，特征维度128。

### **3.4 官方逐层 Golden 导出与确定性修复**

- **目的**：取得实际模型的中间张量、完整生成 Token 与逐步 Top-5。
- **执行命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
# 初始 SDPA 两轮实测，比较失败记录保存在 compare-initial.log。
python3 -u scripts/gemma4/dump_hf_golden.py --model-path "$GEMMA4_E2B_DIR" \
  --output-dir artifacts/gemma4_golden/E2B --attn-implementation sdpa --dtype bfloat16
python3 -u scripts/gemma4/dump_hf_golden.py --model-path "$GEMMA4_E2B_DIR" \
  --output-dir artifacts/gemma4_golden/E2B_repeat --attn-implementation sdpa --dtype bfloat16
# 修复后执行统一验收，正式目录由 eager 两轮结果替换。
bash scripts/gemma4/validate_step1_2.sh > build/gemma4-step1.2/validation.log 2>&1
```

- **涉及文件与改动说明**：新建 `hf_common.py`、`dump_hf_golden.py`、`validate_step1_2.py` 和 shell 验收入口。共享模块严格使用 AutoProcessor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True)，额外处理参数放 processor_kwargs。全部前向和生成位于 torch.inference_mode 中。Hook 只观察官方真实执行，在离开采集阶段时撤销。支持单文件及分片官方加载，支持 eager/sdpa、BF16/FP32、device 和输出目录参数。后续无音频或视觉塔的型号会记录 skipped_cases，E2B 本次没有跳过用例。
- **关键参数与决策依据**：正式导出使用 eager、BF16、cuda:0，do_sample=false、num_beams=1，常规 max_new_tokens=16，长音频24，正常 EOS 可提前结束。关闭 TF32 和 cuDNN benchmark，开启确定性算法与 cuDNN deterministic，设置 CUBLAS_WORKSPACE_CONFIG=:4096:8。验收入口在首次 GPU 分配前设置 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True。

音频塔在此版本只支持 eager，选择 sdpa 时仅文本与视觉使用 sdpa，音频固定 eager。初始 SDPA 两轮仅长音频在第8个生成Token开始分歧，46个其他用例一致，确定性门禁按失败处理。最终换用 eager 后47个用例全部一致，Top-5完整记录和塔输出SHA-256也一致。最初分歧的具体底层算子未完全定位，不归因于某一个已证实的音频算子。两份失败产物留在 `artifacts/gemma4_golden/sdpa_failed_comparison/`，均不入Git。

短文本探针长度 S=16，记录层0、4、13、14、15，覆盖embed_tokens、PLE词表分量、上下文投影与归一化、PLE合并、q_norm/k_norm/v_norm、rope_q/rope_k、attention_v、attn_out、层输出、soft-cap前后logits，以及独立真实视觉/音频塔输出。共享层15没有自己的k_norm/v_norm，保存它实际接收的共享rope_k和attention_v，不虚构模块。E2B没有MoE，独立公式测试已覆盖MoE，未来启用时自动采集选中层router_topk。

| 正式产物 | 字节数 |
| --- | --- |
| golden_audio_frontend_E2B.safetensors | 279035 |
| golden_micro_E2B.safetensors | 20065112 |
| golden_suite_E2B.json | 950581 |

正式 eager GPU 峰值分配为 21.258722782 GiB，两个微型包各含48个张量。

suite包含完整prompt_token_ids、完整token_ids、新生成token_ids、解码文本、每步Top-5值、词表编号和BF16 16位十六进制值。FP32运行时十六进制字段表示将Top-5值转换到BF16后的位表示。14个前端用例包含数值摘要，完整特征与mask另存前端safetensors，避免将数值压成不可复用的文本。

### **3.5 日志、忽略规则与 GitHub 备份**

- **目的**：仅提交通用代码、三个索引和累计工作记录。
- **执行命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
git check-ignore artifacts/gemma4_benchmarks/V12.png \
  artifacts/gemma4_benchmarks/A_LONG_30S.wav \
  artifacts/gemma4_benchmarks/A_LONG_30S.npy \
  artifacts/gemma4_golden/E2B/golden_micro_E2B.safetensors
git diff --check
git add .gitignore scripts/gemma4/audit_weights_and_configs.py \
  scripts/gemma4/verify_hf_formulas.py scripts/gemma4/build_deterministic_benchmarks.py \
  scripts/gemma4/hf_common.py scripts/gemma4/dump_hf_golden.py \
  scripts/gemma4/validate_step1_2.py scripts/gemma4/validate_step1_2.sh \
  tests/gemma4/test_step1_2_tools.py tests/gemma4/benchmarks worklogs/WORKLOG.md
git diff --cached --check
git diff --cached --name-status
git commit -m "feat(gemma4): audit official formulas and export deterministic HF golden"
git push origin feat/gemma4-metax
git rev-parse HEAD
git ls-remote origin refs/heads/feat/gemma4-metax
```

- **涉及文件与改动说明**：.gitignore 放行三个指定JSON，shell脚本已有 `/scripts/gemma4/*.sh` 例外规则。worklogs/WORKLOG.md 保留所有旧记录，追加本步七节内容与顶部目录项。源码与日志一起提交后，再回填本步源码提交号并提交目录表。
- **关键参数与决策依据**：不暂存PNG、WAV、NPY、safetensors、build或artifacts产物，上传后比对本地与远端HEAD。没有修改模型权重、SDK、PyTorch或Transformers。

本步源码、三个索引与完整工作日志已一起提交到 `9f52a48b4015b966de14e6b34583e2a37460809d`，推送后远程查询返回相同提交号。目录表指向该源码提交。

## **4. 文件变更清单**

| 文件路径 | 操作类型（新建/修改/删除） | 作用说明 |
| ----- | -------------- | ---- |
| scripts/gemma4/verify_hf_formulas.py | 新建 | 六类公式的官方模块数值断言与来源定位 |
| scripts/gemma4/audit_weights_and_configs.py | 新建 | 只读头部、分片、文件完整性与逐层配置对账 |
| scripts/gemma4/build_deterministic_benchmarks.py | 新建 | 离线可重建的图像、波形和索引 |
| scripts/gemma4/hf_common.py | 新建 | 离线处理器输入与设备传输 |
| scripts/gemma4/dump_hf_golden.py | 新建 | Hook微型包、完整贪婪输出与前端特征 |
| scripts/gemma4/validate_step1_2.py | 新建 | 两轮序列、有限值、位表示、Token数与显存门禁 |
| scripts/gemma4/validate_step1_2.sh | 新建 | 一条命令执行全部检查及双轮导出 |
| tests/gemma4/test_step1_2_tools.py | 新建 | 单文件、分片、截断与额外尾部真实格式测试 |
| tests/gemma4/benchmarks/prompts_20.json | 新建 | 20条文本索引 |
| tests/gemma4/benchmarks/vision_22.json | 新建 | 22组视觉、多图多轮及V12处理参数 |
| tests/gemma4/benchmarks/audio_cases.json | 新建 | 19组音频、精确采样点和float32路径 |
| .gitignore | 修改 | 放行三个JSON，保留二进制产物忽略规则 |
| worklogs/WORKLOG.md | 修改 | 追加本步与总览表 |

## **5. 验收测试与定量门禁核对**

- **验证命令**：

```bash
cd /data/InfiniLM
source scripts/gemma4/env_setup.sh
bash scripts/gemma4/validate_step1_2.sh
python3 scripts/gemma4/validate_step1_2.py \
  --first artifacts/gemma4_golden/E2B \
  --second artifacts/gemma4_golden/E2B_repeat \
  --baseline build/gemma4-step1.2/baseline.log
python3 -m pip check
```

- **门禁核对表**：

| 序号 | 验收项 | 目标标准 | 实测结果（附关键原始输出） | 结论 |
| -- | --- | ---- | ------------- | ----------- |
| 1 | 官方公式 | 6项全部断言 | ALL_6_FORMULAS_PASS | PASS |
| 2 | 权重只读审计 | <0.5秒，928标量，零截断 | 0.007985856秒，928，9.542664474 GiB，exact_size=true | PASS |
| 3 | 离线确定性与软Token | 63文件两次摘要一致；1008/750 | 63/63一致，V12=1008，A_LONG_30S=750 | PASS |
| 4 | Golden确定性与有限值 | 47用例Token一致，微型张量无NaN/Inf | 47/47一致，746个生成Token，两包各48个有限张量 | PASS |
| 5 | 显存归零 | 偏差≤2 MiB | 860→860 MiB，偏差0 MiB，无GPU进程 | PASS |

```text
STEP_1_2_ALL_5_GATES_PASS
No broken requirements found.
```

额外检查两轮Top-5记录和塔输出字节摘要均一致。小型单文件/分片截断测试输出 `HEADER_SINGLE_SHARD_TRUNCATION_TRAILING_TESTS_PASS`。当前验收实际执行E2B BF16/eager，其他模型、FP32整模、后续31B的SDPA显存峰值尚未实跑。脚本支持这些参数，无法据本步保证更大模型一定可装入单卡。

## **6. 遇到的问题与解决记录**

- **报错现象**：直接给整模传入sdpa时，Gemma4AudioModel报不支持scaled_dot_product_attention。
- **直接原因**：当前官方音频塔只实现eager局部块注意力。
- **处理方法**：使用分子配置的attention映射，文本/视觉接受CLI选择，音频固定eager，真实音频塔通过750 Token检查。

- **报错现象**：前端直接传一维numpy波形报 `cannot select an axis to squeeze out which has size not equal to one`。
- **直接原因**：该版本前端对单条一维输入和批次列表走不同的形状处理，直接调用的维度不符合其转置后约定。
- **处理方法**：传 `[waveform]` 单元素批次，边界评测关闭补齐，14组真实特征全部保存，包括160点的合法零帧结果。

- **报错现象**：处理器警告参数应放在processor_kwargs。
- **直接原因**：Transformers 5.24.1的聊天模板接口调整了转交参数的位置。
- **处理方法**：将return_tensors、images_kwargs、audio_kwargs统一放入processor_kwargs，再重建并校验63个文件和全部输入。

- **报错现象**：V12在支持的预算下自动缩放不能产出1008 Token，280为264、1120为1056。
- **直接原因**：该版按长宽比缩放后将边长向下取为48的整数倍，预算为上限。
- **处理方法**：保持原PNG尺寸不变，输入时最近邻等比3倍、do_resize=false、max_soft_tokens=1120。实际处理器和塔均输出1008，明确记录这项预处理选择。

- **报错现象**：初始SDPA两轮仅A_LONG_30S在第8个生成Token开始不同，比较程序报AssertionError。
- **直接原因**：当前MACA/Transformers组合在该执行路径未达到逐Token确定性，具体底层算子尚未完全定位。
- **处理方法**：保留失败产物，正式切换eager并开启cuDNN deterministic。两次完整独立进程导出后47个用例、746个生成Token完全一致，Top-5和塔摘要也一致。不能把本次eager通过宣称为SDPA已通过。

## **7. 下一步衔接**

- **已就绪的输出物**：三个可提交评测索引、完整确定性生成器、六类公式断言、通用头部审计、E2B逐层Golden和两轮suite。远端正式结果目录为 `/data/InfiniLM/artifacts/gemma4_golden/E2B/`，重复验证目录为 `E2B_repeat/`。原Step 1.1能力和模型原始文件保持不变。
- **下一步计划**：Step 1.3尚未执行。下一步实现应先复用本步公式与Golden比较，特别保持BF16舍入、全局RoPE非连续旋转区域、PLE缩放和共享KV复用顺序。E4B/31B/26B-A4B尚未下载或运行。

---

# **工作日志：Step 2.1 — InfiniOps MetaX 后端检查与本地根治补丁**

## **1. 基本信息**

| 字段 | 内容 |
| ---- | -------------------------------------- |
| 所属阶段 | Phase 2（对应里程碑 M8）；Phase 1（M0）已在 Step 1.2 完成，无 Step 1.3 |
| 执行状态 | 已完成 |
| 运行环境 | x86_64 / MetaX C550，管理工具报告 65536 MiB，运行时可见 65120 MiB，Wavefront=64 / MACA 3.10.2.6 / mxcc 1.0.0，使用 `-x maca` / Python 3.12.11 / PyTorch 2.10.0+metax3.10.2.6 / ABI=1 |
| 前置依赖 | Step 1.2（确认已满足）；源码提交 9f52a48，目录表回填 81602f3；InfiniOps 固定提交 664ad7a9c3d7d87b364741cc1dae1d823b6f1ed1 |

## **2. 这一步干了什么（目标与结果摘要）**

- InfiniOps 是提供张量算子实现和设备分发的动态库。Softmax 是计算归一化指数的算子。本步实查其 MetaX 后端，确认 Softmax 中间指数值被提前写成 BF16、全负无穷行产生 NaN，以及 Cast 缺少 MetaX 注册这三项实际问题。BF16 是 16 位浮点格式，FP32 是 32 位浮点格式。
- 修复 Softmax，使求最大值、指数、求和和归一化都使用 FP32；256 线程块使用共享内存树状规约，并使全掩码行输出零。没有发现原代码显式写死 Wavefront=32；原规约使用 CUB，即设备端块规约模板库。
- GEMM 是通用矩阵乘法算子。现有 BF16/F16 路径已经使用 `MCBLAS_COMPUTE_32F` 和 4 字节 float 标量，未修改其实现；高维和批量矩阵乘法在修复前后均通过。
- 补齐 MetaX 设备端 Cast 类型转换注册，覆盖所需浮点和整数转换，生成独立补丁并接入自动构建与退出还原机制。实际调用安装库完成五项验收，显存 860→860 MiB。
- 若不修复，后续注意力中全掩码行会产生 NaN，调用 MetaX Cast 会报 `requested operator implementation is not active`。本步未执行完整模型推理，也未验证无 SDK 的 HPCC/Mars 后端。

## **3. 具体怎么干的（按执行顺序逐项记录）**

### **3.1 复核环境、真实源码与接口**

- **目的**：确定固定源码、实际安装库和可调用接口，保护原有定制 PyTorch。
- **执行命令**：以下各组命令均先加载环境；源码检查还直接读取了下述路径。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git rev-parse HEAD
  git -C third_party/InfiniCore/submodules/InfiniOps rev-parse HEAD
  python3 -c 'import torch; print("torch="+torch.__version__); print("ABI="+str(int(torch._C._GLIBCXX_USE_CXX11_ABI)))'
  cat third_party/InfiniCore/submodules/InfiniOps/src/native/cuda/metax/caster.cuh
  mx-smi > build/gemma4-step2.1/baseline-smi.log
  ```

- **涉及文件与改动说明**：检查 `src/native/cuda/metax/ops/softmax/kernel.h`、`src/native/cuda/ops/softmax/kernel.h`、`src/native/cuda/ops/softmax_infinilm/kernel.cuh`；Softmax 的 MetaX 实现复用公共 CUDA 模板。检查 `src/native/cuda/metax/blas_utils.h`、`src/native/cuda/metax/blas.h`、`src/native/cuda/ops/gemm/blas.h` 和 `src/base/gemm.h`；Linear 复用 GEMM，Matmul 自有内核已用 FP32 求和。检查 `src/native/cuda/ops/cast/` 和 MetaX 算子注册目录；修复前 MetaX Cast 实现槽数量为 0。
- **关键参数与决策依据**：起始主仓提交 `81602f3c9546ee67d9c9d67672794461ceb41656`；实测 `torch=2.10.0+metax3.10.2.6`、`ABI=1`。ABI 是编译单元间二进制接口约定，本步桥接和库构建统一使用 `-D_GLIBCXX_USE_CXX11_ABI=1`。安装前缀保持 `/data/.infini`，没有安装或替换 PyTorch。

### **3.2 运行修复前基线并保留原库**

- **目的**：记录原版实际错误，避免将原本合格的 GEMM 描述为修复成果。
- **执行命令**：基线使用测试程序的 `--baseline` 模式，该模式记录失败项而不将已知缺陷作为进程失败；后续正式验收不带此参数。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/build_step2_1_bridge.sh
  env LD_PRELOAD="$PWD/build/gemma4-step2.1/libstep21_copy_guard.so${LD_PRELOAD:+:$LD_PRELOAD}" \
      python3 -u tests/gemma4/test_step2_1_infiniops_fixes.py --baseline \
      --output-json build/gemma4-step2.1/before-complete.json \
      > build/gemma4-step2.1/before-complete.log 2>&1
  sha256sum build/gemma4-step2.1/libinfiniops.before.so /data/.infini/lib/libinfiniops.so
  ```

- **涉及文件与改动说明**：原库保留在忽略目录 `build/gemma4-step2.1/libinfiniops.before.so`；原始结果保留在 `before-complete.json` 和 `before-complete.log`。`build/` 是本机构建与测试输出目录，不提交 Git。
- **关键参数与决策依据**：固定随机种子 `20260404`，禁用 TF32，参考值通过 PyTorch FP32 计算。Softmax 两组非全掩码输入原本就有 `max_abs=0`、`max_bf16_ulp=0`，但全掩码行分别出现 2048、4096 个 NaN。高维 GEMM 原始 `cos_sim=0.9999999958551871`、`max_abs=0.015625`、平均有符号误差 `4.6434035283482444e-08`。原始注意力 `cos_sim=0.999995843672166`、`max_abs=8.337665349245071e-05`。Cast 原始错误为 `requested operator implementation is not active`。原库 SHA-256 校验值为 `37ff7975e9abd37ea43fffc58e2ec2f3596ee890857a3b8d43b6603d0e32f6c0`。

### **3.3 生成补丁并重新编译安装**

- **目的**：修复实际缺陷，并使子模块固定提交和干净工作区保持可恢复。
- **执行命令**：补丁先通过本机辅助脚本生成并还原临时源码改动，随后由正式构建入口应用。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  python3 build/gemma4-step2.1/prepare_patch.py
  bash scripts/gemma4/build_infinicore.sh > build/gemma4-step2.1/build.log 2>&1
  git -C third_party/InfiniCore status --short
  sha256sum build/gemma4-step2.1/libinfiniops.before.so /data/.infini/lib/libinfiniops.so
  nm -D -C /data/.infini/lib/libinfiniops.so | grep -E 'OperatorFactory<infini::ops::(Cast|Softmax|Gemm)>::Call'
  ```

- **涉及文件与改动说明**：`scripts/gemma4/patches/infiniops-local-fixes.patch` 包含六个上游源码路径的改动：
  - `src/native/cuda/ops/softmax/kernel.h`：MetaX 固定 256 线程。
  - `src/native/cuda/ops/softmax_infinilm/kernel.cuh`：MetaX 分支使用 `__shared__ float partial[block_size]` 和逐级折半规约，每级同步；指数值不再提前写回 BF16；`!isfinite(row_max)` 时整行写零；最后输出采用 RNE，即最近值且中点取偶数的舍入规则。
  - `src/native/cuda/metax/caster.cuh`：浮点转 BF16 显式调用 `__float2bfloat16_rn`，INT64 转 BF16 使用 `__ll2bfloat16_rn`，避免先转 FP32 导致二次舍入；原有 INT32 原生转换保留。
  - `src/native/cuda/ops/cast/kernel.h`：只为 MetaX 增加 INT32/INT64 输入分发和正确的 4/8 字节宽度；每次最多 4096 个线程块。
  - `src/native/cuda/ops/cast/kernel.cuh`：使用 Grid-Stride 循环，即每个线程按整个网格的线程数递增处理索引，同时保留非连续布局支持。
  - `src/native/cuda/metax/ops/cast/kernel.h`：新建 MetaX `Operator<Cast,...>` 注册头，复用设备端转换内核，启用非连续布局。
  - `scripts/gemma4/build_infinicore.sh`：按 constant-pad、optional-api、local-fixes 顺序应用三个补丁；依次构建安装 InfiniRT、InfiniOps、InfiniCCL，退出时逆序还原本次应用的补丁。
- **关键参数与决策依据**：GEMM 的 `GetComputeType` 已返回 `MCBLAS_COMPUTE_32F`，`alpha_value`、`beta_value` 已是 float；现有 SDK 调用是 `mcblasGemmStridedBatchedEx` 适配器，未发现需另改的直接 `mcblasGemmEx` 路径。构建成功，新库校验值为 `cb73d98b82dafc15bec4406fd8ca10d5c8dde3cbd607b7b885e924488c920c37`。子模块状态输出为空。`nm` 实测导出 `OperatorFactory<Cast>::Call`、`OperatorFactory<Softmax>::Call`、`OperatorFactory<Gemm>::Call`。

### **3.4 建立真实动态库调用测试并执行全部门禁**

- **目的**：验证安装库中的 MetaX 实现、数据精度、设备端执行、动态库路径和进程退出后的显存。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/validate_step2_1.sh > build/gemma4-step2.1/validation.log 2>&1
  cat build/gemma4-step2.1/acceptance.json
  tail -60 build/gemma4-step2.1/validation.log
  git submodule foreach --recursive 'test -z "$(git status --porcelain)"'
  ```

- **涉及文件与改动说明**：`tests/gemma4/infiniops_test_bridge.cpp` 是测试用 C 参数传输接口，其内部调用已安装 InfiniOps 的公共 C++ 接口；不编入算子实现。当前版本 ABI 实际为 `Operator<...>::Call` 和生成的 `OperatorFactory`，旧 `infiniopCreateSoftmaxDescriptor` 等 C 接口没有从现用库导出，因此未虚构旧接口。桥接强制 `kMetax` 和原生实现槽 0，接收真实 GPU 指针及 PyTorch 当前流。`tests/gemma4/metax_copy_guard.cpp` 拦截 Cast 调用期间的 `mcMemcpy`、`mcMemcpyAsync`，统计设备回主机拷贝；参考值比较在该监视窗口外。`scripts/gemma4/build_step2_1_bridge.sh` 使用 g++、C++17、ABI=1 构建桥接和监视库，并链接 `/data/.infini/lib`。`tests/gemma4/test_step2_1_infiniops_fixes.py` 执行实际算子测试。`scripts/gemma4/validate_step2_1.sh` 汇总算子测试、完整 Step 1.1 回归、递归子模块状态及显存；没有历史基线文件时使用本轮启动前基线，使新检出仓库也能重跑。
- **关键参数与决策依据**：Softmax 使用 `[32,2048]`、`[16,4096]`；每行一个 12，其余 8，最后一行全负无穷。注意力 `S=2048,D=64`，三个阶段都调用安装库。高维 GEMM 使用 `[128,5376]×[5376,5376]`，另测 BF16/F16 批量 GEMM 的 `alpha=.75,beta=0`。Cast 覆盖十组转换，其中大向量为 1,100,003 元素，另测转置布局；整数参考包含 BF16 中点附近的大 INT64，使用精确整数舍入参考。正式测试完成 20 次 MetaX 算子调用，Cast 实现槽为 1，设备回主机拷贝计数为 0；1 次主机到设备拷贝为非连续布局元数据。完整回归入口已重建其运行时和 Pad 测试目标；未另行执行不必要的 InfiniLM Python 包重装。

### **3.5 追加工作日志并提交备份**

- **目的**：把补丁、验收代码和本步真实结果一起保存到个人分支。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git diff --check
  git check-ignore --no-index -v scripts/gemma4/validate_step2_1.sh scripts/gemma4/build_step2_1_bridge.sh worklogs/WORKLOG.md
  git status --short
  git add scripts/gemma4/build_infinicore.sh scripts/gemma4/build_step2_1_bridge.sh scripts/gemma4/validate_step2_1.sh scripts/gemma4/patches/infiniops-local-fixes.patch tests/gemma4/infiniops_test_bridge.cpp tests/gemma4/metax_copy_guard.cpp tests/gemma4/test_step2_1_infiniops_fixes.py worklogs/WORKLOG.md
  git diff --cached --name-only
  git commit -m "fix(gemma4): repair MetaX softmax and enable device cast"
  git push origin feat/gemma4-metax
  git rev-parse HEAD
  git ls-remote origin refs/heads/feat/gemma4-metax
  ```

- **涉及文件与改动说明**：`worklogs/WORKLOG.md` 追加本节，保留既有历史原文并更新顶部目录。现有 `.gitignore` 第 62 行 `!/scripts/gemma4/*.sh` 和第 60 行 `!/worklogs/*.md` 已放行脚本与日志，因此无需改动。`AGENTS.md` 的单文件规范继续有效，无需重写。
- **关键参数与决策依据**：只暂存明确列出的八个文件，不提交 `build/`、动态库或 `artifacts/`。源码提交已推送，目录表回填 `5759b64`。首次推送后本地与远程均为 `5759b6459216edf458f03608737bee7eef051ed2`；目录表回填使用后续文档提交，最终远程一致性在交付时给出。

## **4. 文件变更清单**

| 文件路径 | 操作类型（新建/修改/删除） | 作用说明 |
| ----- | -------------- | ---- |
| `scripts/gemma4/patches/infiniops-local-fixes.patch` | 新建 | Softmax、MetaX Cast 和转换舍入修复 |
| `scripts/gemma4/build_infinicore.sh` | 修改 | 自动应用第三个本地补丁并在退出时还原 |
| `scripts/gemma4/build_step2_1_bridge.sh` | 新建 | 编译真实安装库桥接和拷贝监视库 |
| `scripts/gemma4/validate_step2_1.sh` | 新建 | 统一执行五项门禁并输出 JSON 结果 |
| `tests/gemma4/infiniops_test_bridge.cpp` | 新建 | 经当前公共 ABI 调用 MetaX Softmax、GEMM、Cast |
| `tests/gemma4/metax_copy_guard.cpp` | 新建 | 监视 Cast 执行期间的数据拷贝 |
| `tests/gemma4/test_step2_1_infiniops_fixes.py` | 新建 | 真实 GPU 算子和精度测试 |
| `worklogs/WORKLOG.md` | 修改 | 追加完整日志并更新步骤目录 |

## **5. 验收测试与定量门禁核对**

- **验证命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/validate_step2_1.sh > build/gemma4-step2.1/validation.log 2>&1
  cat build/gemma4-step2.1/acceptance.json
  ```

- **门禁核对表**：

| 序号 | 验收项 | 目标标准 | 实测结果（附关键原始输出） | 结论 |
| -- | --- | ---- | ------------- | ----------- |
| 1 | 长序列 Softmax、防 NaN 与组合注意力 | Softmax cos>0.99999、至多1 BF16 ULP，全掩码全零有限；注意力 cos>0.99998 | 两形状修复前掩码 NaN 数 2048/4096，修复后均 0，masked_nonzero=0；非掩码前后 max_abs=0、max_bf16_ulp=0。修复后 cos 原始值 1.0000000000000018 / 0.9999999999999982；浮点计算可有约1e-15偏差。注意力 cos 0.999995843672166→0.9999968967663585，max_abs 8.337665349245071e-05→6.241537630558014e-05 | PASS |
| 2 | 高维 GEMM FP32 累加 | cos>0.99999，结果有限 | 修复前后均 cos=0.9999999958551871，max_abs=0.015625，mean_signed_error=4.6434035283482444e-08，finite=true；批量 BF16/F16 max_abs=0；源码确认 compute32F、float alpha/beta | PASS |
| 3 | 设备端 Cast | BF16 往返逐比特相同，其他指定转换正确，无CPU回退 | 原始 MetaX 槽0且调用失败；修复后槽1，十组 exact=true、max_abs=0；roundtrip bitwise_equal=true、max_abs=0；cast_copy_guard active=true、device_to_host=0，host_to_device_metadata=1 | PASS |
| 4 | Step 1.1 回归与子模块纯净 | 全部回归通过，三库来自安装前缀，递归子模块干净 | `STEP_1_1_ALL_GATES_PASS`；三库路径全部为 `/data/.infini/lib/`；wavefront=64、total_vram_mib=65120、ABI=1；n=1/257/4097误差0，非法launch抛出规定异常；CPU/MetaX Pad误差0；递归状态检查成功 | PASS |
| 5 | 显存归零 | 退出后与基线差≤2 MiB | baseline_mib=860，after_exit_mib=860，delta_mib=0；`no process found` | PASS |

统一脚本最终原始标记：`STEP_2_1_ALL_5_GATES_PASS`。原始记录在 `build/gemma4-step2.1/{before-complete.json,after.json,acceptance.json,build.log,validation.log,step1_1-regression.log}`；这些构建输出不纳入 Git。

## **6. 遇到的问题与解决记录**

- **报错现象**：原始 Softmax 全负无穷行分别有 2048/4096 个 NaN。
- **直接原因**：原实现最大值初始为 `-FLT_MAX`，全负无穷行指数全零后归一化出现 0/0；同时一般路径会将指数提前舍入为 BF16。
- **处理方法**：FP32 计算和显式共享内存规约，非有限最大值行写零；两组掩码行 NaN 计数均降至0。

- **报错现象**：原始 Cast 报 `requested operator implementation is not active`。
- **直接原因**：MetaX 未注册原生 Cast，当前分发器没有可用实现。
- **处理方法**：新增 MetaX 注册头、扩展整数输入分发和直接 INT64→BF16 转换；十组测试及逐比特往返通过。

- **报错现象**：初版批量 GEMM 测试传入可选 C 张量时触发 `EffectiveBeta` 中 `!c` 断言，进程中止。
- **直接原因**：当前固定版本 `src/base/gemm.h` 明确不支持该可选输入，测试超出了现有接口支持范围。
- **处理方法**：按真实接口改用无 C、alpha=.75、beta=0 的批量测试；BF16/F16 均 max_abs=0。没有更改无关的 C 输入支持范围。

- **报错现象**：源码搜索命令 `rg` 报 `command not found`；一次探索读取 `src/native/caster.h` 报文件不存在。
- **直接原因**：容器未安装 rg，且该探索路径不属于当前源码布局。
- **处理方法**：改用现有 grep 和真实 `src/native/cuda/...` 路径继续检查，未因此改动环境依赖。

- **报错现象**：构建输出包含旧算子 `RandomSampleInfinilm`、`ZerosInfinilm` 的弃用警告。
- **直接原因**：现有公共头文件仍保留旧接口。
- **处理方法**：如实保留构建日志；构建和运行均成功，未扩展本步范围。

- **报错现象**：首次暂存检查将补丁空白上下文行的单个空格报告为 `trailing whitespace`。
- **直接原因**：统一 diff 格式以一个空格标记上下文行，空白上下文行会被外层 Git 空白检查识别。
- **处理方法**：去除这些空白上下文行的单空格；`git apply --check` 和暂存区 `git diff --cached --check` 均成功。未更改补丁产生的源码内容。

- **报错现象**：HPCC/Mars 后端验证未执行。
- **直接原因**：当前容器无 HPCC/Mars SDK。
- **处理方法**：本步结论仅覆盖当前 MACA/MetaX 实机；不声明其他后端通过。

## **7. 下一步衔接**

- **已就绪的输出物**：安装在 `/data/.infini/lib/libinfiniops.so` 的修复库、可自动应用和还原的独立补丁、实际设备算子测试及统一五项验收入口；定制 PyTorch 版本和 ABI 均保持原值。
- **下一步计划**：`Step 2.2` 的具体工程内容以用户下一步要求为准；开始前加载 `env_setup.sh`，确认安装库、ABI=1、子模块干净并复用本步验收入口。本轮不开始未给定的下一步。

---

# **工作日志：Step 2.2 — Gemma 4 基础公共 MACA 核函数集**

## **1. 基本信息**

| 字段 | 内容 |
| ---- | -------------------------------------- |
| 所属阶段 | Phase 2（对应里程碑 M8） |
| 执行状态 | 已完成 |
| 运行环境 | x86_64 / MetaX C550，Wavefront=64，运行时可见显存65120 MiB / MACA 3.10.2.6 / mxcc 1.0.0，`-x maca` / Python 3.12.11 / PyTorch 2.10.0+metax3.10.2.6 / Transformers 5.24.1 / ABI=1 |
| 前置依赖 | Step 2.1（确认已满足），源码5759b64、目录表9d53f91；沿用Step 1.2真实E2B权重和真值包 |

## **2. 这一步干了什么（目标与结果摘要）**

- MACA是当前MetaX设备的软件开发套件，`.maca`文件由其mxcc编译器编译。本步实现Soft-Cap、设备端标量Clamp、有参/无参RMSNorm及Scaled Embedding四组公共核函数和可复用C++接口。
- Soft-Cap是限制数值范围的tanh变换；Clamp是按上下界裁剪元素的操作。本步按官方实际dtype顺序保留BF16中间舍入，Clamp直接从设备指针读取0-D标量，不把阈值复制回CPU。
- RMSNorm是按最后一维平方均值归一化的操作。本步使用FP32求和、256线程及显式共享内存规约，支持空权重指针及不能整除线程块的隐藏维度。Scaled Embedding是查表后乘缩放系数的操作，缩放系数先转BF16。
- 安装InfiniLM并真实读取模型权重和旧真值包完成对账；为缺少输入记录的Norm重放相同官方前向，确认原有输出逐比特匹配后采集输入。五项门禁及两套回归均通过，显存860→860 MiB。
- 若缺少本步接口，后续公共核函数调用无法链接；若忽略Embedding和Soft-Cap的BF16中间舍入，真实真值对账会偏离；若把四维非连续布局直接传给连续指针接口，Norm会计算错误。本步未开始下一阶段完整模型接入。

## **3. 具体怎么干的（按执行顺序逐项记录）**

### **3.1 核实官方源码、真实权重及真值内容**

- **目的**：锁定计算和舍入顺序，并确认哪些Norm输入需要补充采集。
- **执行命令**：所有远程命令组都先执行环境恢复入口；测试内的`audit_formulas()`使用`inspect.getsourcelines`记录完整类源码与精确行号。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git status --short
  cat AGENTS.md
  cat csrc/models/gemma4/kernels/gemma4_maca_compat.h
  cat xmake.lua
  sed -n '308,340p' /opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py
  ```

- **涉及文件与改动说明**：读取官方`modeling_gemma4.py`、真实`/data/models/gemma-4-E2B-it/model.safetensors`、`artifacts/gemma4_golden/E2B/golden_micro_E2B.safetensors`和`golden_suite_E2B.json`，这些文件均未修改。Safetensors是保存张量及其类型、形状的文件格式；本步通过其`safe_open`直接读取权重。
- **关键参数与决策依据**：
  - 官方源文件SHA-256：`69d847d13ee6fccfe7ee9621b45330b74890eff3b496ba0f210f577713992d6c`。
  - 第1421–1432行Embedding：第1429行创建FP32缩放缓冲，第1432行先转为权重dtype，再与查表结果相乘。H=1536，sqrt(H)的FP32值约39.1918373，BF16值39.25；BF16是16位浮点格式，FP32是32位浮点格式。
  - 第196–214行RMSNorm：第211行输入转FP32，第206行计算平方均值加eps，第208行用`pow(...,-0.5)`；第213行直接乘FP32权重，没有`+1`；第214行恢复输入dtype。无参路径跳过权重乘法。
  - 第1920–1923行文本Soft-Cap：除cap、tanh、乘cap三次独立张量运算；真实logits是BF16，每次运算均有BF16舍入。文本cap=30。
  - 第312–314行音频Q/K/V转FP32；第336–339行音频Soft-Cap按FP32执行同样三步。因此同时提供BF16与FP32入口，并测试cap=30/50。
  - 第167–193行ClippableLinear：第179–182行以0-D FP32缓冲初始化阈值，当前真实checkpoint阈值dtype为BF16；第186行裁剪输入，第191行裁剪输出。接口另支持单边空指针。
  - 真值包共48个张量；选中层为0、4、13、14、15。第15层复用KV，没有k_norm/v_norm模块，因此原真值中共有13项q/k/v Norm输出。

### **3.2 实现公共核函数和C++发射接口**

- **目的**：提供后续阶段直接复用的设备端计算接口。
- **执行命令**：源码写入后由真实构建验证；检查了编译参数和新增文件的自动编译记录。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/build_infinilm.sh > build/gemma4-step2.2/build.log 2>&1
  grep -n -E 'compiling.maca|ffp-contract|Successfully installed' build/gemma4-step2.2/validation-build.log
  ```

- **涉及文件与改动说明**：
  - `csrc/models/gemma4/kernels/gemma4_common_kernels.h`（新建）：声明`softcap_bf16`、`softcap_f32`、`clamp_0d_bf16`、`rmsnorm_bf16`及INT32/INT64两个`embedding_scaled_bf16`重载；明确调用者提供连续设备缓冲、正确长度和流完成前的生命周期。
  - `csrc/models/gemma4/kernels/gemma4_common_kernels.maca`（新建）：复用已有兼容头的BF16类型、RNE转换及受检宏。RNE是最近值且中点取偶数的舍入规则。BF16 Soft-Cap显式保留除法、tanh、乘法三处舍入；FP32分支先求float倒数再相乘，复现本机PyTorch标量除法结果。Clamp直接读`d_min[0]`/`d_max[0]`，支持上下界任一为空；RMSNorm只最终写回BF16，空权重跳过乘法；Embedding先把sqrt(H)转BF16，索引在设备端读取。
  - `xmake.lua`（修改）：保留已有`.maca`通配编译，补齐公共头依赖并添加`-ffp-contract=off`，防止平方求和被隐式融合为不同舍入顺序。
- **关键参数与决策依据**：线程块256，是Wavefront-64的4倍。元素核函数使用Grid-Stride循环，即线程按整个网格线程总数递增处理索引，最多4096块。RMSNorm使用`__shared__ float partial[256]`及每级`__syncthreads()`折半规约，最多65535块并循环处理行。六个发射位置末尾均调用`GEMMA4_CHECK_KERNEL_LAUNCH`，该宏检查发射错误，并在已有同步调试开关开启时检查执行错误。非法cap、维度、eps和无裁剪上下界均在主机元数据检查阶段抛出异常；阈值内容不复制回主机。Embedding有效ID范围是调用者前置条件，设备分支避免越界读取。HPCC/Mars无SDK，未执行实机验证。

### **3.3 接入Python并采集可核对的真实Norm输入**

- **目的**：从Python传入真实设备指针，且不伪造旧真值包中不存在的Norm输入。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  mx-smi > build/gemma4-step2.2/baseline-smi.log
  env LD_PRELOAD="$PWD/build/gemma4-step2.1/libstep21_copy_guard.so${LD_PRELOAD:+:$LD_PRELOAD}" \
      python3 -u tests/gemma4/test_step2_2_common_kernels.py \
      > build/gemma4-step2.2/operators.log 2>&1
  ```

- **涉及文件与改动说明**：`csrc/models/gemma4/gemma4_common_kernels_bindings.cpp`（新建）通过Pybind11提供五个Python接口，其中Embedding通过索引类型参数选择两个C++重载。Pybind11是把C++函数导出给Python的绑定库；接口释放Python解释器锁并传入当前设备流。`csrc/pybind11/bindings.cc`（修改）在MetaX条件下注册新接口。`tests/gemma4/test_step2_2_common_kernels.py`（新建）直接读取原始权重和真值，并按原suite的eager注意力设置、真实token和mask重放官方模型；13项已有Norm输出及最终logits通过原始字节比较。另采集5项input_layernorm官方输出作为补充参考，明确这些输出不在旧真值包内。
- **关键参数与决策依据**：固定种子20260404，关闭TF32，开启确定性计算，纯离线读取。权重路径为真实checkpoint，Embedding测试使用完整`[262144,1536]`表和原真值token。模型权重和输入采集发生在被测核函数拷贝监视窗口外；四类核函数发射和等待执行发生在窗口内。重放输入仅缓存于忽略目录`build/gemma4-step2.2/replayed_norm_inputs.pt`，不修改原真值包。

### **3.4 执行统一定量验收和回归**

- **目的**：验证精度、舍入、错误处理、设备端执行与进程退出后的显存。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/validate_step2_2.sh > build/gemma4-step2.2/validation.log 2>&1
  cat build/gemma4-step2.2/acceptance.json
  ```

- **涉及文件与改动说明**：`scripts/gemma4/validate_step2_2.sh`（新建）依次构建安装InfiniLM、构建已有拷贝监视库、执行本步测试、执行Step 1.1和Step 2.1验收，然后检查递归子模块及显存。沿用`build_infinilm.sh`中的`pip install -e . --no-build-isolation --no-deps`，未解析或安装新PyTorch。测试静态检查每个发射包装函数的宏位置，并在运行时统计每类调用和拷贝次数。
- **关键参数与决策依据**：抽取3个真实视觉/音频模块的input/output上下界，18组双边/单边测试，每组1,100,003元素；Embedding测试INT32/INT64；Norm测试真实13+5项和隐藏维256、512、1536、2560、2816、5376、257、769的有参/无参路径；Soft-Cap使用原真值`[1,16,262144]` logits，cap30对比原输出，cap50对原输入重算官方公式，同时测试原地/异地和音频宽度65537。测试比例使用相等元素整数计数除以元素总数，避免浮点均值把100%输出显示为略小于1。

### **3.5 单文件日志追加与GitHub备份**

- **目的**：保存可复现源码、测试和真实验收数值。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git diff --check
  git status --short
  git add xmake.lua csrc/pybind11/bindings.cc csrc/models/gemma4/gemma4_common_kernels_bindings.cpp csrc/models/gemma4/kernels/gemma4_common_kernels.h csrc/models/gemma4/kernels/gemma4_common_kernels.maca tests/gemma4/test_step2_2_common_kernels.py scripts/gemma4/validate_step2_2.sh worklogs/WORKLOG.md
  git diff --cached --check
  git diff --cached --name-only
  git commit -m "feat(gemma4): add MACA common kernels and golden tests"
  git push origin feat/gemma4-metax
  git rev-parse HEAD
  git ls-remote origin refs/heads/feat/gemma4-metax
  ```

- **涉及文件与改动说明**：只追加`worklogs/WORKLOG.md`并更新顶部目录表，未创建独立Step日志；既有`AGENTS.md`规范和`.gitignore`脚本/日志放行规则继续生效，无需修改。
- **关键参数与决策依据**：只暂存明确列出的8个文件；不提交`build/`、`.so`、权重或`artifacts/`。源码提交`7e36b60a06503f18ba554379f7df254424b6bba5`已推送并验证本地/远程一致；目录表以独立文档提交回填`7e36b60`，最终HEAD一致性在交付时给出。

## **4. 文件变更清单**

| 文件路径 | 操作类型（新建/修改/删除） | 作用说明 |
| ----- | -------------- | ---- |
| `csrc/models/gemma4/kernels/gemma4_common_kernels.h` | 新建 | 公共C++接口和缓冲区契约 |
| `csrc/models/gemma4/kernels/gemma4_common_kernels.maca` | 新建 | 四组设备核函数及六个受检发射入口 |
| `csrc/models/gemma4/gemma4_common_kernels_bindings.cpp` | 新建 | Python原始设备指针测试接口 |
| `csrc/pybind11/bindings.cc` | 修改 | 注册新绑定 |
| `xmake.lua` | 修改 | 头文件依赖和显式浮点编译参数 |
| `tests/gemma4/test_step2_2_common_kernels.py` | 新建 | 官方重放、真实权重/真值对账及边界测试 |
| `scripts/gemma4/validate_step2_2.sh` | 新建 | 五项统一验收和历史回归 |
| `worklogs/WORKLOG.md` | 修改 | 单文件追加日志、目录表回填 |

## **5. 验收测试与定量门禁核对**

- **验证命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/validate_step2_2.sh > build/gemma4-step2.2/validation.log 2>&1
  cat build/gemma4-step2.2/acceptance.json
  ```

- **门禁核对表**：

| 序号 | 验收项 | 目标标准 | 实测结果（附关键原始输出） | 结论 |
| -- | --- | ---- | ------------- | ----------- |
| 1 | 设备0-D Clamp | 真实视觉/音频阈值，双边/单边，大张量逐比特相等 | 18组，每组1,100,003元素，max_abs=0、ULP=0、bitwise=100% | PASS |
| 2 | Scaled Embedding | INT32/INT64均与原主词嵌入逐比特相等 | 两组均max_abs=0、ULP=0、bitwise=100%、cos=1；sqrt(H)先舍入为39.25 | PASS |
| 3 | RMSNorm与Soft-Cap | cos>0.999999、bitwise≥99.9%、ULP≤1、无NaN/Inf | 34组Norm及8组Soft-Cap通过；全部有限；最小bitwise=99.995930989583%，最大ULP=1 | PASS |
| 4 | 受检发射和无CPU回退 | 全部发射受检，设备回主机0次，非法元数据报错 | launch_sites=6、check_sites=6；共62次成功调用；D2H=0、H2D=0；6项非法参数均抛异常 | PASS |
| 5 | 历史回归与显存 | Step 1.1/2.1全部通过，显存860±2 MiB | STEP_1_1_ALL_GATES_PASS、STEP_2_1_ALL_5_GATES_PASS；baseline=860、after_exit=860、delta=0 MiB；子模块干净 | PASS |

以下逐项保留真实比对结果。`bitwise_equal_ratio`按原dtype的每元素原始字节比较；`max_bf16_ulp`是BF16有序编码距离，正负零按同一数值处理；`cos_sim`以FP64计算，可能存在约1e-15的舍入偏差。`official_replay.*input_layernorm`是补充采集的官方参考，其余`text_s16.*`对应原真值包。cap50参考由原真实logits输入执行官方公式得到，并非声称旧真值包含有cap50输出。

| 比对项 | max_abs | max_bf16_ulp | bitwise_equal_ratio | cos_sim | 结论 |
| --- | --- | --- | --- | --- | --- |
| `model.vision_tower.encoder.layers.0.self_attn.q_proj.input_both` | 0 | 0 | 1 | 0.99999999999999978 | PASS |
| `model.vision_tower.encoder.layers.0.self_attn.q_proj.input_lower` | 0 | 0 | 1 | 1 | PASS |
| `model.vision_tower.encoder.layers.0.self_attn.q_proj.input_upper` | 0 | 0 | 1 | 1.0000000000000004 | PASS |
| `model.vision_tower.encoder.layers.0.self_attn.q_proj.output_both` | 0 | 0 | 1 | 1.0000000000000002 | PASS |
| `model.vision_tower.encoder.layers.0.self_attn.q_proj.output_lower` | 0 | 0 | 1 | 1.0000000000000002 | PASS |
| `model.vision_tower.encoder.layers.0.self_attn.q_proj.output_upper` | 0 | 0 | 1 | 0.99999999999999978 | PASS |
| `model.audio_tower.layers.0.feed_forward1.ffw_layer_1.input_both` | 0 | 0 | 1 | 1 | PASS |
| `model.audio_tower.layers.0.feed_forward1.ffw_layer_1.input_lower` | 0 | 0 | 1 | 1 | PASS |
| `model.audio_tower.layers.0.feed_forward1.ffw_layer_1.input_upper` | 0 | 0 | 1 | 0.99999999999999967 | PASS |
| `model.audio_tower.layers.0.feed_forward1.ffw_layer_1.output_both` | 0 | 0 | 1 | 1.0000000000000004 | PASS |
| `model.audio_tower.layers.0.feed_forward1.ffw_layer_1.output_lower` | 0 | 0 | 1 | 1 | PASS |
| `model.audio_tower.layers.0.feed_forward1.ffw_layer_1.output_upper` | 0 | 0 | 1 | 0.99999999999999967 | PASS |
| `model.audio_tower.layers.1.feed_forward1.ffw_layer_1.input_both` | 0 | 0 | 1 | 1 | PASS |
| `model.audio_tower.layers.1.feed_forward1.ffw_layer_1.input_lower` | 0 | 0 | 1 | 0.99999999999999989 | PASS |
| `model.audio_tower.layers.1.feed_forward1.ffw_layer_1.input_upper` | 0 | 0 | 1 | 1.0000000000000002 | PASS |
| `model.audio_tower.layers.1.feed_forward1.ffw_layer_1.output_both` | 0 | 0 | 1 | 1 | PASS |
| `model.audio_tower.layers.1.feed_forward1.ffw_layer_1.output_lower` | 0 | 0 | 1 | 1 | PASS |
| `model.audio_tower.layers.1.feed_forward1.ffw_layer_1.output_upper` | 0 | 0 | 1 | 1.0000000000000002 | PASS |
| `golden_embedding_torch.int32` | 0 | 0 | 1 | 1 | PASS |
| `golden_embedding_torch.int64` | 0 | 0 | 1 | 1 | PASS |
| `official_replay.text_s16.layer_0.input_layernorm` | 0 | 0 | 1 | 1 | PASS |
| `text_s16.layer_0.q_norm` | 0 | 0 | 1 | 1 | PASS |
| `text_s16.layer_0.k_norm` | 0 | 0 | 1 | 0.99999999999999989 | PASS |
| `text_s16.layer_0.v_norm` | 0 | 0 | 1 | 1 | PASS |
| `official_replay.text_s16.layer_4.input_layernorm` | 0 | 0 | 1 | 1.0000000000000002 | PASS |
| `text_s16.layer_4.q_norm` | 0 | 0 | 1 | 1 | PASS |
| `text_s16.layer_4.k_norm` | 0 | 0 | 1 | 1 | PASS |
| `text_s16.layer_4.v_norm` | 0 | 0 | 1 | 1 | PASS |
| `official_replay.text_s16.layer_13.input_layernorm` | 0 | 0 | 1 | 1.0000000000000004 | PASS |
| `text_s16.layer_13.q_norm` | 0 | 0 | 1 | 1 | PASS |
| `text_s16.layer_13.k_norm` | 0 | 0 | 1 | 1 | PASS |
| `text_s16.layer_13.v_norm` | 0 | 0 | 1 | 1 | PASS |
| `official_replay.text_s16.layer_14.input_layernorm` | 0 | 0 | 1 | 1 | PASS |
| `text_s16.layer_14.q_norm` | 0 | 0 | 1 | 0.99999999999999978 | PASS |
| `text_s16.layer_14.k_norm` | 0 | 0 | 1 | 1 | PASS |
| `text_s16.layer_14.v_norm` | 0 | 0 | 1 | 0.99999999999999989 | PASS |
| `official_replay.text_s16.layer_15.input_layernorm` | 0 | 0 | 0.99995930989583337 | 1.0000000000000002 | PASS |
| `text_s16.layer_15.q_norm` | 0 | 0 | 1 | 1.0000000000000002 | PASS |
| `rmsnorm_hidden_256_scale_True` | 0 | 0 | 1 | 1 | PASS |
| `rmsnorm_hidden_256_scale_False` | 0 | 0 | 1 | 1.0000000000000002 | PASS |
| `rmsnorm_hidden_512_scale_True` | 0 | 0 | 1 | 1 | PASS |
| `rmsnorm_hidden_512_scale_False` | 0 | 0 | 1 | 1 | PASS |
| `rmsnorm_hidden_1536_scale_True` | 0 | 0 | 1 | 0.99999999999999989 | PASS |
| `rmsnorm_hidden_1536_scale_False` | 0 | 0 | 1 | 0.99999999999999978 | PASS |
| `rmsnorm_hidden_2560_scale_True` | 0 | 0 | 1 | 0.99999999999999989 | PASS |
| `rmsnorm_hidden_2560_scale_False` | 0 | 0 | 1 | 1 | PASS |
| `rmsnorm_hidden_2816_scale_True` | 0 | 0 | 1 | 1 | PASS |
| `rmsnorm_hidden_2816_scale_False` | 0 | 0 | 1 | 1 | PASS |
| `rmsnorm_hidden_5376_scale_True` | 0.0078125 | 1 | 0.99996717436974791 | 0.99999999962403718 | PASS |
| `rmsnorm_hidden_5376_scale_False` | 0 | 0 | 1 | 1 | PASS |
| `rmsnorm_hidden_257_scale_True` | 0 | 0 | 1 | 0.99999999999999978 | PASS |
| `rmsnorm_hidden_257_scale_False` | 0 | 0 | 1 | 1 | PASS |
| `rmsnorm_hidden_769_scale_True` | 0 | 0 | 1 | 1 | PASS |
| `rmsnorm_hidden_769_scale_False` | 0 | 0 | 1 | 1 | PASS |
| `golden_logits_softcap_30.0` | 0 | 0 | 1 | 1 | PASS |
| `golden_logits_softcap_30.0_inplace` | 0 | 0 | 1 | 1 | PASS |
| `golden_logits_softcap_50.0` | 0 | 0 | 1 | 1 | PASS |
| `golden_logits_softcap_50.0_inplace` | 0 | 0 | 1 | 1 | PASS |
| `audio_softcap_bf16_30.0` | 0 | 0 | 1 | 0.99999999999999833 | PASS |
| `audio_softcap_bf16_50.0` | 0 | 0 | 1 | 0.99999999999999978 | PASS |
| `audio_softcap_f32_30.0` | 0 | 0 | 1 | 1.0000000000000013 | PASS |
| `audio_softcap_f32_50.0` | 0 | 0 | 1 | 1.0000000000000013 | PASS |

真实0-D裁剪阈值：

| 真实权重前缀 | 阈值组 | BF16下界 | BF16上界 | 维度 |
| --- | --- | --- | --- | --- |
| `model.vision_tower.encoder.layers.0.self_attn.q_proj.` | input | -6.375 | 6.3125 | 0-D |
| `model.vision_tower.encoder.layers.0.self_attn.q_proj.` | output | -11.3125 | 11.1875 | 0-D |
| `model.audio_tower.layers.0.feed_forward1.ffw_layer_1.` | input | -12.875 | 12.8125 | 0-D |
| `model.audio_tower.layers.0.feed_forward1.ffw_layer_1.` | output | -40.0 | 39.75 | 0-D |
| `model.audio_tower.layers.1.feed_forward1.ffw_layer_1.` | input | -12.1875 | 12.125 | 0-D |
| `model.audio_tower.layers.1.feed_forward1.ffw_layer_1.` | output | -27.625 | 27.375 | 0-D |

原始结果保留在`build/gemma4-step2.2/{operators.json,acceptance.json,operators.log,validation.log,validation-build.log,step1_1-regression.log,step2_1-regression.log,after-smi.log}`，不纳入Git。最终标记：`STEP_2_2_ALL_5_GATES_PASS`。

## **6. 遇到的问题与解决记录**

- **报错现象**：首次挂钩第15层k_norm时报`AttributeError: 'Gemma4TextAttention' object has no attribute 'k_norm'`。
- **直接原因**：该层复用已有KV，官方实现不创建k_norm/v_norm。
- **处理方法**：按真实模块存在性注册挂钩；采集13项已有Norm输出和5项层输入Norm，不伪造缺失模块。

- **报错现象**：首次真实q/k/v Norm对账失败，例如第0层q_norm的cos=0.840562324900809；随机连续矩阵测试通过。
- **直接原因**：本机PyTorch将CPU连续四维张量移到MetaX后改成channels-last布局。例如`[1,16,8,256]`设备步长变为`[32768,1,4096,16]`，而公共核函数接受连续缓冲。
- **处理方法**：调用方在传指针前执行`.contiguous()`并断言布局；保留传输后的真实步长记录。重跑后13项原真值Norm数值误差均为0，原真值和门禁均未修改。

- **报错现象**：初版FP32 Soft-Cap在cap30出现`max_abs=3.814697265625e-06`。
- **直接原因**：直接FP32除法和本机PyTorch标量除法的舍入顺序不同。
- **处理方法**：FP32分支使用float倒数后相乘；cap30/50最终均逐比特匹配。BF16分支始终保留每步BF16舍入。

- **报错现象**：部分RMSNorm并非100%原始字节相同。
- **直接原因**：显式FP32规约及rsqrt与官方pow/规约顺序存在有限舍入差异；第15层input_layernorm有1个正负零差异，数值误差0；5376维有参随机样例有3个元素相差1 BF16 ULP。
- **处理方法**：如实记录误差；这些样例仍满足用户规定的cos>0.999999、逐比特相等比例≥99.9%、至多1 BF16 ULP及零NaN/Inf，不降低阈值。

- **报错现象**：读取长时间无标准输出的SSH命令时，本地连接读取报`TimeoutError`。
- **直接原因**：本地SSH读取超时，远程重定向到文件的验收进程仍继续执行。
- **处理方法**：重新连接检查远程进程、验收JSON和最终完成标记；以实际完成的断言与输出确认结果，未将连接超时当作算子失败或假定验收通过。


- **直接原因**：当前环境没有对应SDK。
- **处理方法**：本步结果只声明MACA/MetaX实机通过，保留现有兼容头及双栈编译选择。

## **7. 下一步衔接**

- **已就绪的输出物**：已安装InfiniLM中的四类设备核函数、公共C++声明、Python绑定、真实E2B对账测试和统一验收入口；原定制PyTorch与ABI保持不变。
- **下一步计划**：`Step 2.3`的工程范围以用户后续要求为准。开始前加载恢复脚本，核对ABI=1、连续布局契约、模型路径和本步验收结果；本轮不执行未给定的下一步。

---

# **工作日志：Step 3.1 — Gemma4Config 与逐层 LayerSpec 自动派发器**

## **1. 基本信息**

| 字段 | 内容 |
| ---- | -------------------------------------- |
| 所属阶段 | Phase 3（对应里程碑 M9–M10）；Phase 2（M8）已在 Step 2.2 完成 |
| 执行状态 | 已完成 |
| 运行环境 | x86_64 / MetaX C550，Wavefront=64 / MACA 3.10.2.6 / mxcc 1.0.0，`-x maca` / Python 3.12.11 / PyTorch 2.10.0+metax3.10.2.6 / Transformers 5.24.1 / ABI=1 |
| 前置依赖 | Step 2.2（确认已满足），源码7e36b60、目录表763ee4d；本地完整模型及已有三套验收入口可用 |

## **2. 这一步干了什么（目标与结果摘要）**

- Gemma4Config是解析模型JSON配置的C++结构体，LayerSpec是记录每层注意力几何、共享来源及前馈宽度的结构体。本步复用已有nlohmann/json库完成字段解析、默认值、校验和逐层派发，没有模型名称分支。
- 仅从ModelScope下载三份补充官方config.json，共13,581字节，未下载其他模型权重。使用四款官方模型的meta实例完成167/167层核对；meta是只保留张量形状、不分配真实参数存储的PyTorch设备。
- 仅读取本地权重文件263,960字节头部，核对35层共210项形状/运行投影缺失关系。发现40个共享层冗余K/V张量物理存在，用户明确同意按官方忽略规则验收，原权重文件没有修改。K/V表示注意力的键和值。
- 新增只读Python检查接口及统一五项验收脚本；三套历史回归通过，显存恢复860 MiB，递归子模块干净。
- 若不先确定这些规则，后续全局层会分配错误的KV头数，共享层会重复建立投影，MLP可能错用6144而非12288的宽度，最终出现权重形状不匹配或缓存来源错误。本步不执行后续模型运行时接入。

## **3. 具体怎么干的（按执行顺序逐项记录）**

### **3.1 实查官方配置、模块及逐层规则**

- **目的**：以Transformers 5.24.1实际代码确定推导逻辑。
- **执行命令**：所有远程命令组均先执行环境恢复入口。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git status --short
  cat AGENTS.md
  cat /opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/configuration_gemma4.py
  cat /data/models/gemma-4-E2B-it/config.json
  sed -n '1045,1133p' /opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py
  sed -n '1125,1185p' /opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py
  sed -n '1330,1421p' /opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py
  sed -n '1530,1610p' /opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py
  ls third_party/json/single_include/nlohmann/json.hpp
  ```

- **涉及文件与改动说明**：读取官方`configuration_gemma4.py`、`modeling_gemma4.py`和`modeling_rope_utils.py`，未改动官方代码。读取现有JSON子模块头文件；没有手写JSON字符串解析器。JSON是本任务使用的结构化配置文件格式。
- **关键参数与决策依据**：
  - `Gemma4Config`顶层与`text_config`、`vision_config`、`audio_config`分开保留；视觉/音频塔按子配置是否非null判断。官方模型源码第2231、2235行直接以此创建模块。
  - 配置源码第183–224行：未给`layer_types`时按5个滑窗加1个全局层生成；末层强制为`full_attention`。`use_bidirectional_attention="all"`时滑窗变为`window//2+1`；`"vision"`保留原窗口。全局层采用`global_head_dim`；仅当`attention_k_eq_v`开启且`num_global_key_value_heads`非空时覆盖全局KV头数。显式`per_layer_config`存在时不再自动生成全局覆盖。
  - 模型源码第1154–1156行：`attention_k_eq_v`只在非滑窗层生效，注意力`attn_scaling=1.0`。该缩放不使用head_dim或query_pre_attn_scalar的平方根倒数。
  - 配置源码第226–249行：`first_shared_layer = num_hidden_layers - num_kv_shared_layers`，后缀层为reuse，前缀中每种层类型的最后一层为store来源。复用层按同类型来源映射，生产层的来源记自身。
  - 模型源码第1054–1059行：`use_double_wide_mlp = config.use_double_wide_mlp and is_kv_shared_layer`；只有满足这两个条件才乘2。
  - RoPE是按位置旋转注意力向量维度的编码。官方proportional实现保留完整head_dim，前`floor(partial_rotary_factor*head_dim/2)`个频率非零，其余为零；按rotate_half连接两段。全局512维、partial=0.25时旋转`[0,64)`及`[256,320)`，factor用于频率除法。逐层测试调用官方RoPE函数和`apply_rotary_pos_emb`验证非连续切片。
  - 模型源码第1345–1355行：PLE按`hidden_size_per_layer_input`是否非零创建；MoE按`enable_moe_block`创建router和experts。PLE表示逐层附加输入嵌入；MoE表示按路由选择专家前馈模块的结构。
  - `hidden_activation`、`rms_norm_eps`、`final_logit_softcapping`、`tie_word_embeddings`及特殊Token ID均独立保留。Token ID是词表中的整数编号。顶层PAD/BOS实际为null，文本层为0/2；顶层EOS为`[1,106]`，文本EOS为1，不能合并丢失信息。

### **3.2 仅获取三款官方配置文件**

- **目的**：验证四款模型全部167层，同时避免下载额外权重。
- **执行命令**：先使用ModelScope的`model_file_download(model_id, 'config.json', local_dir=...)`逐文件下载，随后固化为可复现入口并实际运行：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  python3 scripts/gemma4/fetch_gemma4_configs.py > build/gemma4-step3.1/config-downloads.json
  ```

- **涉及文件与改动说明**：`scripts/gemma4/fetch_gemma4_configs.py`（新建）仅请求`google/gemma-4-E4B-it`、`google/gemma-4-31B-it`、`google/gemma-4-26B-A4B-it`各自的`config.json`，写到`/data/models/<model>/config.json`。这些文件均在仓库外，不提交Git。
- **关键参数与决策依据**：三份文件分别为5145、4621、3815字节，共13,581字节，全部成功；31B和26B-A4B的audio_config确为null。四份配置校验值如下。

| 官方模型 | 字节数 | config.json SHA-256 |
| --- | --- | --- |
| google/gemma-4-E2B-it | 4954 | `1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330` |
| google/gemma-4-E4B-it | 5145 | `33b10c02df3c2e8536cf323d29d53262aaa2f4d11dbe19bc729373fbe90295d4` |
| google/gemma-4-31B-it | 4621 | `e967dd38bc5cfd38bd09a995a7bf4a754075df2b46aba68f7fbb5a791e6d8dd1` |
| google/gemma-4-26B-A4B-it | 3815 | `ed0c1eb3633de771906e9ba004a44cc5635bcc06ee2062077c3d2e88a50707d3` |

### **3.3 实现C++解析器、LayerSpec及只读绑定**

- **目的**：由配置字段推导每层结构，并对非法输入抛出明确异常。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/build_infinilm.sh > build/gemma4-step3.1/build.log 2>&1
  python3 -u tests/gemma4/test_step3_1_layer_specs.py > build/gemma4-step3.1/layer_specs.log 2>&1
  ```

- **涉及文件与改动说明**：
  - `csrc/models/gemma4/gemma4_config.hpp`（新建）：定义配置结构和逐层结构，包含Q/KV头数、head_dim、RoPE参数及切片起点、缩放、投影存在标志、共享来源、Dense宽度、PLE和MoE字段；保存完整原始配置和归一化塔子配置。
  - `csrc/models/gemma4/gemma4_config.cpp`（新建）：实现`from_json`、`from_json_string`、默认值处理、同类型Shared-KV来源派发、全局KV覆盖门控、Double-Wide规则及整数/范围/层数/共享来源校验；异常统一为带`[Gemma4Config]`前缀的`std::runtime_error`。没有任何模型名称匹配。
  - `csrc/models/gemma4/gemma4_config_bindings.cpp`（新建）：提供`gemma4_parse_config(path)`与可选字符串接口。所有解析和派发在C++完成；Python标准库json仅把结果序列化字符串转成独立dict。
  - `csrc/pybind11/bindings.cc`（修改）：注册配置检查接口。既有`xmake.lua`递归`csrc/**.cpp`规则已自动包含两个新CPP，无需重复添加文件或修改构建规则。
- **关键参数与决策依据**：ABI保持1，复用既有`--no-build-isolation --no-deps`安装流程。Shared-KV来源必须是更早的同类型拥有者，头维和KV头数必须兼容；独立模型不接受没有生产者的全层reuse。LayerSpec中未启用的MoE维度为0，原始null字段仍保留。显式逐层覆盖支持已实现的几何/激活/归一化/RoPE字段，其他覆盖明确报错，不静默忽略。原始顶层Token ID、文本Token ID及有效Token ID分别输出。

### **3.4 物理权重核对、门禁差异处理及统一验收**

- **目的**：同时验证官方实际模块、磁盘真实权重、静态约束和错误路径。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  python3 -u tests/gemma4/test_step3_1_layer_specs.py > build/gemma4-step3.1/layer_specs.log 2>&1
  bash scripts/gemma4/validate_step3_1.sh > build/gemma4-step3.1/validation.log 2>&1
  git diff --check
  bash -n scripts/gemma4/validate_step3_1.sh
  ```

- **涉及文件与改动说明**：`tests/gemma4/test_step3_1_layer_specs.py`（新建）在meta设备实例化四款官方完整模型，逐层读取实际模块、投影形状、缓存store/reuse标志、MLP宽度、PLE门和专家参数形状。权重检查使用8字节长度字段读取JSON头，不加载张量数据。`scripts/gemma4/validate_step3_1.sh`（新建）构建安装后执行本步测试和Step 1.1、2.1、2.2全部入口，最后验证显存及子模块。
- **关键参数与决策依据**：
  - 167/167层完成，报告字段断言计数为5835，失败列表为空；另完成末尾零显存及40个冗余投影计数检查。
  - 物理文件第15层`k_proj.weight`实际为`[256,1536]`，原“共享层磁盘张量必须不存在”断言首次失败。完整检查确认20个共享层共40个K/V投影仍保留在原文件。
  - 官方模型源码第1582–1588行把共享层k_proj/v_proj/k_norm/v_norm列入`_keys_to_ignore_on_load_unexpected`。运行模块不创建这些投影，与原始checkpoint仍有冗余权重同时成立。
  - 已向用户给出上述真实证据，用户明确回复：**“按官方真实行为验收，并在日志记录差异”**。因此第2门禁改为：核对全部210项真实形状，验证40个冗余权重的形状与BF16类型、官方忽略前缀匹配及对应运行投影不存在。保留`original_absence_gate=FAIL`作为事实记录，批准后的`official_checkpoint_gate=PASS`作为验收结论；未修改权重或owns_kv规则。
  - 只读取头部263,960字节，张量数据读取0字节。10项非法输入全部抛RuntimeError；模型名称和CPU回退标记扫描均0；解析测试前后PyTorch CUDA分配均0字节。

### **3.5 单文件日志追加、提交与远程校验**

- **目的**：把源码、测试和用户确认后的真实验收结果一起备份。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git diff --check
  git status --short
  git add csrc/models/gemma4/gemma4_config.hpp csrc/models/gemma4/gemma4_config.cpp csrc/models/gemma4/gemma4_config_bindings.cpp csrc/pybind11/bindings.cc scripts/gemma4/fetch_gemma4_configs.py tests/gemma4/test_step3_1_layer_specs.py scripts/gemma4/validate_step3_1.sh worklogs/WORKLOG.md
  git diff --cached --check
  git diff --cached --name-only
  git commit -m "feat(gemma4): derive config and per-layer geometry from JSON"
  git push origin feat/gemma4-metax
  git rev-parse HEAD
  git ls-remote origin refs/heads/feat/gemma4-metax
  ```

- **涉及文件与改动说明**：`worklogs/WORKLOG.md`追加本节并更新目录表，保留原日志。既有`.gitignore`已放行`scripts/gemma4/*.sh`和`worklogs/*.md`，`AGENTS.md`规范继续生效，无需修改。
- **关键参数与决策依据**：只暂存8个明确文件，不含build、动态库、artifacts或下载配置目录。源码提交`5f3b9ef96a8b94ec80765bf2d302c347ceb8afda`已推送，首次推送后本地与远程一致；目录表另用文档提交回填`5f3b9ef`，最终HEAD一致性在交付时给出。

## **4. 文件变更清单**

| 文件路径 | 操作类型（新建/修改/删除） | 作用说明 |
| ----- | -------------- | ---- |
| `csrc/models/gemma4/gemma4_config.hpp` | 新建 | 配置和LayerSpec公共结构 |
| `csrc/models/gemma4/gemma4_config.cpp` | 新建 | JSON解析、校验及配置驱动派发 |
| `csrc/models/gemma4/gemma4_config_bindings.cpp` | 新建 | 只读Python检查接口 |
| `csrc/pybind11/bindings.cc` | 修改 | 注册新接口 |
| `scripts/gemma4/fetch_gemma4_configs.py` | 新建 | 仅下载三款官方配置 |
| `tests/gemma4/test_step3_1_layer_specs.py` | 新建 | 167层、物理头部、静态扫描及非法输入检查 |
| `scripts/gemma4/validate_step3_1.sh` | 新建 | 五项统一验收及三套历史回归 |
| `worklogs/WORKLOG.md` | 修改 | 追加日志、用户确认事项及目录表 |

## **5. 验收测试与定量门禁核对**

- **验证命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/validate_step3_1.sh > build/gemma4-step3.1/validation.log 2>&1
  cat build/gemma4-step3.1/acceptance.json
  ```

- **门禁核对表**：

| 序号 | 验收项 | 目标标准 | 实测结果（附关键原始输出） | 结论 |
| -- | --- | ---- | ------------- | ----------- |
| 1 | 四模型官方结构映射 | 167层逐字段零差异 | 35+42+60+30=167/167；报告field_assertions=5835，failures=[]；meta参数设备正确，CUDA分配0→0字节 | PASS |
| 2 | 物理权重与运行投影（用户批准口径） | 210项物理形状与运行存在性分别验证，冗余权重符合官方忽略规则 | 35/35层、210项通过；40个冗余K/V投影形状和BF16类型正确，匹配官方忽略前缀，运行模块中不存在；读取头部263960字节，张量数据0字节；原磁盘缺失断言FAIL事实保留 | PASS |
| 3 | 无模型名及CPU回退标记 | 两种扫描匹配数均0 | model_name_matches=0，cpu_fallback_matches=0 | PASS |
| 4 | 非法配置容错 | 明确RuntimeError，不崩溃 | 10/10项通过：路径、JSON、model_type、层长度、缺少KV生产者、全层共享、负头数、非整数维度、伪造来源、非法partial | PASS |
| 5 | 历史回归、显存与子模块 | 三套入口PASS，显存860±2 MiB，子模块干净 | STEP_1_1_ALL_GATES_PASS、STEP_2_1_ALL_5_GATES_PASS、STEP_2_2_ALL_5_GATES_PASS；baseline=860、after_exit=860、delta=0；递归工作区干净 | PASS |

四模型关键配置实测摘要，KV列按“滑窗/全局”顺序，四款头维均为256/512：

| 模型 | 层数 | hidden_size | Q头 | KV头（滑/全） | owns/reuse | Dense宽度 | PLE维度 | MoE | 视觉/音频 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemma-4-E2B-it | 35 | 1536 | 8 | 1/1 | 15/20 | 6144/12288 | 256 | 无 | True/True |
| gemma-4-E4B-it | 42 | 2560 | 8 | 2/2 | 24/18 | 10240 | 256 | 无 | True/True |
| gemma-4-31B-it | 60 | 5376 | 32 | 16/4 | 60/0 | 21504 | 0 | 无 | True/False |
| gemma-4-26B-A4B-it | 30 | 2816 | 16 | 8/2 | 30/0 | 2112 | 0 | 128专家，top8，宽704 | True/False |

四模型顶层特殊Token实测一致：PAD=null、BOS=null、EOS=[1,106]、BOI=255999、image=258880、EOI=258882、BOA=256000、audio=258881、EOA的id/index均258883、video=258884；文本PAD=0、BOS=2、EOS=1。有效值优先保留非空顶层值，再回退文本值。

共同规则：head_dim为256/512，rotary_half_pairs为128/64，rope_theta为10000/1000000，factor=1，attn_scaling=1；四模型均有视觉塔，后两款无音频塔。MoE模型每层128专家、top-k=8、专家中间宽度704，同时保留Dense MLP宽度2112。词表均262144、激活均gelu_pytorch_tanh、eps均1e-6、final_logit_softcapping均30、tie_word_embeddings均true。

Shared-KV来源：E2B第15–34层的滑窗/全局消费者分别引用13/14；E4B第24–41层分别引用22/23；其余两款没有共享消费者，生产层来源为自身。即使没有消费者，官方仍将每类最后一层标为store，C++同步保留该标志。

实际非法配置输出：

| 测试项 | 实测异常核心信息 |
| --- | --- |
| missing_file | `[Gemma4Config] cannot open config file: /tmp/gemma4-config-d6b3fyzh/missing_file.json` |
| corrupt_json | `[Gemma4Config] parse failed: [json.exception.parse_error.101] parse error at line 1, column 2: syntax error while parsing object key - invalid literal; last read: '{b'; expected string literal` |
| wrong_model_type | `[Gemma4Config] parse failed: [Gemma4Config] model_type must be gemma4` |
| layer_length | `[Gemma4Config] parse failed: [Gemma4Config] layer_types length must equal num_hidden_layers` |
| missing_kv_producer | `[Gemma4Config] parse failed: [Gemma4Config] Shared-KV missing same-type producer; invalid kv_source_layer_idx` |
| all_shared | `[Gemma4Config] parse failed: [Gemma4Config] Shared-KV requires an earlier same-type producer; invalid kv_source_layer_idx` |
| negative_heads | `[Gemma4Config] parse failed: [Gemma4Config] num_attention_heads is out of range` |
| non_integer_dimension | `[Gemma4Config] parse failed: [Gemma4Config] head_dim must be an integer` |
| invalid_override_source | `[Gemma4Config] parse failed: [Gemma4Config] unsupported per_layer_config field: kv_source_layer_idx (KV sources are derived)` |
| invalid_partial | `[Gemma4Config] parse failed: [Gemma4Config] partial_rotary_factor must be in [0, 1]` |

原始记录位于`build/gemma4-step3.1/{layer_specs.json,layer_specs.log,acceptance.json,validation.log,build.log,step1_1-regression.log,step2_1-regression.log,step2_2-regression.log,after-smi.log}`，不提交构建输出。最终标记：`STEP_3_1_ALL_5_GATES_PASS`。

## **6. 遇到的问题与解决记录**

- **报错现象**：初始物理检查报`physical.model.language_model.layers.15.self_attn.k_proj.weight`，实际`[256,1536]`，原期望不存在。
- **直接原因**：原始checkpoint保留共享层冗余投影，官方运行模块删除对应投影并明确忽略加载这些权重；原门禁把两种存在性混为同一要求。
- **处理方法**：核实官方1582–1588行、读取全部35层头部、得到40个冗余张量证据后请求确认。用户同意按官方真实行为验收。补充独立物理形状、BF16类型、官方忽略规则和运行模块缺失验证，原文件与原始失败事实均保留。

- **报错现象**：其他非法JSON、路径、层长度、KV来源、维度或RoPE参数输入均触发预期异常，完整信息见上表。
- **直接原因**：测试故意构造不满足配置契约的输入。
- **处理方法**：统一抛带前缀的std::runtime_error，经Pybind11映射为RuntimeError；10项均通过，无进程崩溃。

- **报错现象**：HPCC/Mars硬件验证未执行。
- **直接原因**：当前环境无对应SDK和硬件。
- **处理方法**：配置派发在本机完成验证；历史核函数回归仅声明现有MACA/MetaX环境通过。

## **7. 下一步衔接**

- **已就绪的输出物**：配置解析和逐层结构接口、只读检查绑定、四份真实配置、完整167层对账结果、35层物理权重检查及统一验收脚本。后续加载器可依据owns_kv、has_k_proj、has_v_proj跳过共享层冗余权重，按kv_source_layer_idx引用缓存。
- **下一步计划**：`Step 3.2`的具体工程范围以用户后续要求为准；开始前加载恢复脚本并检查ABI=1、配置路径、源提交及本步门禁，不提前实施未给定的运行时接入。

---

# **工作日志：Step 3.2 — 严格单层 Decoder、设备权重装载与 C++ 自回归文本主干**

## **1. 基本信息**

| 字段 | 内容 |
| ---- | -------------------------------------- |
| 所属阶段 | Phase 3（对应里程碑 M9–M10） |
| 执行状态 | 已完成 |
| 运行环境 | x86_64 / MetaX C550，Wavefront=64 / MACA 3.10.2.6 / mxcc 1.0.0，-x maca / Python 3.12.11 / PyTorch 2.10.0+metax3.10.2.6 / Transformers 5.24.1 / ABI=1 |
| 前置依赖 | Step 3.1（确认已满足），源码5f3b9ef、目录表6f015cd；Step 2.1修复库、Step 2.2公共核函数与Step 1.2真值均可用 |

## **2. 这一步干了什么（目标与结果摘要）**

- 实现Gemma4ForCausalLM文本模型、逐层严格解码器、设备权重管理和Python配置路由。Decoder是依次执行注意力、残差和前馈计算的模型层；本步保留四个主RMSNorm的官方顺序，不套用其他模型层公式。
- 实现RoPE、GeGLU、残差、设备标量、PLE切片与合并、GQA重排、线性缓存写入、因果滑窗掩码和设备ArgMax核函数。GQA表示多个查询头共享一组键值头；ArgMax是在设备端选择最大logit对应的Token编号。
- 使用CPU Safetensors张量的data_ptr跨语言传递地址，直接H2D复制到MetaX内存，没有BF16转NumPy。H2D表示主机到设备复制；模型运行权重全部常驻metax:0，绑定词嵌入不重复分配lm_head。
- S=16原真值40项字段全部对账，首层输出误差0，最终Soft-Cap后logits余弦相似度0.999918973489433，首预测Token为19697，与HF相同；20条文本全部逐Token一致，外部拷贝监视确认Decode仅回传每步8字节控制Token。
- 如果不实现这些步骤，后续无法由InfiniLM独立执行该模型；将全局RoPE误配为相邻64维、重复创建共享投影、漏掉PLE或层尾标量都会产生具体数值偏差或权重形状错误。本步完成单设备、单请求、短窗线性缓存文本路径，不宣称尚未接入的多模态、MoE运行时、分页缓存或多卡执行已可用。

## **3. 具体怎么干的（按执行顺序逐项记录）**

### **3.1 实查宿主接口与官方算术顺序**

- **目的**：确定模型注册、请求结构、权重树与官方层计算顺序，保持其他模型原有入口。
- **执行命令**：所有远程命令组均先加载恢复脚本。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git status --short
  cat csrc/models/infinilm_model.hpp
  cat csrc/models/model_factory.cpp
  cat csrc/models/models_registry.hpp
  cat csrc/weights/weights.hpp
  cat csrc/runtime/tensor.hpp
  cat csrc/runtime/runtime.hpp
  cat csrc/cache/base_cache.hpp
  sed -n '1330,1421p' /opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py
  sed -n '1600,1788p' /opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py
  ```

- **涉及文件与改动说明**：读取现有模型工厂、显式Runtime接口、命名权重树、缓存与Python入口。官方源码未修改。旧Llama/Qwen等模型注册与路由未替换；新增`infinilm.load_model`/`infinilm.models.load_model`专用配置路由，根据model_type进入新模型目录。
- **关键参数与决策依据**：
  - 四Norm残差：input_layernorm→attention→post_attention_layernorm→加原残差→pre_feedforward_layernorm→MLP→post_feedforward_layernorm→再加残差。
  - PLE是逐层附加输入嵌入。进入层前分别计算真实索引查表乘BF16 sqrt(P)、主嵌入线性投影乘1/sqrt(H)后按P维RMSNorm，BF16相加再乘1/sqrt(2)；每次Prefill及Decode都执行。层内为GELU(per_layer_input_gate(x))乘当前层PLE→投影→post_per_layer_input_norm→残差相加。
  - 官方get_per_layer_inputs直接使用token_ids查表，并不做模截断。本实现入口明确检查ID同时处于主词表和PLE词表范围，越界报错。
  - 主MLP为tanh近似GELU的GeGLU，即GELU(gate)乘up，再down投影。按HF BF16张量运算保留激活输出舍入后再乘up。Double-Wide宽度完全来自LayerSpec。
  - layer_scalar为每层设备端[1]标量，在所有残差及PLE注入完成后乘法缩放。最终RMSNorm→绑定词嵌入转置作为lm_head→cap30 Soft-Cap。

### **3.2 设备核函数、严格层与Shared-KV缓存**

- **目的**：使所有张量算术及缓存操作留在设备，提供后续复用接口。
- **执行命令**：源码写入后实际编译安装并核查发射契约。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  python3 -m pip install --no-deps clang-format > build/gemma4-step3.2/format-tool.log 2>&1
  clang-format -i csrc/models/gemma4/gemma4_weights.hpp csrc/models/gemma4/gemma4_weights.cpp csrc/models/gemma4/gemma4_strict_decoder.hpp csrc/models/gemma4/gemma4_strict_decoder.cpp csrc/models/gemma4/gemma4_for_causal_lm.hpp csrc/models/gemma4/gemma4_for_causal_lm.cpp csrc/models/gemma4/gemma4_decoder_bindings.cpp csrc/models/gemma4/kernels/gemma4_dense_kernels.h csrc/models/gemma4/kernels/gemma4_dense_kernels.maca
  bash scripts/gemma4/build_infinilm.sh > build/gemma4-step3.2/build.log 2>&1
  git diff --check
  bash -n scripts/gemma4/validate_step3_2.sh
  sha256sum python/_infinilm*.so > build/gemma4-step3.2/binary-before-incremental.sha256
  touch csrc/models/gemma4/kernels/gemma4_dense_kernels.h
  bash scripts/gemma4/build_infinilm.sh > build/gemma4-step3.2/incremental-build.log 2>&1
  sha256sum python/_infinilm*.so > build/gemma4-step3.2/binary-after-incremental.sha256
  grep 'compiling.maca' build/gemma4-step3.2/incremental-build.log
  ```

- **涉及文件与改动说明**：
  - `csrc/models/gemma4/kernels/gemma4_dense_kernels.{h,maca}`（新建）：新增12个受检发射入口，包含RoPE、GeGLU、元素加/乘/缩放、设备标量、PLE切片、指定缩放Embedding、Q重排、缓存写入、GQA重复、注意力输出重排、因果滑窗掩码及ArgMax。
  - `csrc/models/gemma4/gemma4_strict_decoder.{hpp,cpp}`（新建）：使用已安装InfiniOps MetaX GEMM和修复后的Softmax，以及Step 2.2公共RMSNorm/Embedding/Soft-Cap，实现完整层及Prefill/Decode前向。所有矩阵为BF16输入输出，由已验收MCBLAS_COMPUTE_32F路径累加，alpha/beta为float。Prefill表示一次处理输入序列，Decode表示逐步处理新生成Token。
  - `csrc/models/gemma4/kernels/gemma4_maca_compat.h`（修改）：BF16转换函数移入gemma4命名空间，消除与宿主工具函数的返回类型冲突；错误宏和调试开关语义不变。
- **关键参数与决策依据**：256线程块，满足Wavefront-64。滑窗层配对j与j+128，全局层配对j与j+256；cos/sin为初始化阶段预计算并上传的BF16常量表，频率分母使用完整head_dim。RoPE依次保留两个BF16乘法及BF16相加的舍入。注意力缩放固定1.0。全局K=V分支在原始k_proj输出上先计算无参v_norm，再进行有参k_norm和RoPE。只为owns_kv层分配[KV头,cap,head_dim]线性缓存，共享层直接引用source缓存；探针模式另做设备快照，正式Decode不开启探针。默认cap512，可通过reset_cache(new_cap)重建，容量溢出明确报错。最终增量构建验证实际触发probe/dense/common三个MACA源重编，前后扩展SHA-256均为`75176187077ed7f7720ac399d06844a50ff81c8d007b939fd5fc63461c3d1cce`，确认验收运行的二进制与交付构建一致。

### **3.3 指针式权重装载、工厂与C++生成循环**

- **目的**：避免跨语言张量序列化、重复词表权重以及逐Token返回Python执行模型。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  python3 -u tests/gemma4/test_step3_2_layerwise_dense.py > build/gemma4-step3.2/layerwise.log 2>&1
  python3 -u tests/gemma4/test_step3_2_keqv.py > build/gemma4-step3.2/keqv.log 2>&1
  ```

- **涉及文件与改动说明**：
  - `python/infinilm/models/gemma4/loader.py`（新建）：safe_open(framework="pt",device="cpu")逐键读取；仅连续BF16张量通过data_ptr交给C++，0-D标量reshape为[1]；返回前同步每次复制，保证CPU源张量生命周期。拒绝未知文本键或错误类型，不静默漏载。
  - `csrc/models/gemma4/gemma4_weights.{hpp,cpp}`（新建）：由配置生成所需权重形状，分配设备存储、连续片段H2D复制、校验完整性，并以运行时指针属性审计设备0及设备内存类型。
  - `csrc/models/gemma4/gemma4_for_causal_lm.{hpp,cpp}`（新建）：继承宿主InfinilmModel，按现有宏注册gemma4及配置处理器；提供Runtime优先构造、权重树绑定、forward、reset_cache和forward_logits_at_last_token。额外提供完整C++ generate循环，以设备ArgMax选Token，只把8字节Token ID复制回主机做EOS控制；下一步ID直接从原设备缓冲进入前向。
  - `csrc/models/gemma4/gemma4_decoder_bindings.cpp`（新建）：暴露装载、生成、探针、权重审计、缓存指针审计和工厂构造测试接口。
  - `csrc/models/infinilm_model.hpp`（修改）：新增默认空的可选gemma4_multimodal_payload字段，纯文本不使用；当前严格路径对尚未接入的多模态载荷明确报错。
  - `csrc/pybind11/bindings.cc`、`python/infinilm/__init__.py`（修改），新增`python/infinilm/models/__init__.py`与`python/infinilm/models/gemma4/__init__.py`：接入绑定及专用model_type路由。既有Xmake通配已自动编译全部新CPP与MACA文件；xmake.lua另补齐gemma4_dense_kernels.h依赖，避免仅改声明后未触发设备重编。
- **关键参数与决策依据**：540个文本权重，9,257,138,758字节；跳过40个共享冗余投影、20个共享冗余k_norm、1411个多模态权重，合计覆盖原2011个张量。lm_head使用主Embedding同一设备地址，没有第二份词表矩阵。加载结束cpu_tensors=0。工厂小配置构造实际创建15个权重槽，类型和注册测试通过。当前宿主适配明确限定单设备metax:0、TP=1、PP=1和连续INT64[1,T]输入；不声称通用调度、图执行或其他缓存后端已验证。

### **3.4 逐层、20题、拷贝监视与统一回归**

- **目的**：用已有真实数据证明数值闭环及Decode没有隐式CPU数值路径。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  g++ -shared -fPIC -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -I/opt/maca/include tests/gemma4/metax_decode_copy_guard.cpp -ldl -o build/gemma4-step3.2/libdecode_copy_guard.so
  env LD_PRELOAD="$PWD/build/gemma4-step3.2/libdecode_copy_guard.so" python3 -u tests/gemma4/test_step3_2_text20_strict.py > build/gemma4-step3.2/text20.log 2>&1
  bash scripts/gemma4/validate_step3_2.sh > build/gemma4-step3.2/validation.log 2>&1
  ```

- **涉及文件与改动说明**：`test_step3_2_layerwise_dense.py`（新建）严格检查原真值文本字段覆盖，导出设备快照做测试比对，并测试非法cache/token/生成容量；`test_step3_2_keqv.py`（新建）构造非单位k_norm权重的独立全局注意力，与官方模块比较，防止错误地把k_norm结果当作V；`test_step3_2_text20_strict.py`（新建）使用真实prompt索引和suite，统一top-k1、最多16新Token、EOS1/106，对比分歧时才启用调试logits下载并报告Top5与ULP边距；本次没有分歧。`metax_decode_copy_guard.cpp`（新建）外部拦截SDK同步/异步复制，独立统计生成调用内D2H次数、总字节与最大单次字节。D2H表示设备回主机复制。
- **关键参数与决策依据**：S=16的40项字段全部比对；第15层rope_k来自第13层缓存探针，未伪造该层独立k_norm/v_norm。20/20严格一致，真实提示长度22–37个Token，共生成308个Token；实际D2H共2464字节，单次最大8字节。共享缓存35层指针审计通过。12个新增发射入口受检，合计已有及新增19个发射点全部宏覆盖；静态模型名与CPU回退标记均0。四套历史入口串行执行；未与扩展安装并发运行测试。

### **3.5 单文件日志追加、提交与推送**

- **目的**：保存源码、验收代码和真实定量结果。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git diff --check
  git status --short
  git add xmake.lua csrc/models/gemma4 csrc/models/infinilm_model.hpp csrc/pybind11/bindings.cc python/infinilm/__init__.py python/infinilm/models tests/gemma4/test_step3_2_layerwise_dense.py tests/gemma4/test_step3_2_text20_strict.py tests/gemma4/test_step3_2_keqv.py tests/gemma4/metax_decode_copy_guard.cpp scripts/gemma4/validate_step3_2.sh worklogs/WORKLOG.md
  git diff --cached --check
  git diff --cached --name-only
  git commit -m "feat(gemma4): add strict native dense decoder and text generation"
  git push origin feat/gemma4-metax
  git rev-parse HEAD
  git ls-remote origin refs/heads/feat/gemma4-metax
  ```

- **涉及文件与改动说明**：只追加worklogs/WORKLOG.md并更新顶部目录；旧日志内容保留。没有新增独立Step日志。既有忽略规则已放行验收脚本和Markdown日志。
- **关键参数与决策依据**：检查暂存区无build、动态库、artifacts、模型权重、core dump或临时配置。源码提交`4a1cb022dcb031dda21cbdf6043cea0090a4781e`已推送并验证本地/远程一致；目录表另用文档提交回填`4a1cb02`，最终HEAD一致性在交付时给出。

## **4. 文件变更清单**

| 文件路径 | 操作类型（新建/修改/删除） | 作用说明 |
| ----- | -------------- | ---- |
| `csrc/models/gemma4/kernels/gemma4_dense_kernels.h` | 新建 | 设备核函数公共声明 |
| `csrc/models/gemma4/kernels/gemma4_dense_kernels.maca` | 新建 | 12个受检设备发射接口 |
| `csrc/models/gemma4/kernels/gemma4_maca_compat.h` | 修改 | 转换函数命名空间修复 |
| `csrc/models/gemma4/gemma4_weights.hpp`、`.cpp` | 新建 | 设备权重形状、装载与指针属性审计 |
| `csrc/models/gemma4/gemma4_strict_decoder.hpp`、`.cpp` | 新建 | 单层算术、PLE、线性KV缓存及主前向 |
| `csrc/models/gemma4/gemma4_for_causal_lm.hpp`、`.cpp` | 新建 | 宿主模型注册、控制接口及C++生成循环 |
| `csrc/models/gemma4/gemma4_decoder_bindings.cpp` | 新建 | 设备模型、装载、探针及工厂测试绑定 |
| `csrc/models/infinilm_model.hpp` | 修改 | 默认空的可选多模态载荷字段 |
| `csrc/pybind11/bindings.cc` | 修改 | 注册设备模型绑定 |
| `xmake.lua` | 修改 | 新设备头文件的增量构建依赖 |
| `python/infinilm/__init__.py` | 修改 | 导出专用配置路由 |
| `python/infinilm/models/__init__.py` | 新建 | 按model_type分发 |
| `python/infinilm/models/gemma4/__init__.py`、`loader.py` | 新建 | 模型包及指针式权重装载 |
| `tests/gemma4/test_step3_2_layerwise_dense.py` | 新建 | 真实微缩逐层对账 |
| `tests/gemma4/test_step3_2_text20_strict.py` | 新建 | 20题C++贪婪严格对账 |
| `tests/gemma4/test_step3_2_keqv.py` | 新建 | rawK分叉与工厂构造测试 |
| `tests/gemma4/metax_decode_copy_guard.cpp` | 新建 | 外部Decode拷贝字节监视 |
| `scripts/gemma4/validate_step3_2.sh` | 新建 | 统一五门禁及四套历史回归 |
| `worklogs/WORKLOG.md` | 修改 | 追加完整日志与目录表 |

## **5. 验收测试与定量门禁核对**

- **验证命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/validate_step3_2.sh > build/gemma4-step3.2/validation.log 2>&1
  cat build/gemma4-step3.2/acceptance.json
  ```

- **门禁核对表**：

| 序号 | 验收项 | 目标标准 | 实测结果（附关键原始输出） | 结论 |
| -- | --- | ---- | ------------- | ----------- |
| 1 | 设备权重、无回退、无硬编码 | cpu_tensors=0；40个共享冗余投影跳过；发射全受检；热路径仅控制标量D2H | 540权重/9257138758字节均metax:0；40投影+20Norm跳过；模型名/CPU标记0；19/19发射受检；308次D2H共2464字节，单次最大8字节；词嵌入/输出头同地址 | PASS |
| 2 | 微缩逐层及rawK分叉 | 首层cos>0.99999，最终logits cos>0.9999，首Token一致；独立K=V测试通过 | 40项覆盖，首层cos=1.0000000000000004、max_abs=0；最终cos=0.999918973489433、max_abs=0.9375；首Token19697=19697；K=V cos=1、max_abs=0 | PASS |
| 3 | 20题贪婪严格对齐 | 至少19/20，无Margin>2 ULP分歧 | 20/20逐Token100%一致，共308个生成Token；无分歧，未触发Top5差异诊断 | PASS |
| 4 | 历史回归与子模块 | Step1.1、2.1、2.2、3.1全部通过，递归工作区干净 | 四入口均有对应ALL_GATES_PASS/ALL_5_GATES_PASS；递归状态检查成功；提交推送后主仓干净 | PASS |
| 5 | 显存归零 | 860±2 MiB，较基线偏差≤2 MiB | baseline_mib=860、after_exit_mib=860、delta_mib=0 | PASS |

权重驻留实测：

| 审计字段 | 实测值 |
| --- | --- |
| `cpu_tensors` | 0 |
| `device_bytes` | 9257138758 |
| `embedding_ptr` | 140413954424832 |
| `lm_head_ptr` | 140413954424832 |
| `metax0_tensors` | 540 |
| `loaded_text_weights` | 540 |
| `skipped_shared_projections` | 40 |
| `skipped_shared_norms` | 20 |
| `skipped_multimodal` | 1411 |
| `skipped_tied_head` | 0 |
| `tied_lm_head_alias` | True |

golden_micro逐层真实比对，cos以FP64计算，极接近1时可能出现约1e-15的浮点舍入偏差。未将中间误差隐藏为逐比特完全相等；硬门禁为首层cos>0.99999、最终Soft-Cap后cos>0.9999及首预测Token一致。40项均有限，无NaN/Inf。

| 真值字段 | cos_sim | max_abs | 有限值 |
| --- | --- | --- | --- |
| `text_s16.embed_tokens` | 1 | 0 | True |
| `text_s16.embed_tokens_per_layer` | 1.0000000000000002 | 0 | True |
| `text_s16.layer_0.attn_out` | 0.99999999999999978 | 0 | True |
| `text_s16.layer_0.k_norm` | 1 | 0 | True |
| `text_s16.layer_0.output` | 1.0000000000000004 | 0 | True |
| `text_s16.layer_0.q_norm` | 1 | 0 | True |
| `text_s16.layer_0.rope_k` | 1 | 0 | True |
| `text_s16.layer_0.rope_q` | 1 | 0 | True |
| `text_s16.layer_0.v_norm` | 0.99999999999999989 | 0 | True |
| `text_s16.layer_13.attn_out` | 0.99993164420834946 | 0.265625 | True |
| `text_s16.layer_13.k_norm` | 0.99996281606805726 | 0.0078125 | True |
| `text_s16.layer_13.output` | 0.99994371153287898 | 0.1875 | True |
| `text_s16.layer_13.q_norm` | 0.99996174318834852 | 0.125 | True |
| `text_s16.layer_13.rope_k` | 0.99996258024533735 | 0.0078125 | True |
| `text_s16.layer_13.rope_q` | 0.99995967252826246 | 0.109375 | True |
| `text_s16.layer_13.v_norm` | 0.99992651206726824 | 0.125 | True |
| `text_s16.layer_14.attn_out` | 0.99992078229070525 | 0.25 | True |
| `text_s16.layer_14.k_norm` | 0.99994420701187903 | 0.005859375 | True |
| `text_s16.layer_14.output` | 0.99996038959774247 | 0.25 | True |
| `text_s16.layer_14.q_norm` | 0.99996387527490604 | 0.125 | True |
| `text_s16.layer_14.rope_k` | 0.99994418962398213 | 0.005859375 | True |
| `text_s16.layer_14.rope_q` | 0.99996227729815002 | 0.15625 | True |
| `text_s16.layer_14.v_norm` | 0.99992431187762498 | 0.171875 | True |
| `text_s16.layer_15.attn_out` | 0.99991048152736195 | 0.25 | True |
| `text_s16.layer_15.output` | 0.99995155052517892 | 0.5 | True |
| `text_s16.layer_15.q_norm` | 0.99995385580971352 | 0.197265625 | True |
| `text_s16.layer_15.rope_k` | 0.99996258024533735 | 0.0078125 | True |
| `text_s16.layer_15.rope_q` | 0.99995156046458811 | 0.171875 | True |
| `text_s16.layer_4.attn_out` | 0.99999065918168095 | 0.25 | True |
| `text_s16.layer_4.k_norm` | 0.99999115849927156 | 0.001953125 | True |
| `text_s16.layer_4.output` | 0.99999449123836426 | 0.5 | True |
| `text_s16.layer_4.q_norm` | 0.99999421095115448 | 0.0625 | True |
| `text_s16.layer_4.rope_k` | 0.9999909236638258 | 0.001953125 | True |
| `text_s16.layer_4.rope_q` | 0.99999363758266646 | 0.125 | True |
| `text_s16.layer_4.v_norm` | 0.9999893618043687 | 0.03125 | True |
| `text_s16.logits_after_softcap` | 0.99991897348943304 | 0.9375 | True |
| `text_s16.logits_before_softcap` | 0.99989920561552781 | 1.5 | True |
| `text_s16.per_layer_model_projection` | 1.0000000000000002 | 0 | True |
| `text_s16.per_layer_projection_norm` | 1.0000000000000004 | 0 | True |
| `text_s16.ple_combined` | 1 | 0 | True |

20题逐题结果：

| 题号 | 生成Token数 | 逐Token严格一致 | 首分歧步 | 实测D2H次数/字节/单次最大字节 |
| --- | --- | --- | --- | --- |
| T01 | 16 | PASS | 无 | 16/128/8 |
| T02 | 16 | PASS | 无 | 16/128/8 |
| T03 | 16 | PASS | 无 | 16/128/8 |
| T04 | 16 | PASS | 无 | 16/128/8 |
| T05 | 16 | PASS | 无 | 16/128/8 |
| T06 | 16 | PASS | 无 | 16/128/8 |
| T07 | 16 | PASS | 无 | 16/128/8 |
| T08 | 16 | PASS | 无 | 16/128/8 |
| T09 | 16 | PASS | 无 | 16/128/8 |
| T10 | 16 | PASS | 无 | 16/128/8 |
| T11 | 16 | PASS | 无 | 16/128/8 |
| T12 | 16 | PASS | 无 | 16/128/8 |
| T13 | 16 | PASS | 无 | 16/128/8 |
| T14 | 16 | PASS | 无 | 16/128/8 |
| T15 | 16 | PASS | 无 | 16/128/8 |
| T16 | 16 | PASS | 无 | 16/128/8 |
| T17 | 16 | PASS | 无 | 16/128/8 |
| T18 | 16 | PASS | 无 | 16/128/8 |
| T19 | 16 | PASS | 无 | 16/128/8 |
| T20 | 4 | PASS | 无 | 4/32/8 |

全部20题逐Token100%一致，没有首分歧步，因此Top5分歧与Margin检查路径本轮未触发；不编造分歧数据。实际生成ID列表和参考列表保留在text20.json及text20.log中。

原始输出位于`build/gemma4-step3.2/{layerwise.json,layerwise.log,keqv.json,keqv.log,text20.json,text20.log,source_audit.json,acceptance.json,validation.log,validation-build.log,step1_1-regression.log,step2_1-regression.log,step2_2-regression.log,step3_1-regression.log,after-smi.log}`，不纳入Git。

## **6. 遇到的问题与解决记录**

- **报错现象**：首次编译报`ambiguating new declaration of uint16_t f32_to_bf16(float)`。
- **直接原因**：宿主utils.hpp与原Gemma4兼容头都在全局命名空间声明同名转换函数，返回类型不同。
- **处理方法**：把Gemma4的两个转换函数移到gemma4命名空间；相关设备代码已在该空间，随后编译和历史回归通过。

- **报错现象**：首次20题测试调用load_model时传入第二个位置参数，报`TypeError: load_model() takes 1 positional argument but 2 were given`。
- **直接原因**：专用路由使用关键字配置参数。
- **处理方法**：改为max_seq_len=512，重跑完成20题。

- **报错现象**：一次工厂测试读取到旧扩展，随后在并发安装期间出现进程段错误。
- **直接原因**：测试和扩展重建安装并发，测试映射的共享库被替换；这次结果未计入验收。
- **处理方法**：先等待构建安装完成，再串行运行工厂、逐层、20题及全部回归。最终工厂测试15个权重槽、rawK分叉零误差，验收进程正常退出。

- **报错现象**：补充字段完整性断言时发现缺少`text_s16.layer_15.rope_k`探针。
- **直接原因**：该层复用源缓存，没有独立K投影；原探针只在拥有KV的层导出。
- **处理方法**：仅调试模式导出实际来源缓存快照，并保持指针共享；补齐40项真值覆盖，未创建冗余投影或修改前向数值。

- **报错现象**：中后层对账存在小量累计误差，最终Soft-Cap后max_abs=0.9375。
- **直接原因**：独立FP32规约、设备Softmax和矩阵运算组合与官方实现存在舍入顺序差异；不能将此描述为全模型逐比特一致。
- **处理方法**：如实记录40项指标；最终cos=0.999918973489433达到门禁，首Token一致，20条严格解码均完全一致，无Margin>2 ULP的分歧样例。

- **报错现象**：HPCC/Mars、多模态执行、MoE执行、多卡、Ring/Paged Cache及通用调度图执行未验证。
- **直接原因**：本步实现和硬件范围限定于MACA单设备短窗Dense文本路径，后续阶段功能尚未接入。
- **处理方法**：运行入口对尚不支持的配置或载荷明确报错，保留后续扩展字段与控制接口，不宣称未执行功能通过。

## **7. 下一步衔接**

- **已就绪的输出物**：可装载真实文本权重并在C++执行Prefill/Decode的原生模型、reset_cache(new_cap)、forward_logits_at_last_token、逐层调试探针、Shared-KV指针审计、20题严格对齐结果及完整验收入口。
- **下一步计划**：下一步编号及工程范围以用户后续指令为准；接入缓存升级或多模态前先复跑本步门禁，保持RoPE非连续切片、rawK分叉、PLE及共享缓存语义不变。本轮不提前实施未给定步骤。

---

# **工作日志：Step 4.1 — 双模异构 Ring/全局 KV Cache、Shared-KV 与超窗 Prefill**

## **1. 基本信息**

| 字段 | 内容 |
| ---- | -------------------------------------- |
| 所属阶段 | Phase 4（对应里程碑 M11 与 M14.1）；Phase 3（M9–M10）已在Step 3.2完成 |
| 执行状态 | 已完成 |
| 运行环境 | x86_64 / MetaX C550，Wavefront=64 / MACA 3.10.2.6 / mxcc 1.0.0，-x maca / Python 3.12.11 / PyTorch 2.10.0+metax3.10.2.6 / Transformers 5.24.1 / ABI=1 |
| 前置依赖 | Step 3.2（确认已满足），源码4a1cb02、目录表c9d084c；完整本地模型、四份真实配置与全部历史验收入口可用 |

## **2. 这一步干了什么（目标与结果摘要）**

- Gemma4KVCache是独立管理注意力键值张量的C++类。本步将滑窗层改为固定W个槽位的Ring Cache，即按绝对位置对W取模写入的循环缓冲；全局层保留按max_cache_len分配的线性缓冲。
- Shared-KV消费者不分配独立设备存储，读取函数直接返回生产层K/V与元数据。每个自有滑窗层使用独立int32位置表切片，避免第一层更新后影响尚未更新的其他层。
- 对超窗Prefill保留完整瞬态KV，待所有层及共享消费者完成后同步并释放；已在真实模型的600/1050长度输入加64步Decode中验证。Prefill表示一次处理输入序列；Decode表示逐步追加生成Token。
- 四模型精确账本、W=1024设备边界单测、六组真实长上下文Ring/线性对照、三组HF eager抽样及所有历史回归通过；快速重置不分配/释放设备内存，也不复制位置表回主机或从主机上传。
- 若在超窗Prefill中只保留末W个KV，早期Query及后续共享消费者会读到被覆盖的数据；若不记录绝对位置，绕回后可能错误地把旧槽当作当前可见Key。本步以位置表、发布顺序断言和完整瞬态缓冲解决这些具体问题。

## **3. 具体怎么干的（按执行顺序逐项记录）**

### **3.1 实查并实测官方滑窗边界**

- **目的**：以本机Transformers源码和实际掩码确定槽位容量及不等式。
- **执行命令**：所有远程项目命令组均先加载恢复脚本。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git status --short
  cat AGENTS.md
  cat csrc/models/gemma4/gemma4_strict_decoder.hpp
  cat csrc/models/gemma4/gemma4_strict_decoder.cpp
  python3 - <<'PY'
  import inspect,torch
  from transformers.masking_utils import sliding_window_causal_mask_function
  print(inspect.getsourcelines(sliding_window_causal_mask_function)[1])
  print(inspect.getsource(sliding_window_causal_mask_function))
  fn=sliding_window_causal_mask_function(512)
  for q in [0,511,512,513,1024]:
      k=torch.arange(1100)
      visible=fn(torch.tensor(0),torch.tensor(0),torch.tensor(q),k)
      print(q,int(visible.sum()),k[visible][0].item(),k[visible][-1].item())
  PY
  ```

- **涉及文件与改动说明**：读取本机`modeling_gemma4.py`及`masking_utils.py`，未修改官方源码。测试再次用等分数Softmax验证非零权重个数与掩码一致；Softmax是将有效分数归一化为概率的算子。
- **关键参数与决策依据**：官方可见条件为`pos_s >= 0 && pos_s <= q_pos && q_pos-pos_s < W`，包含自身共最多W个Key，不是W+1。精确源码位置及实测结果如下。

| 项目 | 实测值 |
| --- | --- |
| `sliding_window_overlay` | `/opt/conda/lib/python3.12/site-packages/transformers/masking_utils.py` 第90–99行 |
| `sliding_window_causal_mask_function` | `/opt/conda/lib/python3.12/site-packages/transformers/masking_utils.py` 第132–136行 |
| q_pos=0，W=512 | 非零权重1个，Key范围[0,0] |
| q_pos=511，W=512 | 非零权重512个，Key范围[0,511] |
| q_pos=512，W=512 | 非零权重512个，Key范围[1,512] |
| q_pos=513，W=512 | 非零权重512个，Key范围[2,513] |
| q_pos=1024，W=512 | 非零权重512个，Key范围[513,1024] |

### **3.2 实现独立缓存、位置表和瞬态锚点**

- **目的**：区分自有滑窗、自有全局和共享消费者，并保护超窗Prefill全过程所需数据。
- **执行命令**：源码写入后实际编译安装。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  clang-format -i csrc/models/gemma4/gemma4_kv_cache.hpp csrc/models/gemma4/gemma4_kv_cache.cpp csrc/models/gemma4/gemma4_strict_decoder.hpp csrc/models/gemma4/gemma4_strict_decoder.cpp csrc/models/gemma4/gemma4_cache_bindings.cpp csrc/models/gemma4/kernels/gemma4_cache_kernels.h csrc/models/gemma4/kernels/gemma4_cache_kernels.maca
  bash scripts/gemma4/build_infinilm.sh > build/gemma4-step4.1/build.log 2>&1
  ```

- **涉及文件与改动说明**：
  - `csrc/models/gemma4/gemma4_kv_cache.hpp`、`gemma4_kv_cache.cpp`（新建）：实现begin_step、write、get_layer_kv、finish_step、clear_prefill_transient、reset_cursor_only及审计。
  - `csrc/models/gemma4/kernels/gemma4_cache_kernels.h`、`gemma4_cache_kernels.maca`（新建）：五个受检入口，分别写入K/V、更新位置表、按绝对时间顺序提取GQA输入、按位置表掩码、逐比特比较完整logits。GQA表示多个查询头共享同一组键值头。
  - `csrc/models/gemma4/gemma4_strict_decoder.hpp`、`gemma4_strict_decoder.cpp`（修改）：以独立缓存替换原head-major线性map，默认使用Ring；前向开始/结束执行缓存状态契约，最后释放瞬态KV。
- **关键参数与决策依据**：
  - 自有滑窗K_rot/V物理布局均为`[W,H_kv,D]`、BF16；全局层为`[max_cache_len,H_kv,D]`。BF16是16位浮点格式。
  - 环形写入只处理当前批末`min(T,W)`个位置，因此超窗Prefill的每个物理槽只有一个线程写入，不存在同批多轮取模写的竞争。
  - 每个自有滑窗层有独立`int32[W]`切片，全部切片在一个设备arena中连续分配。arena是承载多个固定切片的一块缓冲；重置仅一次设备memset置为-1。
  - 同一流内顺序为：写本层K/V→发布本层位置→本层读取→后续共享消费者读取。每层updated_until必须等于本步结束位置，共享消费者若在生产者发布前读取会抛异常。
  - T>W且pos=0时，将每个自有滑窗层完整`[T,H_kv,D]`保存到prefill_transient_kv_，供本层及全部后续消费者使用；只将尾W个KV写入Ring。finish_step在所有层完成后同步流并clear，实际释放临时K/V。
  - 当前支持首次完整Prefill及之后T=1追加；非零pos的多Token分块追加明确报错，不声称chunked prefill已经实现。
  - 每个核函数256线程，所有新发射均执行GEMMA4_CHECK_KERNEL_LAUNCH。比较核同时拒绝NaN/Inf，避免相同NaN位模式被误记为数值误差0。

### **3.3 绑定、线性对照及快速重置**

- **目的**：提供独立缓存账本和可复现的逐比特等价性检查。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  g++ -shared -fPIC -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -I/opt/maca/include tests/gemma4/metax_cache_copy_guard.cpp -ldl -o build/gemma4-step4.1/libcache_copy_guard.so
  env LD_PRELOAD="$PWD/build/gemma4-step4.1/libcache_copy_guard.so" python3 -u tests/gemma4/test_step4_1_ring_and_shared_kv.py > build/gemma4-step4.1/cache.log 2>&1
  ```

- **涉及文件与改动说明**：
  - `csrc/models/gemma4/gemma4_cache_bindings.cpp`（新建）：提供独立Gemma4KVCache构造、实际get_layer_kv指针读取、账本、重置计时、设备写入/提取测试及C++完整模型对照。
  - `csrc/models/gemma4/gemma4_decoder_bindings.cpp`（修改）：提供cache_audit、reset_cursor_only、仅测试用set_linear_reference，保留旧cache_pointer_audit字段以兼容Step 3.2。
  - `csrc/models/gemma4/gemma4_for_causal_lm.cpp`（修改）：请求生成时使用快速游标重置，不重新分配缓存或重算RoPE常量。
  - `csrc/pybind11/bindings.cc`、`xmake.lua`（修改）：注册新绑定、补齐新设备头依赖；沿用原有ABI=1及--no-build-isolation --no-deps安装，不替换定制PyTorch。
- **关键参数与决策依据**：
  - 线性参考确实保留本轮全部历史KV，不覆盖旧槽；在Decode读取时，两模式都按真实时间顺序提取同一有效窗口，具有相同GEMM/Softmax尺寸与归约顺序。没有用全前缀矩阵里额外零掩码列所造成的不同归约形状充当误差来源。
  - 长Prefill的两模式均提供完整T个KV，逐Query因果/窗口掩码；超窗瞬态是否释放另行断言。参考模型与被测模型共享只读设备权重，缓存和工作区独立。
  - 比较在C++内对每步262144个logit原始BF16位模式执行设备核检查，并排除非有限值；只回传8字节结果标志和Token控制值。普通生成热路径另用独立拷贝监视，不把调试比较旗标混入生产计数。
  - reset_cursor_only不更换KV或位置表地址；位置表由设备memset清除，CPU仅重置标量和主机层状态。计时包含每次设备同步，预热10次后计量100次，完整min/median/p95/max均保留。

### **3.4 六项验收与全部历史回归**

- **目的**：验证物理字节、共享指针、绕回、超窗锚点、HF一致性、无回退及显存释放。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash -n scripts/gemma4/validate_step4_1.sh
  git diff --check
  bash scripts/gemma4/validate_step4_1.sh > build/gemma4-step4.1/validation.log 2>&1
  cat build/gemma4-step4.1/acceptance.json
  ```

- **涉及文件与改动说明**：`tests/gemma4/test_step4_1_ring_and_shared_kv.py`（新建）完成官方边界实测、四模型真实配置独立分配、共享指针及空拥有者检查、重置指针/延迟/SDK分配监视、W1024设备单测、真实模型六组长跑与HF eager抽样。`tests/gemma4/metax_cache_copy_guard.cpp`（新建）拦截SDK复制及分配/释放，记录D2H最大字节、H2D总字节及malloc/free次数。`scripts/gemma4/validate_step4_1.sh`（新建）统一执行六门禁；调用Step 3.2入口实际重跑其内含的Step 1.1/2.1/2.2/3.1，再逐一核对五份新日志的时间和完成标记，避免重复顶层执行同一嵌套测试。
- **关键参数与决策依据**：长输入使用T01真实Token编号序列确定性重复构造，不冒充已有黄金卷中的长Prompt。对照模式固定执行64步，不因EOS提前停止；普通生成仍遵守EOS。真实模型max_cache_len=2048，Prefill长度511/512/513/600/1023/1050，各64步Decode并比较65行完整logits，共390行、102236160个BF16元素逐比特一致。W1024设备单测实际覆盖绝对位置1023/1024/1025/2048。HF eager在513/600/1050长度上比较Prefill logits和最多2个生成Token，首Token及所有实际生成Token一致，cos均>0.9999。正常Decode最大单次D2H=8字节。四模型每份100次重置均不触发设备分配、释放或H2D复制，最大耗时<0.3ms。

### **3.5 单文件日志、提交及GitHub校验**

- **目的**：保存源码、测试、精确账本和真实终端结果。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git diff --check
  git status --short
  git add csrc/models/gemma4 csrc/pybind11/bindings.cc xmake.lua scripts/gemma4/validate_step4_1.sh tests/gemma4/test_step4_1_ring_and_shared_kv.py tests/gemma4/metax_cache_copy_guard.cpp worklogs/WORKLOG.md
  git diff --cached --check
  git diff --cached --name-only
  git commit -m "feat(gemma4): add ring and shared KV cache with prefill transients"
  git push origin feat/gemma4-metax
  git rev-parse HEAD
  git ls-remote origin refs/heads/feat/gemma4-metax
  ```

- **涉及文件与改动说明**：只向worklogs/WORKLOG.md追加本节并更新顶部目录，保留原文；AGENTS.md单文件规范继续有效，既有gitignore已放行验收脚本和日志。
- **关键参数与决策依据**：暂存区不含build、动态库、artifacts或下载配置；源码提交`682cf173b68a4fa2da51f67d8ababff1a53e5dbd`已推送并验证本地/远程一致；目录表用后续文档提交回填`682cf17`，最终HEAD一致性在交付时给出。

## **4. 文件变更清单**

| 文件路径 | 操作类型（新建/修改/删除） | 作用说明 |
| ----- | -------------- | ---- |
| `csrc/models/gemma4/gemma4_kv_cache.hpp` | 新建 | 独立缓存、层视图、事务与审计接口 |
| `csrc/models/gemma4/gemma4_kv_cache.cpp` | 新建 | Ring/全局/共享分配、瞬态KV、快速重置 |
| `csrc/models/gemma4/kernels/gemma4_cache_kernels.h` | 新建 | 五个设备核函数声明 |
| `csrc/models/gemma4/kernels/gemma4_cache_kernels.maca` | 新建 | 写入、位置表、提取、掩码及比较 |
| `csrc/models/gemma4/gemma4_cache_bindings.cpp` | 新建 | 独立缓存及C++真实模型对照绑定 |
| `csrc/models/gemma4/gemma4_strict_decoder.hpp` | 修改 | 缓存成员及借用流所有权声明 |
| `csrc/models/gemma4/gemma4_strict_decoder.cpp` | 修改 | 接入KV事务、读取视图、掩码及瞬态释放 |
| `csrc/models/gemma4/gemma4_for_causal_lm.cpp` | 修改 | 生成入口使用快速重置 |
| `csrc/models/gemma4/gemma4_decoder_bindings.cpp` | 修改 | 审计/模式/重置及旧接口兼容 |
| `csrc/pybind11/bindings.cc` | 修改 | 注册新缓存绑定 |
| `xmake.lua` | 修改 | 新设备头文件依赖 |
| `tests/gemma4/test_step4_1_ring_and_shared_kv.py` | 新建 | 六项真实定量验收 |
| `tests/gemma4/metax_cache_copy_guard.cpp` | 新建 | SDK复制及分配/释放监视 |
| `scripts/gemma4/validate_step4_1.sh` | 新建 | 统一验收及五个历史入口证据检查 |
| `worklogs/WORKLOG.md` | 修改 | 本步日志、精确表格及目录表 |

## **5. 验收测试与定量门禁核对**

- **验证命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/validate_step4_1.sh > build/gemma4-step4.1/validation.log 2>&1
  cat build/gemma4-step4.1/acceptance.json
  ```

- **门禁核对表**：

| 序号 | 验收项 | 目标标准 | 实测结果（附关键原始输出） | 结论 |
| -- | --- | ---- | ------------- | ----------- |
| 1 | 官方边界 | 直接源码与小张量一致 | `0<=q_pos-kv_pos<W`；q=512时512个非零权重，范围1–512；q=1024时范围513–1024 | PASS |
| 2 | 四模型物理账本及重置 | 滑窗与最大容量解耦，共享0字节，重置<0.3ms且不分配 | 四模型字节公式全相符；31B滑窗838860800B，容量1024→4096增量0；共享指针相等；每款100次重置max<0.3ms，SDK malloc/free/H2D均0 | PASS |
| 3 | 首次/多次绕回及超窗Prefill | 真实模型逐Token、逐比特一致；瞬态释放；W1024通过 | 六组各64步，共390行完整logits/102236160个BF16元素位模式相同且有限；600/1050结束瞬态0；HF三组Token一致；1023/1024/1025/2048设备边界通过 | PASS |
| 4 | 静态约束与受检发射 | 名称/CPU标记0，全发射受检，D2H最大8B | 两种扫描均0；24/24发射受检；普通生成16个Token，最大单次D2H=8B | PASS |
| 5 | 全历史与子模块 | 五入口全部PASS，20题仍20/20，递归工作区干净 | Step1.1/2.1/2.2/3.1/3.2对应标记齐全，时间为本轮；text20=20/20；递归状态检查成功；提交后主仓干净 | PASS |
| 6 | 显存归零 | 860±2MiB，较基线偏差≤2MiB | baseline_mib=860、after_exit_mib=860、delta_mib=0 | PASS |

四模型账本，所有单位均为字节。sliding_bytes/global_bytes计K和V的BF16实体缓冲；位置表metadata单列，physical_total包含该metadata，不把模型权重或解码器工作区混入KV模块账本。31B的800MiB指K/V数据本身，另有204800字节位置表。

| 模型 | 滑窗K/V，cap1024与4096相同 | 全局K/V，cap1024 | 全局K/V，cap4096 | 共享独立字节/层数 | 位置表字节 | cap4096物理总字节 |
| --- | --- | --- | --- | --- | --- | --- |
| gemma-4-E2B-it | 6291456 | 6291456 | 25165824 | 0 / 20 | 24576 | 31481856 |
| gemma-4-E4B-it | 20971520 | 16777216 | 67108864 | 0 / 18 | 40960 | 88121344 |
| gemma-4-31B-it | 838860800 | 83886080 | 335544320 | 0 / 0 | 204800 | 1174609920 |
| gemma-4-26B-A4B-it | 209715200 | 20971520 | 83886080 | 0 / 0 | 102400 | 293703680 |

快速重置实际延迟（每款100次，包含每次流同步）：

| 模型 | 次数 | min ms | median ms | p95 ms | max ms | malloc/free/H2D字节 | 指针不变 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gemma-4-E2B-it | 100 | 0.019044 | 0.027021 | 0.033038 | 0.062354 | 0/0/0 | 是 |
| gemma-4-E4B-it | 100 | 0.02023 | 0.021999 | 0.027734 | 0.071081 | 0/0/0 | 是 |
| gemma-4-31B-it | 100 | 0.025064 | 0.029128 | 0.036916 | 0.15396 | 0/0/0 | 是 |
| gemma-4-26B-A4B-it | 100 | 0.021834 | 0.024135 | 0.028626 | 0.031754 | 0/0/0 | 是 |

六组真实模型逐比特对照：

| Prefill T | Decode步数 | 完整logits比较行数 | Token序列相同 | logits max_abs | 瞬态峰值B | Prefill结束瞬态B | Decode结束瞬态B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 511 | 64 | 65 | 是 | 0.0 | 0 | 0 | 0 |
| 512 | 64 | 65 | 是 | 0.0 | 0 | 0 | 0 |
| 513 | 64 | 65 | 是 | 0.0 | 6303744 | 0 | 0 |
| 600 | 64 | 65 | 是 | 0.0 | 7372800 | 0 | 0 |
| 1023 | 64 | 65 | 是 | 0.0 | 12570624 | 0 | 0 |
| 1050 | 64 | 65 | 是 | 0.0 | 12902400 | 0 | 0 |

W=1024设备缓存单测：

| W | 最后绝对位置 | max_abs | 原始位模式一致 |
| --- | --- | --- | --- |
| 1024 | 1022 | 0.0 | True |
| 1024 | 1023 | 0.0 | True |
| 1024 | 1024 | 0.0 | True |
| 1024 | 1025 | 0.0 | True |
| 1024 | 2047 | 0.0 | True |
| 1024 | 2048 | 0.0 | True |
| 1024 | 2049 | 0.0 | True |

HF eager抽样：

| Prefill T | HF实际生成Token | 原生Token | cos_sim | max_abs | Token一致 |
| --- | --- | --- | --- | --- | --- |
| 513 | [238468, 237501] | [238468, 237501] | 0.99999740003251014 | 0.5 | True |
| 600 | [123367, 71216] | [123367, 71216] | 0.99999460284692931 | 0.75 | True |
| 1050 | [106] | [106] | 0.99998652490552598 | 0.421875 | True |

普通生成SDK监视（该窗口还包含新形状的InfiniOps元数据和Token工作缓冲分配；零分配要求针对上表的reset_cursor_only，不能把两类窗口混为一项）：

| 字段 | 实测值 |
| --- | --- |
| d2h | 16 |
| d2h_bytes | 128 |
| max_d2h | 8 |
| h2d_bytes | 1360 |
| allocs | 17 |
| frees | 0 |

原始记录保留在`build/gemma4-step4.1/{cache.json,cache.log,acceptance.json,validation.log,validation-build.log,step1_1-regression.log,step2_1-regression.log,step2_2-regression.log,step3_1-regression.log,step3_2-regression.log,after-smi.log}`，构建输出不提交。最终标记：`STEP_4_1_ALL_6_GATES_PASS`。

## **6. 遇到的问题与解决记录**

- **报错现象**：初次编译报告`use of undeclared identifier 'INFINITY'`；随后一次编译报告cache_gather参数类型不匹配。
- **直接原因**：新设备文件缺少cmath头；gather声明少写了一个整数容量参数。
- **处理方法**：补齐头文件及声明，与定义和调用统一；随后编译安装成功，全部设备核函数实际执行通过。

- **报错现象**：第一轮六组对照完成后继续普通生成，报`[Gemma4 Kernel Launch Error] dense_binary: invalid resource handle`。
- **直接原因**：临时参考解码器独占流被销毁，而同一线程的底层BLAS资源仍关联该参考流，后续切换执行暴露无效句柄。
- **处理方法**：为StrictDecoder显式区分拥有流和借用流；测试参考解码器借用被测模型流并串行执行，析构时不销毁借用流。独立缓存和工作区仍保留，数据比较没有复用同一份缓存。修复后同一模型先完成全部长跑再普通生成，最后HF抽样与历史回归均正常。

- **报错现象**：验收重启时出现被替代的旧子进程仍存活。
- **直接原因**：只终止父验收shell不会自动终止已启动的子验收进程。
- **处理方法**：核对命令行及父子关系后，仅停止本任务创建的被替代进程树；确认mx-smi为860MiB且无GPU进程，再从头串行执行最终统一验收。被中断轮次不计入通过结果。

- **报错现象**：初版逐比特比较没有显式检查非有限值，存在相同NaN位模式被视为相等的测试缺口；未观察到实际NaN。
- **直接原因**：只比较uint16位模式不能单独证明数值差为0。
- **处理方法**：比较核额外检查两边isfinite，任何NaN/Inf均令本步失败；以该最终版本完成390行logits比较。

- **报错现象**：非零pos的多Token分块追加及HPCC/Mars验证未执行。
- **直接原因**：本步实现首次完整Prefill加单TokenDecode；当前机器无HPCC/Mars SDK。
- **处理方法**：分块追加入口明确报错；本步硬件结论仅覆盖MACA/MetaX。HF只做明确列出的三组抽样，不声称与HF全部长跑逐比特一致；逐比特要求由独立Ring/全历史线性对照完成。

## **7. 下一步衔接**

- **已就绪的输出物**：独立双模KV模块、零独立存储的共享视图、设备绝对位置表、完整超窗Prefill瞬态保护、快速重置、只读精确账本及六门禁验收入口；Step 3.2的20题严格结果仍保持20/20。
- **下一步计划**：Step 4.2的具体范围以用户后续指令为准；继续前复核窗口严格小于W、单层发布顺序、瞬态释放时机和共享源几何，不提前实施未给定步骤。

---

# **工作日志：Step 4.2 — 512 Query 分块注意力与零拷贝 GQA 分组 GEMM**

## **1. 基本信息**

| 字段 | 内容 |
| ---- | -------------------------------------- |
| 所属阶段 | Phase 4（对应里程碑 M11 & M14.1） |
| 执行状态 | 已完成，6 项门禁全部 PASS |
| 运行环境 | x86_64 / MetaX C550，板上 65536 MiB / SDK 可见 65120 MiB，Wavefront=64 / MACA 3.10.2.6 / Python 3.12.11 / mxcc 1.0.0，-x maca / PyTorch 2.10.0+metax3.10.2.6 / Transformers 5.24.1 / ABI=1 |
| 前置依赖 | Step 4.1（确认已满足，源码 682cf17，目录回填 8c17f60） |

PyTorch 是现有定制张量计算框架；Transformers 是提供官方模型实现的软件库；MACA 是设备运行库和编译工具组成的软件开发套件，mxcc 是其中的编译器。Wavefront 是设备线程执行组，本机为 64 个线程。FP32 是 32 位浮点格式，BF16 是 16 位浮点格式；MiB 为 1048576 字节，GiB 为 1073741824 字节。

## **2. 这一步干了什么（目标与结果摘要）**

- Query 是发起注意力查询的向量；新增 `Gemma4EagerAttention` 模块，沿 Query 维以 512 行复用同一份分数存储。每个完整模型仅持有一个该模块，全部解码层共用。
- GQA 是多个 Query 头共享一组 Key/Value 头的注意力结构。分组 GEMM 是由 `mcblasGemmStridedBatchedEx` 执行的一批矩阵乘法；使用 `strideA=0` 重复读取同一 KV 头，没有将 K/V 扩展到 Query 头数。
- 31B 两种 4096 长度的真实设备算子几何均分配 268435456 B 工作区，即 256.00 MiB；实际全矩阵物化对照分配 2147483648 B，即 2.00 GiB，压缩 8 倍。此处只验证该模型的算子几何，没有加载其完整权重推理。
- 64 组分块/全矩阵物化对照逐比特一致；真实 E2B 的 8 个输入长度共生成 73 个 Token，全部与 HuggingFace eager 一致。Token 是模型词表中的整数编号，eager 是 Transformers 逐算子执行的注意力实现；历史验收入口全部通过，`prompts_20` 为 20/20。
- 不做本步，4096 长度注意力仍需按完整 Query 长度分配分数和概率，并复制 GQA 的 K/V；无法通过本步 260 MiB 工作区门禁。该问题是空间使用超限，不是一个已经观察到的运行时异常。

## **3. 具体怎么干的（按执行顺序逐项记录）**

### **3.1 环境复核与原路径检查**

- **目的**：确认起点、ABI 和显存基线，并定位原完整矩阵注意力实现。ABI 是 C++ 标准库二进制接口的构建选项，必须与定制 PyTorch 一致。
- **执行命令**：以下及后续远端命令均先执行第一行恢复环境；源码文件通过 SFTP 上传，SFTP 是通过 SSH 传输文件的协议。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git status --short
  git log -3 --oneline
  cat AGENTS.md
  cat csrc/models/gemma4/gemma4_strict_decoder.hpp
  cat csrc/models/gemma4/gemma4_strict_decoder.cpp
  cat csrc/models/gemma4/gemma4_kv_cache.hpp
  cat csrc/models/gemma4/gemma4_kv_cache.cpp
  cat xmake.lua
  mx-smi
  python3 - <<'PY'
  import platform,sys,torch,transformers
  print('arch',platform.machine(),'python',sys.version.split()[0],'torch',torch.__version__,'transformers',transformers.__version__,'ABI',int(torch._C._GLIBCXX_USE_CXX11_ABI))
  PY
  mxcc --version | head -4
  ```

- **涉及文件与改动说明**：原 `StrictDecoder::attention` 使用 `cache_gather` 将 K/V 展开到 Q 头，分配完整 `scores/probs`，调用 InfiniOps Softmax，再解包输出。本步替换该路径，不修改底层子模块。
- **关键参数与决策依据**：原仓库无未提交改动，HEAD=`8c17f60`；显存 `860/65536 MiB`；历史探针复测 `total_vram_mib=65120,wavefront_size=64,max_threads_per_block=1024`；实测 `arch x86_64 python 3.12.11 torch 2.10.0+metax3.10.2.6 transformers 5.24.1 ABI 1`；`mxcc version 1.0.0 (a4e493749b)`。MACA 运行库版本由 `mx-smi` 输出确认为 3.10.2.6。

### **3.2 独立注意力、原地 Softmax 与缓存接入**

- **目的**：在固定工作区内保留绝对位置掩码，并取消 GQA 头展开。QK 是 Query 与 Key 转置的乘积，PV 是概率与 Value 的乘积；mcblas 是 MACA 提供的矩阵计算库。Prefill 是处理初始输入序列的前向计算，Decode 是随后每次处理一个新增 Token 的前向计算。Softmax 是把一行分数转为和为 1 的概率的运算；BF16 是 16 位浮点格式；FP32 是 32 位浮点格式；RNE 是按最近值、平局取偶数的舍入规则。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  find /opt/maca/include -iname '*mcblas*' | head -15
  grep -n 'MCBLAS_GEMM_ALGO\|MCBLAS_GEMM_DEFAULT\|MCBLAS_COMPUTE_32F' /opt/maca/include/mcblas/mcblas.h | head -50
  bash scripts/gemma4/build_infinilm.sh
  ```

- **涉及文件与改动说明**：
  - `gemma4_eager_attention.hpp/.cpp`：`run` 接收 token-major 的 `Q[T,Q,D]` 与 `K/V[S,K,D]`；生产分块长度为 `min(512,T)`。掩码入口传 `q_start_pos+q_off`，核函数内再加局部行号，保证 `abs_q=q_start_pos+q_off+r`。
  - `gemma4_attention_kernels.h/.maca`：每行一个 256 线程 Block，用 `__shared__ float[256]` 和同步树规约完成最大值与指数和；无 Wavefront-32 假设。`isfinite(row_max)` 为假时输出全零。每 256 个元素先读入寄存器，整块同步后再压缩写入行首，写后再次同步，防止 BF16 写覆盖尚未读取的 FP32 元素。
  - 概率覆盖同一分数行的前半字节，`ld_p=2*S` BF16 元素；没有单独概率分配。融合核先将 QK 分数按官方 eager 的 BF16 结果做 RNE 舍入，再以 FP32 求最大值、指数和与归一化；这不另分配 BF16 分数矩阵。每组 `batchCount=Q/K`，QK/PV 均用 FP32 累加和 4 字节 float alpha/beta，GEMM、句柄创建、流设置及标量模式设置的状态均经 `blas_check` 处理。
  - `StrictDecoder`：正式路径直接读取 Ring 的物理槽及设备 `positions`；全局/线性路径通过指针偏移定位首个 KV。Ring Cache 是按固定容量循环存储的 KV 缓存；Shared-KV 是共享已有层的 KV 指针的规则。超窗 Prefill 继续读取 Step 4.1 保留的完整瞬态锚点，全部共享消费者完成后释放。
  - `d_img_group_ids` 是预留的设备端图像分组索引指针，文本默认空；当前非空会明确抛出未实现异常，没有声称完成同图双向掩码。
  - `gemma4_attention_bindings.cpp` 暴露独立 `run/audit`，`gemma4_decoder_bindings.cpp` 暴露模型 `attention_workspace_audit`，`bindings.cc` 注册接口；`xmake.lua` 链接 `mcblas` 并添加新头文件依赖。
- **关键参数与决策依据**：`kQueryChunkSize=512`，线程块 256；`MCBLAS_COMPUTE_32F`，`alpha=spec.attn_scaling=1.0f`，`beta=0.0f`，PV alpha=`1.0f`；`-D_GLIBCXX_USE_CXX11_ABI=1`。构建脚本使用 `pip install -e . --no-build-isolation --no-deps`，没有安装或替换 PyTorch。实际头文件为 `/opt/maca/include/mcblas/mcblas.h`。

### **3.3 有限精度对照修正与真实验收**

- **目的**：排除 GEMM 维度和 Ring 槽顺序改变浮点归约顺序造成的对照差异，同时严格保留工作区、Token 和历史门禁。ULP 是某个浮点值与相邻可表示值的距离；D2H 是设备到主机的数据传输。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  python3 -u tests/gemma4/test_step4_2_chunked_attention_boundaries.py --part ops
  python3 -u build/gemma4-step4.2/diagnose_blas.py
  python3 -u build/gemma4-step4.2/diagnose_math.py
  g++ -shared -fPIC -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -I"$MACA_PATH/include" tests/gemma4/metax_cache_copy_guard.cpp -ldl -o build/gemma4-step4.2/libcache_copy_guard.so
  env LD_PRELOAD="$PWD/build/gemma4-step4.2/libcache_copy_guard.so" python3 -u tests/gemma4/test_step4_2_chunked_attention_boundaries.py --part model
  bash scripts/gemma4/validate_step4_2.sh > build/gemma4-step4.2/validation.log 2>&1
  ```

- **涉及文件与改动说明**：
  - 全矩阵物化对照实际保留 `Q*T*S` 的完整 FP32 分数，再一次处理全部分数行，不复用 512 行分数存储。为锁定有限精度运算次序，QK/PV 在两种模式都使用最多 512 列的 BLAS 面板。该对照通过多条固定面板 GEMM 生成并保留完整分数矩阵，2 GiB 工作区确实分配且实跑。
  - 仅 `linear_reference=true` 的测试模式把其保留的完整线性历史的可见窗口排列为与 Ring 相同的物理槽顺序，仍只有 `N_kv` 头；正式 Ring 路径没有该拷贝，没有 Query 头展开。该设置用于控制 FP32 求和次序，不能据此声称任意排列的浮点归约都逐比特相同。
  - 新测试对两种 4K 几何执行真实注意力。31B 官方配置实查窗口为 1024；初次大几何使用 W=512，最终按官方 W=1024 补跑完整算子验收后重建聚合报告，历史回归使用的实现未变化。并用逐头、逐 512 行的 PyTorch FP32 QK/Softmax/PV 计算参考，参考计算不采用本地 BF16 概率中间值。独立随机输入 Q/K 的标准差为 `1/sqrt(D)`，V 为标准正态分布。
  - 64 组对照使用 D=256/512、G=8/2、W=512/1024 的完整组合，每组覆盖 8 个长度。另测设备 Ring 位置表、非零线性起点及全掩码零输出。
  - 8 个模型提示由已有 T01 的真实 Token ID 确定性重复生成，没有宣称它们是自然长文数据集。`max_new_tokens=16`，遇 EOS 提前停止；EOS 是结束生成的标记，本次均以 106 结束。每组全部 Top-5 分数、相邻 ULP 与首二名间距保存到 `model.json`。
  - `validate_step4_2.sh` 实际调用 Step 4.1，后者嵌套调用 3.2、3.1、2.2、2.1、1.1；另单独执行 1.2。校验各历史日志的新时间戳和 PASS 标记，避免把旧日志当成本次结果。
- **关键参数与决策依据**：`LD_PRELOAD` 是让进程启动时加载拷贝监视动态库的环境变量。默认 `GEMMA4_SYNC_DEBUG=0`；`GEMMA4_CHECK_KERNEL_LAUNCH` 是检查设备核发射错误的宏，新增核发射由 `GEMMA4_CHECK_KERNEL_LAUNCH` 永久检查。`max_seq_len=2560`；模型贪婪生成；`allow_tf32=False`；随机种子 20260442；参考余弦阈值 `>0.99999`。8 组逐 Token 比较均无差异。

### **3.4 工作日志追加、暂存检查与推送**

- **目的**：将本步源码及完整记录保存到指定分支，排除构建文件。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  python3 build/gemma4-step4.2/append_worklog.py
  git check-ignore scripts/gemma4/validate_step4_2.sh worklogs/WORKLOG.md || true
  git diff --check
  git submodule foreach --recursive 'test -z "$(git status --porcelain)"'
  git add csrc/models/gemma4/gemma4_eager_attention.hpp csrc/models/gemma4/gemma4_eager_attention.cpp csrc/models/gemma4/kernels/gemma4_attention_kernels.h csrc/models/gemma4/kernels/gemma4_attention_kernels.maca csrc/models/gemma4/gemma4_attention_bindings.cpp csrc/models/gemma4/gemma4_strict_decoder.hpp csrc/models/gemma4/gemma4_strict_decoder.cpp csrc/models/gemma4/gemma4_decoder_bindings.cpp csrc/pybind11/bindings.cc xmake.lua tests/gemma4/test_step4_2_chunked_attention_boundaries.py scripts/gemma4/validate_step4_2.sh worklogs/WORKLOG.md
  git diff --cached --name-only
  git commit -m "feat(gemma4): add chunked eager attention and zero-copy grouped GEMM"
  git push origin feat/gemma4-metax
  git add worklogs/WORKLOG.md
  git commit -m "docs(worklog): record Step 4.2 source commit"
  git push origin feat/gemma4-metax
  git status --short
  git rev-parse HEAD
  git ls-remote origin refs/heads/feat/gemma4-metax
  ```

- **涉及文件与改动说明**：日志只追加到 `worklogs/WORKLOG.md`，顶部目录回填源码提交；没有创建独立步骤日志。`.gitignore` 已有 `!/scripts/gemma4/*.sh` 和 `!/worklogs/*.md`，检查两文件均未被忽略，无需多余改动。
- **关键参数与决策依据**：目标 `origin feat/gemma4-metax`；源码提交见顶部目录，目录回填提交及远端一致性结果同时在交付回复列出。构建证据保留在未跟踪的 `build/gemma4-step4.2/`，不提交动态库、权重或临时诊断程序。

## **4. 文件变更清单**

| 文件路径 | 操作类型（新建/修改/删除） | 作用说明 |
| --- | --- | --- |
| `csrc/models/gemma4/gemma4_eager_attention.hpp` | 新建 | 独立模块接口、512 分块常量、单份工作区及只读审计。 |
| `csrc/models/gemma4/gemma4_eager_attention.cpp` | 新建 | 受检分组 GEMM、strideA=0、FP32 分数、概率原地复用、全矩阵物化对照。 |
| `csrc/models/gemma4/kernels/gemma4_attention_kernels.h` | 新建 | 融合掩码与 Softmax 核函数的宿主声明。 |
| `csrc/models/gemma4/kernels/gemma4_attention_kernels.maca` | 新建 | 256 线程 FP32 规约、绝对位置掩码、全掩码保护和带同步的 BF16 原地压缩。 |
| `csrc/models/gemma4/gemma4_attention_bindings.cpp` | 新建 | 独立注意力 run/audit 测试绑定。 |
| `csrc/models/gemma4/gemma4_strict_decoder.hpp` | 修改 | 每个完整模型持有一个 Gemma4EagerAttention，所有层复用。 |
| `csrc/models/gemma4/gemma4_strict_decoder.cpp` | 修改 | 替换原注意力；探针关闭时不做布局拷贝；线性测试对照读出顺序与 Ring 一致；先销毁 BLAS 再销毁流。 |
| `csrc/models/gemma4/gemma4_decoder_bindings.cpp` | 修改 | 新增 attention_workspace_audit 只读接口。 |
| `csrc/pybind11/bindings.cc` | 修改 | 注册独立注意力绑定。 |
| `xmake.lua` | 修改 | 链接 mcblas，并追踪新核函数头文件依赖。 |
| `tests/gemma4/test_step4_2_chunked_attention_boundaries.py` | 新建 | 2 种 4K 几何、64 组分块对照、设备位置掩码、8 组真实模型生成及拷贝审计。 |
| `scripts/gemma4/validate_step4_2.sh` | 新建 | 构建、专项测试、全部历史入口、子模块与显存统一验收。 |
| `worklogs/WORKLOG.md` | 修改 | 追加本条记录并维护步骤目录。 |

## **5. 验收测试与定量门禁核对**

- **验证命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/validate_step4_2.sh > build/gemma4-step4.2/validation.log 2>&1
  python3 -u tests/gemma4/test_step4_2_chunked_attention_boundaries.py --part ops > build/gemma4-step4.2/ops-final.log 2>&1
  bash -n scripts/gemma4/validate_step4_2.sh
  python3 build/gemma4-step4.2/recheck_all.py > build/gemma4-step4.2/recheck.log 2>&1
  git diff --check
  git submodule foreach --recursive 'test -z "$(git status --porcelain)"'
  mx-smi
  ```

- **门禁核对表**：`cos_sim` 是两个输出向量的余弦相似度，`max_abs` 是逐元素差的最大绝对值。

| 序号 | 验收项 | 目标标准 | 实测结果（附关键原始输出） | 结论 |
| -- | --- | ---- | ------------- | ----------- |
| 1 | 31B 几何 4K 工作区与正确性 | <=260 MiB；参考 cos>0.99999；无 KV 展开 | 两种几何均 `268435456 B=256.00 MiB`；物化对照 `2147483648 B`，8 倍压缩；参考值见下表；`kv_expansion_bytes=0,separate_probs_bytes=0,zero_copy_gqa=true` | PASS |
| 2 | 分块数学等价 | 64 组 max_abs=0 且参考 cos>0.99999 | `64/64` 逐比特一致；最小参考 cos=0.999996814153245；全掩码零输出且有限 | PASS |
| 3 | 真实 E2B 长上下文 | 8/8 HF eager 逐 Token 一致 | `8/8`，共 73 个 Token 一致；首步 logits 不声称逐比特一致，最大绝对差实际为 1.0625 | PASS |
| 4 | 静态、受检发射与拷贝 | 禁止项 0，发射 100% 检查，D2H 最大 8 B | `model_name_matches=0,cpu_matches=0,launch_sites=25,checked_launch_sites=25`；8 组最大单次 D2H 均 8 B | PASS |
| 5 | 历史回归与子模块 | 全部入口 PASS；text20=20/20；递归子模块干净 | 1.1、1.2、2.1、2.2、3.1、3.2、4.1 全部 PASS；Step 4.1 390 行 logits 逐比特一致；`text20_matches=20`；递归子模块状态为空；主仓提交后复核为空 | PASS |
| 6 | 显存回落 | 基线 860 MiB，差<=2 MiB | `baseline_mib=860,after_exit_mib=860,delta_mib=0`；终端 `STEP_4_2_ALL_6_GATES_PASS` | PASS |

工作区是本模块显式分配的临时分数存储；不包含输入 Q/K/V、输出、模型权重、KV 缓存和供应商 BLAS 自身内部资源。两个目标几何均没有其他模块临时设备分配。

| 几何 | N_q / N_kv / D | T_q / S_kv | 工作区 B / MiB | 全矩阵对照 B / GiB | 压缩倍数 | 参考 cos_sim | max_abs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 31B 全局 | 32 / 4 / 512 | 4096 / 4096 | 268435456 / 256.00 | 2147483648 / 2.00 | 8 | 0.999997035958630 | 0.015625 |
| 31B 滑窗 W=1024 | 32 / 16 / 256 | 4096 / 4096 | 268435456 / 256.00 | 2147483648 / 2.00 | 8 | 0.999996922334499 | 0.015625 |

下表每个长度列为分块版与全矩阵物化对照的 `max_abs`；64 项同时进行了 BF16 原始 16 位值相等检查，不只比较余弦。

| D | G | W | 511 | 512 | 513 | 1023 | 1024 | 1025 | 2048 | 2560 | 参考最小 cos_sim |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 8 | 512 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.999996884099 |
| 256 | 8 | 1024 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.999996962393 |
| 256 | 2 | 512 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.999996917389 |
| 256 | 2 | 1024 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.999996945407 |
| 512 | 8 | 512 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.999996814153 |
| 512 | 8 | 1024 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.999997013297 |
| 512 | 2 | 512 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.999996859320 |
| 512 | 2 | 1024 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.999996932517 |

| 输入长度 | 实际生成数 | HF / Native 逐 Token | 首步 logits cos_sim | max_abs | 最大单次 D2H B | 模型工作区峰值 B |
| --- | --- | --- | --- | --- | --- | --- |
| 511 | 15 | 完全一致 | 0.999997220478790 | 0.4375 | 8 | 8355872 |
| 512 | 14 | 完全一致 | 0.999996600950138 | 0.5625 | 8 | 8388608 |
| 513 | 13 | 完全一致 | 0.999997581746610 | 0.5 | 8 | 8404992 |
| 1023 | 7 | 完全一致 | 0.999996840490711 | 0.875 | 8 | 16760832 |
| 1024 | 6 | 完全一致 | 0.999995029472322 | 0.875 | 8 | 16777216 |
| 1025 | 5 | 完全一致 | 0.999997995947326 | 0.25 | 8 | 16793600 |
| 1280 | 2 | 完全一致 | 0.999984350275218 | 1.0625 | 8 | 20971520 |
| 2048 | 11 | 完全一致 | 0.999997311069116 | 0.375 | 8 | 33554432 |

各长度的 HF 与 Native 完全相同的完整生成 Token ID：

- `511`：`[19982, 33561, 238468, 237501, 215374, 123367, 71216, 237536, 170968, 159538, 237987, 237658, 29099, 236924, 106]`。
- `512`：`[33561, 238468, 237501, 215374, 123367, 71216, 237536, 170968, 159538, 237987, 237658, 29099, 236924, 106]`。
- `513`：`[238468, 237501, 215374, 123367, 71216, 237536, 170968, 159538, 237987, 237658, 29099, 236924, 106]`。
- `1023`：`[170968, 159538, 237987, 237658, 29099, 236924, 106]`。
- `1024`：`[159538, 237987, 237658, 29099, 236924, 106]`。
- `1025`：`[237987, 237658, 29099, 236924, 106]`。
- `1280`：`[236924, 106]`。
- `2048`：`[215374, 123367, 71216, 237536, 170968, 159538, 237987, 237658, 29099, 236924, 106]`。

原始证据：`build/gemma4-step4.2/acceptance.json`、`ops.json`、`model.json`、`source_audit.json`、`attention.log`、`ops-final.log`、`validation.log`、`recheck.log`、各 `step*-regression.log` 和 `after-smi.log`。HPCC/Mars SDK 不存在，相关编译和实机检查**未执行**；本步仅实机验证 MACA/MetaX 文本路径。

## **6. 遇到的问题与解决记录**

- **报错现象**：首次 D=256/G=8/W=512/T=1024 对照 `bitwise_equal=false,chunk_max_abs=0.0009765625`；只固定 PV 面板后 D=512/G=2/W=512/T=1024 仍有相同最大差。
- **直接原因**：MACA 的 GEMM 在相同输入和 computeType 下，输出随 n 改变；供应商内部具体内核未追踪，不能声称已查明其调度实现。独立复现实测相同输入 PV 在 n=512 与 n=1024 下有 463 个 BF16 元素不同、最大差 0.00048828125；显式 algo -1、0..23、99..102 均不能消除该差异。math mode 0/16/2/1 也不能消除；18/17 设置返回 status=7，没有用于正式实现。
- **处理方法**：全矩阵物化参考保留完整分数，但 QK 与 PV 固定相同 512 列面板以控制运算次序；重新真实执行全部 64 组及两种 4K 对照，全部逐比特通过。首两次失败证据分别在 `ops-attempt1.*`、`ops-attempt2.*`，诊断在 `diagnose_blas.log`、`diagnose_math.log`。

- **报错现象**：首次历史回归 `RuntimeError: ring/linear logits differ bitwise at decode step 4`。
- **直接原因**：绕回后物理 Ring 槽位顺序与线性参考的时间顺序不同，GEMM/Softmax 的浮点求和次序随之变化；不能据此把同一数学注意力声称为任意排序都逐比特相同。
- **处理方法**：仅测试线性对照把可见 `N_kv` 头窗口排列为实际 Ring 槽位顺序，保留完整线性历史、独立缓存及原有窗口边界检查。正式推理不增加该读出副本，未复制为 `N_q` 头；Step 4.1 六种长度共 390 行 logits 的严格比较重新 PASS。失败证据保存在 `ring-attempt1.log`。

- **报错现象**：原 Step 3.2 K=V 官方分支回归 `cos_sim=0.9999895601009979,max_abs=0.0078125`，未达到原有 `>0.99999` 阈值。
- **直接原因**：已读取 Transformers `eager_attention_forward`：BF16 QK 矩阵乘法先产生 BF16 结果，再以 FP32 Softmax；初版直接以未舍入 FP32 QK 分数进入 Softmax，改变了官方舍入边界。
- **处理方法**：融合核入口增加 `bf16_to_f32(f32_to_bf16(x))`，保留 FP32 分数分配和 FP32 Softmax 运算，恢复官方 BF16 QK 的 RNE 舍入点；没有修改旧测试、参考或阈值。重新执行全部 6 项门禁；该分支最终 `cos_sim=1.0,max_abs=0.0,factory_weight_slots=15`。失败证据保存在 `keqv-attempt1.log`。

## **7. 下一步衔接**

- **已就绪的输出物**：独立 `Gemma4EagerAttention`、模型共享工作区及只读审计、直接 Ring/全局/瞬态 KV 注意力路径、512 分块及完整物化参考、8 边界模型生成证据和统一验收入口。
- **下一步计划**：等待 Step 4.3 的具体任务后，先加载恢复脚本并核对本步提交和工作区；不预先推断其实现范围。视觉分组指针只预留，尚未实现非空指针的视觉注意力行为。

---

# **工作日志：Step 4.3 — 显存池 Trim 与跨容量四步原子重置、双组 26 轮实机压测**

## **1. 基本信息**

| 字段 | 内容 |
| ---- | -------------------------------------- |
| 所属阶段 | Phase 4（对应里程碑 M11 & M14.1） |
| 执行状态 | 已完成，6 项门禁全部 PASS |
| 运行环境 | x86_64 / MetaX C550，板上 65536 MiB、SDK 可见 65120 MiB、Wavefront=64 / MACA 3.10.2.6 / mxcc 1.0.0，-x maca / Python 3.12.11 / PyTorch 2.10.0+metax3.10.2.6 / Transformers 5.24.1 / ABI=1 |
| 前置依赖 | Step 4.2（确认已满足，源码 f55025f，目录回填 fd992f6） |

SDK 是设备运行库及编译工具组成的软件开发套件；mxcc 是其中的编译器。PyTorch 是保留的定制张量框架，Transformers 提供官方模型实现。ABI 是 C++ 标准库二进制接口选项。BF16 是 16 位浮点格式。Wavefront 是设备线程执行组；MiB 为 1048576 字节，GiB 为 1073741824 字节。

## **2. 这一步干了什么（目标与结果摘要）**

- 显存池是保存已释放设备块供后续同尺寸申请复用的分配器。新增 `infinilm::runtime::ReusableMemoryPool`，DeviceBuffer 是封装一块设备显存及其所有权的 C++ 类型，所有模型拥有的动态 DeviceBuffer 入池，静态权重继续直接分配。
- `trimMemory()` 加锁逐块调用实际设备释放接口；统计记录使用中、空闲、峰值、驱动申请/释放次数和本次回收耗时。
- 同容量保留 KV 和注意力工作区；跨容量按 Release→Sync→Trim→Precheck+Allocate 执行。重置和前向受同一互斥锁保护；容量预检查失败后缓存为空，可重新初始化较小容量。
- 真实 E2B 和物理 31B 占位各连续完成 26 轮。Token 是词表整数编号；真实生成与 HF eager 短对话参考全部一致。eager 是官方逐算子注意力实现。31B 没有下载真实权重，本步没有声称其完整模型推理通过。
- 不做本步，旧重置先创建新 KV 再覆盖旧对象，且各动态缓冲直接独立申请；无法保障极限余量下的释放顺序、空闲回收、4096 容量前置拦截或同容量零驱动分配。

## **3. 具体怎么干的（按执行顺序逐项记录）**

### **3.1 真实分配路径检查与环境复核**

- **目的**：确认已有分配器契约以及 Gemma 动态与静态显存的实际归属。
- **执行命令**：本步所有远端项目命令都先加载恢复脚本。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git status --short
  git log -3 --oneline
  cat AGENTS.md
  grep -R -n 'ReusableMemoryPool\|trimMemory\|MemoryPool' csrc/runtime
  cat third_party/InfiniCore/submodules/InfiniRT/include/infini/rt/reusable_memory_pool.h
  cat csrc/models/gemma4/gemma4_weights.cpp
  cat csrc/models/gemma4/gemma4_kv_cache.cpp
  cat csrc/models/gemma4/gemma4_eager_attention.hpp
  cat csrc/models/gemma4/gemma4_strict_decoder.hpp
  mx-smi
  python3 - <<'PY'
  import platform,sys,torch,transformers
  print('ENV',platform.machine(),sys.version.split()[0],torch.__version__,transformers.__version__,int(torch._C._GLIBCXX_USE_CXX11_ABI))
  PY
  mxcc --version | head -4
  ```

- **涉及文件与改动说明**：InfiniRT 是提供设备运行时接口的底层库。宿主 `Runtime` 原来持有外部 `infini::rt::ReusableMemoryPool`，其 `trim()` 保留图捕获固定块，且不提供本任务十项统计。Gemma 原 `DeviceBuffer` 则直接 `gemma4Malloc/gemma4Free`，没有使用该池。图捕获固定块是执行图仍引用、不能提前回收的内存。为保留既有图生命周期契约并隔离静态参数，新建 LM 自有动态池，保留外部池原实现和子模块版本。
- **关键参数与决策依据**：开始 HEAD=`fd992f6`，主仓干净；显存 `860/65536 MiB`。本步再次执行版本查询，输出 `ENV x86_64 3.12.11 2.10.0+metax3.10.2.6 5.24.1 1`，编译器 `mxcc version 1.0.0 (a4e493749b)`。没有替换 PyTorch。

### **3.2 池、双路径重置与宿主透传**

- **目的**：把逻辑释放与物理释放分开，在清空旧容量后再决定是否允许新分配。KV 是注意力保存的 Key/Value 数据；RoPE 是缓存的位置旋转系数；Prefill 是初始序列前向，Decode 是后续逐 Token 前向。
- **执行命令**：源码通过 SSH 文件传输上传后，实际执行以下构建；脚本内部显式 ABI=1，并以 `--no-build-isolation --no-deps` 安装。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/build_infinilm.sh
  g++ -shared -fPIC -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -I"$MACA_PATH/include" tests/gemma4/metax_cache_copy_guard.cpp -ldl -o build/gemma4-step4.3/libcache_copy_guard.so
  ```

- **涉及文件与改动说明**：
  - 新池用互斥锁保护同尺寸空闲桶及指针账目，`deallocate` 只入空闲链表；`trimMemory` 逐块真实释放并清空空闲计数。析构也释放持有的块。字节计数按本池请求尺寸累计，驱动次数仅统计本池的实际 SDK 回调，静态权重及 SDK 私有资源不混入池账目；物理占用另外查询。调用者须先保证执行流不再使用待回收块；模型的所有使用和回收均在所属流和执行锁内排序。
  - `DeviceBuffer` 增加可选池；`Gemma4Weights` 创建静态权重时不传池。KV、位置表、超窗瞬态、注意力分数、激活、RoPE 和探针快照均传同一个模型池。
  - 同容量只重置游标、位置表并释放超窗/探针临时所有权，保留 KV 和分数指针，不触发驱动 malloc/free。当前文本路径没有独立的多模态缓存，未伪造其验证。
  - 跨容量先清空所有动态所有权；KV 的显式 `release_storage` 不在这一步物理释放。随后同步流，再 Trim；用设备查询函数 `mcMemGetInfo` 返回的实际可用字节和显存计划结构 `MemoryPlan` 比较，安全余量为 64 MiB；通过后才创建 KV 与 RoPE。分配异常会清理并再次 Trim。显存不足抛出 `[Gemma4Memory]`，不先调用驱动申请以触发 OOM。OOM 是设备显存不足错误。
  - `InferEngine` 是宿主推理调度类，`RankWorker` 是设备对应的工作线程类；引擎串行提交，在设备所属工作线程执行模型 Trim/统计。Pybind11 是 C++ 到 Python 的绑定库，公开整数容量和 CacheConfig 两种重置，CacheConfig 是保存最大缓存长度等属性的配置对象；同时公开 Trim 与统计接口；等待工作线程时释放 Python 解释器锁 GIL。缓存已释放时审计返回 inactive。
- **关键参数与决策依据**：计划按真实 LayerSpec 计算，保留 Step 4.1 的瞬态锚点生命周期以及 Step 4.2 的 512 Query 分数区。31B 的 2048 容量实际分项如下，安全余量不是真实分配的填充块。

| 分项 | 含义 | 实际计划字节 | MiB |
| --- | --- | --- | --- |
| kv_bytes | KV 与设备位置表 | 1006837760 | 960.195312 |
| rope_bytes | 各层类型的 cos/sin | 6291456 | 6.000000 |
| attention_bytes | 单份512-Query分数区 | 134217728 | 128.000000 |
| prefill_transient_bytes | 超窗完整KV锚点 | 1677721600 | 1600.000000 |
| activation_bytes | 按容量取最大形状的工作缓冲 | 727203848 | 693.515633 |
| safety_bytes | 仅用于预检查的余量 | 67108864 | 64.000000 |
| required_bytes | 含余量的需求总和 | 3619381256 | 3451.710945 |

### **3.3 物理回收、完整短对话和双组 26 轮测试**

- **目的**：同时验证驱动物理回收、真实文本生成、极限余量和预检查拒绝；以稳定遥测区分 SDK 字节计数与管理工具显示延迟。拷贝监视动态库通过环境变量 `LD_PRELOAD` 在进程启动时加载，用于记录实际驱动调用。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  env LD_PRELOAD="$PWD/build/gemma4-step4.3/libcache_copy_guard.so" python3 -u tests/gemma4/test_step4_3_31b_vram_stress26.py --part pool
  env LD_PRELOAD="$PWD/build/gemma4-step4.3/libcache_copy_guard.so" python3 -u tests/gemma4/test_step4_3_31b_vram_stress26.py --part placeholder
  env LD_PRELOAD="$PWD/build/gemma4-step4.3/libcache_copy_guard.so" python3 -u tests/gemma4/test_step4_3_31b_vram_stress26.py --part real
  bash scripts/gemma4/validate_step4_3.sh > build/gemma4-step4.3/validation.log 2>&1
  env LD_PRELOAD="$PWD/build/gemma4-step4.3/libcache_copy_guard.so" python3 -u tests/gemma4/test_step4_3_31b_vram_stress26.py --part real > build/gemma4-step4.3/real-final.log 2>&1
  python3 build/gemma4-step4.3/recheck_all.py > build/gemma4-step4.3/recheck.log 2>&1
  ```

- **涉及文件与改动说明**：
  - 4 个线程执行 4000 次真实设备块复用操作；预热后分配并释放 32/64/128 MiB 各两块，总计 448 MiB，再验证同尺寸复用和 Trim。
  - 随机种子为 20260443，CPU 线程数为 8，关闭 TF32，贪婪生成不采样。两个模型各预热 512、2048、16 容量，随后连续 26 轮，每轮一次跨容量和一次同容量重置。每次 Trim 后在新分配之前采样，再对预留的 KV、激活、瞬态进行设备触页，审计峰值和指针。
  - 压力测试三部分在独立进程执行，避免 HF 参考进程的缓存影响极限占位余量。每次物理观测保持当前内存状态，至少采样 1.1 秒，直到 SDK 与 mx-smi 稳定；静态回落还须同时匹配两者的基线，最多等待 8 秒。所有样本保留。此等待不计入池 Trim 的函数耗时。
  - E2B 真实加载 540 个文本权重，常驻 9257138758 B，静态权重不入动态池。最初使用单词短参考，最终补充完整 10 Token 对话模板并单独复跑全部 E2B 26 轮，再重建聚合报告；实现源码和已通过的历史检查没有变化。
  - 最终短提示 ID=`[2, 105, 2364, 107, 9259, 106, 107, 105, 4368, 107]`；HF eager BF16 参考生成=`[9259, 236888, 2088, 740]`。每轮、预热以及压测后均运行真实贪婪生成，`max_new_tokens=4`，总长度不超过最小容量 16；全部一致。
  - 31B 真实权重**未下载**。官方配置在 meta 设备（只保存形状、不分配权重存储）构造，统计唯一参数 31273086512 个，BF16 为 62546173024 B；实机分配并触页这一等量静态块。实测未加额外保留时为 60562 MiB；另加 **434 MiB 明确标注的静态保留块，不计作权重**，将基线压到 60996 MiB，保证给定极限余量。
  - 占位基线的 SDK 可用量为 3639685120 B（3471.074219 MiB，3.389721 GiB），而 mx-smi 板上余量为 4540 MiB。两种口径存在实际差异，未推断其内部实现原因；前置判断始终采用 SDK 较小值。
- **关键参数与决策依据**：所有同容量耗时用 C++ 墙钟测量且包含流完成同步；同容量也用独立拷贝监视库验证真实驱动申请/释放都为 0。Trim 耗时包含池遍历和真实驱动释放，不包含前一阶段同步、后续重建和遥测等待。两组 26 轮全部保留，没有剔除离群值。

### **3.4 累计日志、暂存审计和 GitHub 推送**

- **目的**：只提交源码和单文件累计工作记录，并核对远端。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  python3 build/gemma4-step4.3/append_worklog.py
  git diff --check
  git check-ignore scripts/gemma4/validate_step4_3.sh worklogs/WORKLOG.md || true
  git add csrc/engine/infer_engine.cpp csrc/engine/infer_engine.hpp csrc/engine/rank_worker.cpp csrc/engine/rank_worker.hpp csrc/models/gemma4/gemma4_decoder_bindings.cpp csrc/models/gemma4/gemma4_eager_attention.cpp csrc/models/gemma4/gemma4_eager_attention.hpp csrc/models/gemma4/gemma4_for_causal_lm.cpp csrc/models/gemma4/gemma4_for_causal_lm.hpp csrc/models/gemma4/gemma4_kv_cache.cpp csrc/models/gemma4/gemma4_kv_cache.hpp csrc/models/gemma4/gemma4_memory.cpp csrc/models/gemma4/gemma4_memory_bindings.cpp csrc/models/gemma4/gemma4_memory_plan.cpp csrc/models/gemma4/gemma4_memory_plan.hpp csrc/models/gemma4/gemma4_strict_decoder.cpp csrc/models/gemma4/gemma4_strict_decoder.hpp csrc/models/gemma4/gemma4_weights.cpp csrc/models/gemma4/gemma4_weights.hpp csrc/models/gemma4/kernels/gemma4_maca_compat.h csrc/models/infinilm_model.hpp csrc/pybind11/bindings.cc csrc/pybind11/engine/engine.hpp csrc/runtime/reusable_memory_pool.cc csrc/runtime/reusable_memory_pool.hpp scripts/gemma4/validate_step4_3.sh tests/gemma4/test_step4_3_31b_vram_stress26.py tests/gemma4/test_step4_3_engine_memory.py worklogs/WORKLOG.md
  git diff --cached --name-only
  git commit -m "feat(gemma4): add reusable memory pool and atomic cache capacity reset"
  git push origin feat/gemma4-metax
  git add worklogs/WORKLOG.md
  git commit -m "docs(worklog): record Step 4.3 source commit"
  git push origin feat/gemma4-metax
  git status --short
  git submodule foreach --recursive 'test -z "$(git status --porcelain)"'
  git rev-parse HEAD
  git ls-remote origin refs/heads/feat/gemma4-metax
  ```

- **涉及文件与改动说明**：只追加 `worklogs/WORKLOG.md` 并更新顶部目录；没有独立步骤日志。`.gitignore` 已放行 `scripts/gemma4/*.sh` 和 `worklogs/*.md`，新入口赋可执行权限。
- **关键参数与决策依据**：目标 `origin feat/gemma4-metax`；源码提交回填目录，交付回复列出目录回填提交和远端相等证明。暂存区排除 build、artifacts、动态库、权重与临时诊断数据；提交后主仓及递归子模块复核为空。

## **4. 文件变更清单**

| 文件路径 | 操作类型（新建/修改/删除） | 作用说明 |
| --- | --- | --- |
| `csrc/engine/infer_engine.cpp` | 修改 | 按提交锁调度内存命令并等待所有工作线程完成。 |
| `csrc/engine/infer_engine.hpp` | 修改 | 声明宿主 Trim 和每个 rank 的模型池统计。 |
| `csrc/engine/rank_worker.cpp` | 修改 | 在设备所属工作线程执行模型 Trim/统计，并处理完成通知和异常。 |
| `csrc/engine/rank_worker.hpp` | 修改 | 增加内存命令类型、结果及入队接口。 |
| `csrc/models/gemma4/gemma4_decoder_bindings.cpp` | 修改 | 接入新方法，审计加锁，已释放缓存返回 inactive 而非空指针解引用。 |
| `csrc/models/gemma4/gemma4_eager_attention.cpp` | 修改 | 分数工作区入池，暴露指针审计；注意力数学保持原实现。 |
| `csrc/models/gemma4/gemma4_eager_attention.hpp` | 修改 | 池所有权、reserve_workspace/release_workspace 声明。 |
| `csrc/models/gemma4/gemma4_for_causal_lm.cpp` | 修改 | 透传接口，读取 StaticKVCacheConfig 的真实容量；生成和前向与重置互斥。 |
| `csrc/models/gemma4/gemma4_for_causal_lm.hpp` | 修改 | 模型 Trim/统计接口及宿主基类覆写声明。 |
| `csrc/models/gemma4/gemma4_kv_cache.cpp` | 修改 | KV、位置表和超窗瞬态入池；Release 阶段只退还池，不先释放物理块。 |
| `csrc/models/gemma4/gemma4_kv_cache.hpp` | 修改 | 共享池参数、显式存储释放与 Prefill 预留接口。 |
| `csrc/models/gemma4/gemma4_memory.cpp` | 新建 | 同容量快路径、Release/Sync/Trim/Precheck+Allocate、失败清理及实机缓冲预留。 |
| `csrc/models/gemma4/gemma4_memory_bindings.cpp` | 新建 | 池、统计、Trim 观测回调、计时和明确标注的静态占位测试辅助。 |
| `csrc/models/gemma4/gemma4_memory_plan.cpp` | 新建 | 按 LayerSpec 计算 KV、位置表、RoPE、分块分数、激活和超窗锚点峰值。 |
| `csrc/models/gemma4/gemma4_memory_plan.hpp` | 新建 | 精确显存分项及工作缓冲计划结构。 |
| `csrc/models/gemma4/gemma4_strict_decoder.cpp` | 修改 | 激活、RoPE、探针全部入池；前向和模式修改串行；析构同步、清理、Trim。 |
| `csrc/models/gemma4/gemma4_strict_decoder.hpp` | 修改 | 模型池、执行互斥锁、重置报告和清理/预留方法。 |
| `csrc/models/gemma4/gemma4_weights.cpp` | 修改 | 绑定实际设备分配/释放回调及 stats JSON；保持权重独立常驻。 |
| `csrc/models/gemma4/gemma4_weights.hpp` | 修改 | DeviceBuffer 增加可选共享池；静态权重默认不入池。 |
| `csrc/models/gemma4/kernels/gemma4_maca_compat.h` | 修改 | 补充设备显存查询 API 映射。 |
| `csrc/models/infinilm_model.hpp` | 修改 | 增加默认 Trim/统计虚接口供宿主调度。 |
| `csrc/pybind11/bindings.cc` | 修改 | 注册内存池和测试辅助绑定。 |
| `csrc/pybind11/engine/engine.hpp` | 修改 | 宿主暴露整数容量重置、Trim、统计，等待工作线程时释放 GIL。 |
| `csrc/runtime/reusable_memory_pool.cc` | 新建 | allocate/deallocate、真实驱动 Trim、析构回收与加锁统计。 |
| `csrc/runtime/reusable_memory_pool.hpp` | 新建 | 新类、互斥锁、同尺寸空闲桶及十项统计结构。 |
| `scripts/gemma4/validate_step4_3.sh` | 新建 | 统一构建、实测、全部历史回归、静态检查和显存门禁。 |
| `tests/gemma4/test_step4_3_31b_vram_stress26.py` | 新建 | 真实驱动回收、4 线程复用、双组 26 轮、完整短对话生成和前置拒绝。 |
| `tests/gemma4/test_step4_3_engine_memory.py` | 新建 | 真实 InferEngine→RankWorker→Gemma4 的容量/Trim/统计路由测试。 |
| `worklogs/WORKLOG.md` | 修改 | 单文件追加本步完整记录并更新目录。 |

## **5. 验收测试与定量门禁核对**

- **验证命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/validate_step4_3.sh > build/gemma4-step4.3/validation.log 2>&1
  env LD_PRELOAD="$PWD/build/gemma4-step4.3/libcache_copy_guard.so" python3 -u tests/gemma4/test_step4_3_31b_vram_stress26.py --part real > build/gemma4-step4.3/real-final.log 2>&1
  python3 build/gemma4-step4.3/recheck_all.py > build/gemma4-step4.3/recheck.log 2>&1
  git submodule foreach --recursive 'test -z "$(git status --porcelain)"'
  mx-smi
  ```

- **门禁核对表**：

| 序号 | 验收项 | 目标标准 | 实测结果（附关键原始输出） | 结论 |
| -- | --- | ---- | ------------- | ----------- |
| 1 | 池精确回收 | 空闲非零→0；SDK/SMI 恢复偏差<=2 MiB | 469762048 B 入空闲，Trim 后 blocks/bytes=0；mx-smi 874→1322→874 MiB；SDK free 前后相差 0 B | PASS |
| 2 | E2B 连续压测和生成 | 26/26；同容量最大<0.3 ms、驱动 malloc/free=0；缩容 Trim<5 ms；Token 全同 | 26/26；最大 0.118863 ms；26 次驱动申请/释放增量均 0；缩容 Trim 最大 0.649401 ms；完整短对话每轮及结束生成均匹配 | PASS |
| 3 | 31B 物理占位和拒绝 | 26/26，峰值<=65260 MiB；缩容回收3000–3950 MiB、Trim<5 ms；4096 前置拒绝 | 26/26，峰值 64386 MiB；缩容 3387.710945 MiB，Trim 最大 2.196747 ms；4096 拒绝后 in_use/cached=0，可恢复 16 | PASS |
| 4 | 静态与发射检查 | 禁止标识 0；受检发射100% | `model_name_matches=0,cpu_matches=0,launch_sites=25,checked_launch_sites=25` | PASS |
| 5 | 历史及纯净状态 | 全部旧入口 PASS；20/20；8/8；子模块干净 | 1.1、1.2、2.1、2.2、3.1、3.2、4.1、4.2 全部 PASS；20/20、8/8；宿主路由实测 PASS；递归子模块干净，主仓提交后干净 | PASS |
| 6 | 进程退出后显存 | 860 MiB，偏差<=2 MiB | `baseline_mib=860,after_exit_mib=860,delta_mib=0`；`STEP_4_3_ALL_6_GATES_PASS` | PASS |

池回收后的十项统计原值：

```json
{
  "cached_free_blocks": 0,
  "cached_free_bytes": 0,
  "driver_alloc_count": 36,
  "driver_free_count": 36,
  "in_use_blocks": 0,
  "in_use_bytes": 0,
  "last_trim_freed_bytes": 469762048,
  "last_trim_ms": 0.166963,
  "peak_in_use_bytes": 469762048,
  "trim_count": 3
}
```

| 对象 | 轮数 | 静态基线 MiB | 最大峰值 MiB | 同容量中位 ms | 同容量最大 ms | 2048→16 Trim 最大 ms | 2048→16 回收 MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 真实 E2B | 26 | 10294 | 10734 | 0.090379000 | 0.118863 | 0.649401 | 473.983604–473.983604 |
| 31B 物理占位 | 26 | 60996 | 64386 | 0.102636500 | 0.160226 | 2.196747 | 3387.710945–3387.710945 |

26 轮曲线摘要如下；每次 Trim 后 E2B 均回到 10294 MiB，占位组均回到 60996 MiB，允许偏差按每次实际观测核对，不以峰值替代静态基线。表中 Trim 是从上一容量退下的完整池回收，首轮由 16 切至 512。

| 轮次 | 新容量 | E2B 峰值 MiB | E2B 同容量 ms | E2B Trim ms | 占位峰值 MiB | 占位同容量 ms | 占位 Trim ms | 占位回收 MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 10394 | 0.091182 | 0.086691 | 62048 | 0.088517 | 0.888321 | 801.492188 |
| 2 | 2048 | 10734 | 0.104902 | 0.445922 | 64386 | 0.116176 | 1.385309 | 1047.449226 |
| 3 | 16 | 10294 | 0.070390 | 0.641920 | 61798 | 0.088100 | 2.143045 | 3387.710945 |
| 4 | 512 | 10394 | 0.100559 | 0.278121 | 62048 | 0.096511 | 1.023760 | 807.437630 |
| 5 | 2048 | 10734 | 0.104562 | 0.453913 | 64386 | 0.120695 | 1.467712 | 1047.449226 |
| 6 | 16 | 10294 | 0.088347 | 0.634783 | 61798 | 0.092873 | 2.105562 | 3387.710945 |
| 7 | 512 | 10394 | 0.088741 | 0.278356 | 62048 | 0.104596 | 1.067287 | 807.437630 |
| 8 | 2048 | 10734 | 0.093128 | 0.455877 | 64386 | 0.114392 | 1.358529 | 1047.449226 |
| 9 | 16 | 10294 | 0.086497 | 0.624455 | 61798 | 0.081109 | 2.151230 | 3387.710945 |
| 10 | 512 | 10394 | 0.065298 | 0.280376 | 62048 | 0.091526 | 1.024866 | 807.437630 |
| 11 | 2048 | 10734 | 0.093987 | 0.439681 | 64386 | 0.119596 | 1.357660 | 1047.449226 |
| 12 | 16 | 10294 | 0.090511 | 0.649401 | 61798 | 0.090747 | 2.167761 | 3387.710945 |
| 13 | 512 | 10394 | 0.088944 | 0.284363 | 62048 | 0.090134 | 1.008659 | 807.437630 |
| 14 | 2048 | 10734 | 0.112067 | 0.448713 | 64386 | 0.126819 | 1.382663 | 1047.449226 |
| 15 | 16 | 10294 | 0.098312 | 0.640481 | 61798 | 0.087518 | 2.196747 | 3387.710945 |
| 16 | 512 | 10394 | 0.085905 | 0.317708 | 62048 | 0.092698 | 1.040825 | 807.437630 |
| 17 | 2048 | 10734 | 0.103897 | 0.433447 | 64386 | 0.128740 | 1.367345 | 1047.449226 |
| 18 | 16 | 10294 | 0.087340 | 0.631894 | 61798 | 0.105971 | 2.181247 | 3387.710945 |
| 19 | 512 | 10394 | 0.088422 | 0.272997 | 62048 | 0.090872 | 1.041778 | 807.437630 |
| 20 | 2048 | 10734 | 0.118863 | 0.449469 | 64386 | 0.129464 | 1.371318 | 1047.449226 |
| 21 | 16 | 10294 | 0.075843 | 0.633957 | 61798 | 0.115466 | 2.173818 | 3387.710945 |
| 22 | 512 | 10394 | 0.090247 | 0.310235 | 62048 | 0.104155 | 1.361775 | 807.437630 |
| 23 | 2048 | 10734 | 0.104134 | 0.440752 | 64386 | 0.158639 | 1.362633 | 1047.449226 |
| 24 | 16 | 10294 | 0.088040 | 0.636172 | 61798 | 0.094788 | 2.140424 | 3387.710945 |
| 25 | 512 | 10394 | 0.087233 | 0.281545 | 62048 | 0.101118 | 1.027168 | 807.437630 |
| 26 | 2048 | 10734 | 0.103928 | 0.443577 | 64386 | 0.160226 | 1.361612 | 1047.449226 |

4096 拦截原始异常：

```text
[Gemma4Memory] physical precheck rejected capacity=4096 required_bytes=6332063752 free_bytes=3639685120; old dynamic storage released, stream drained, pool trimmed
```

拒绝后的池：`in_use_blocks=0,in_use_bytes=0,cached_free_blocks=0,cached_free_bytes=0`；驱动申请计数未增加，随后实际初始化 16 并清理成功。

证据目录为 `build/gemma4-step4.3/`：`acceptance.json`、`pool.json`、`e2b.json`、`placeholder.json`、`engine.json`、`stress.log`、`real-final.log`、`recheck.log`、全部历史入口日志及 `after-smi.log`。HPCC/Mars SDK 不存在，相关编译和实机验证**未执行**；31B 真实权重完整推理**未执行**，占位只验证物理内存生命周期，不生成该模型的推理结果。

## **6. 遇到的问题与解决记录**

- **报错现象**：初次池测试 SDK 可用字节完全恢复，但立即采样 `mx-smi` 为 `862→1322→874 MiB`，前后差 12 MiB，未通过 2 MiB 门禁；同尺寸预热后立即取样仍出现该差异。
- **直接原因**：比较中使用了尚未稳定的管理工具采样。SDK 申请/释放量已精确相抵；保持同一内存状态后稳定采样得到 `874→1322→874`，两种查询均恢复。没有把显示差异记作已修复的驱动缺陷。
- **处理方法**：保留原失败数据 `pool-attempt1.log`、`pool-attempt2.*`、`pool-attempt3.*`；增加预热、至少 1.1 秒稳定观测和 SDK/SMI 双重匹配，未放宽 2 MiB 阈值。Trim 自身仍按 C++ 实际函数耗时统计。

- **报错现象**：给定静态估值约60996 MiB，与官方 BF16 唯一参数等量占位实测 60562 MiB 存在差异。
- **直接原因**：本机按官方结构得到的参数字节量与给定静态估值不是同一个数值；实际 SDK free 与板上余量也存在不同统计口径，内部原因未验证。
- **处理方法**：保留完整等参数静态块，单独记录额外 434 MiB 保留块以施加给定压力，明确不把它计为权重；用实际较小的 SDK 可用字节进行预检查，26 轮零 OOM，没有伪造真实权重已下载或已推理。

## **7. 下一步衔接**

- **已就绪的输出物**：线程安全动态池与完整统计、四阶段跨容量重置、同容量快路径、物理前置检查、宿主和 Python 透传、真实 E2B 与极限占位的 26 轮证据、统一验收入口。
- **下一步计划**：收到后续 Step 的具体要求后，先加载恢复脚本并核对本步提交。真实 31B 权重下载后的完整模型推理和内存峰值，需要另外实测；本步不以占位结果替代它。

---

# **工作日志：Step 5.1 — 16L / 27L 动态宽高比视觉编码器、二维 RoPE 与分块双向注意力**

## **1. 基本信息**

MACA 是本机GPU运行与编译软件开发套件（SDK），mxcc 是其中的设备代码编译器。BF16 是16位浮点格式，FP32 是32位浮点格式；ABI=1表示与定制PyTorch统一的C++二进制接口设置。Wavefront是硬件协同执行的线程组，本机每组64线程。BLAS是本步调用的矩阵乘法库接口，HF在下文指官方Transformers参考实现；Pybind11是暴露C++接口给Python的绑定库。

| 字段 | 内容 |
| ---- | -------------------------------------- |
| 所属阶段 | Phase 5（对应里程碑 M12–M13） |
| 执行状态 | 已完成；六项门禁全部 PASS。最终依据为 GPU 恢复后的 final-validation-v3.log 及本轮新生成报告。 |
| 运行环境 | x86_64 / MetaX C550，板上65536 MiB、SDK可见65120 MiB、Wavefront=64 / MACA 3.10.2.6 / mxcc 1.0.0（-x maca）/ Python 3.12.11 / PyTorch 2.10.0+metax3.10.2.6 / Transformers 5.24.1 / ABI=1 |
| 前置依赖 | Step 4.3（确认已满足，源码1322f65、目录回填f3548f1）；复用 Step 2.2 核函数、Step 4.2 分组 BLAS 和 Step 4.3 内存池。 |

## **2. 这一步干了什么（目标与结果摘要）**

- 逐项检查 Transformers 中已安装的官方视觉实现。Transformers 是本项目用作参考计算的 Python 模型库；四款配置各20项与 HF meta 实例一致，二维位置、RoPE、裁剪、池化、标准化和投影均完成真实张量断言。
- 实现可独立调用的 Gemma4VisionEncoder。该 C++ 类把 Patch 嵌入、16/27层编码、池化和文本空间投影全部放在 MetaX 设备执行，所有视觉权重及裁剪标量驻留 metax:0。
- 实现 B_q=512 的查询分块与逐头计算；B_q 表示一次处理的查询数量。最大10080 Patch 注意力总工作区实测 39,354,368 B（37.53125 MiB），包含显式8 MiB BLAS工作区，无 KV 展开、无独立概率缓冲。
- 真实16层权重完成23组合/22图，投影特征最小余弦 0.9999971994590972；27层确定性合成权重完成15组合，最小余弦 0.9999780351830290；物理64 GiB压力峰值 62791 MiB，零 BLOCKED、零 OOM。OOM 指设备内存分配失败。
- 若缺少本步，后续图像输入无法得到文本隐藏维度的视觉软 Token，独立装载/编码接口也不存在，将出现缺少 Gemma4VisionEncoder 接口或视觉权重形状不匹配。当前仍未实现后续多模态 Token 合并与端到端图文生成。

## **3. 具体怎么干的（按执行顺序逐项记录）**

### **3.1 官方公式、预处理及配置实查**

- **目的**：确认全部实际公式与轴序，避免将文本注意力规则或原需求中的错误 Patch 数量用于视觉实现。Patch 是图像预处理得到的固定16×16像素块；RoPE 是按坐标旋转注意力向量的计算。
- **执行命令**：以下为实际执行的读取命令；范围完整覆盖视觉层、池化、投影与图像特征入口。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  python3 - <<'PY'
  from pathlib import Path
  base=Path('/opt/conda/lib/python3.12/site-packages/transformers/models/gemma4')
  lines=(base/'modeling_gemma4.py').read_text().splitlines()
  for a,b in [(167,214),(575,700),(703,758),(836,1004),(2048,2140),(2250,2273)]:
      print('\n'.join(f'{i}: {lines[i-1]}' for i in range(a,b+1)))
  PY
  sed -n '270,340p' /opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/configuration_gemma4.py
  ```

- **涉及文件与改动说明**：修改 `csrc/models/gemma4/gemma4_config.hpp` 和 `.cpp`，新增结构化 `VisionConfig::from_json/to_json`，由 `vision_config` 生成 `vision_spec`；校验头数整除、head_dim能被4整除、激活、RoPE类型、eps、dropout及bias限制。
- **关键参数与决策依据**：`image_processing_gemma4.py:219–220` 明确 `max_patches=max_soft_tokens*pooling_kernel_size**2`；1120预算对应10080补齐 Patch。4480不能被9整除，官方池化抛 `Cannot pool ... k^2 times length ...`。按用户批准，完整编码及压力使用10080，另测4480注意力，不修改官方配置或预处理。

下表行号均属于上述 `modeling_gemma4.py`，源码路径已逐项写入 `formulas.json`。

| 官方源码行号 | 检查对象 | 确认的公式与数据类型 |
| --- | --- | --- |
| 167–193 | ClippableLinear | 输入 clamp → 无 bias linear → 输出 clamp；裁剪值是设备端标量，非权重裁剪 |
| 196–214 | RMSNorm | FP32 mean(x²)+eps，pow(-0.5)，有参时直接乘 learned weight，最后转回输入 dtype |
| 575–617 | Patch/位置表 | 2*(pixels-0.5) 后投影；表 [2,10240,H_vis] 的轴0=x、轴1=y；先 BF16 x+y，再 BF16 加 Patch 特征；Padding 位置嵌入置零 |
| 620–684 | 二维空间池化 | cell=x//3+(max_x//3)*(y//3)，固定1/9 FP32累加，先舍入 BF16，再 FP32 乘 sqrt(H_vis) |
| 687–700 | MLP | down(tanhGELU(gate(x))*up(x))，保持官方 BF16 运算边界 |
| 703–758；836–889 | 二维 RoPE | 单轴 D/2；inv_freq[j]=1/theta^(2j/(D/2))；先 x 子空间后 y；各自半切片配对，偏移 D/4；cos/sin 和乘法结果按 BF16 边界舍入 |
| 892–959 | 双向注意力 | Q/K 有参 RMSNorm，V 无参 RMSNorm；scaling=1.0；非因果有效 Patch 相互可见 |
| 962–1004 | 编码层 | 4个有参 RMSNorm、2次残差；并非2-Norm结构 |
| 2048–2113 | 视觉塔末端 | 池化→剔除 Padding cell→可选 FP32 (features-std_bias)*std_scale→BF16 |
| 2116–2140；2250–2273 | 投影/图像特征接口 | 无参 FP32 RMSNorm→BF16→无 bias embedding_projection；输出按图分割的视觉软 Token |

四款配置逐字段实测；meta 实例是只创建参数形状、不分配真实权重的官方模块。

| 字段 | E2B / E4B | 31B / 26B-A4B |
| --- | --- | --- |
| attention_bias | false | false |
| attention_dropout | 0.0 | 0.0 |
| default_output_length | 280 | 280 |
| global_head_dim | 64 | 72 |
| head_dim | 64 | 72 |
| hidden_activation | "gelu_pytorch_tanh" | "gelu_pytorch_tanh" |
| hidden_size | 768 | 1152 |
| initializer_range | 0.02 | 0.02 |
| intermediate_size | 3072 | 4304 |
| max_position_embeddings | 131072 | 131072 |
| num_attention_heads | 12 | 16 |
| num_hidden_layers | 16 | 27 |
| num_key_value_heads | 12 | 16 |
| patch_size | 16 | 16 |
| pooling_kernel_size | 3 | 3 |
| position_embedding_size | 10240 | 10240 |
| rms_norm_eps | 1e-06 | 1e-06 |
| rope_parameters | {"rope_theta": 100.0, "rope_type": "axial"} | {"rope_theta": 100.0, "rope_type": "axial"} |
| standardize | false | true |
| use_clipped_linears | true | false |

原始配置中的旧 `rope_type=default` 按HF行为归一为 `axial`；上表记录归一后的运行字段，不改写原模型配置文件。

Patch投影权重键为 `model.vision_tower.patch_embedder.input_proj.weight`，形状分别 `[768,768]` / `[1152,768]`；位置表键为同前缀的 `position_embedding_table`，形状 `[2,10240,768]` / `[2,10240,1152]`。最终投影键为 `model.embed_vision.embedding_projection.weight`，形状 `[H_text,H_vis]`。D=64时单轴宽32、配对偏移16；D=72时单轴宽36、偏移18；两者各4096坐标 RoPE 对比 `max_abs=0.0`。

### **3.2 设备核函数与视觉权重装载**

- **目的**：支持非2幂头维度、设备端标量裁剪与全掩码安全输出，保持权重及中间计算在GPU。
- **执行命令**：统一脚本真实执行下列公式和精度入口；拷贝监视器通过 LD_PRELOAD 加载，记录编码区间的内存复制与分配。LD_PRELOAD 是为本次进程提前加载监视动态库的环境变量。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  # 以下循环由 validate_step5_1.sh 实际执行。
  for mode in formulas real synthetic_reference synthetic pressure; do
    env LD_PRELOAD="$PWD/build/gemma4-step5.1/libvision_copy_guard.so${LD_PRELOAD:+:$LD_PRELOAD}" \
      python3 -u tests/gemma4/test_step5_1_vision_tower.py --mode "$mode" \
      > "build/gemma4-step5.1/$mode.log" 2>&1
  done
  ```

- **涉及文件与改动说明**：新增 `kernels/gemma4_vision_kernels.h` / `.maca`：像素缩放、位置查表、二维旋转、原地Softmax、BF16压缩与行整理、二维池化索引、FP32池化、标准化和显式RNE转换。RNE 是舍入到最近数、正好居中时取偶数的转换规则。修改 `gemma4_common_kernels.h/.maca`，增加默认关闭的视觉规约顺序参数，文本默认行为保持原路径。修改 `gemma4_weights.hpp/.cpp`、`python/infinilm/models/gemma4/loader.py`，新增 vision-only 权重清单及 `load_vision_model`；通过 `safe_open` 读取CPU BF16加载源，再以 `data_ptr()` 地址一次写入设备，不调用 `.numpy()`。CPU加载源不属于运行时CPU权重。
- **关键参数与决策依据**：Softmax 为256物理线程、显式共享内存规约；按已批准的官方逻辑组顺序，长行使用4/8个64项逻辑组，组内折半、组总和顺序累加；FP32寄存器、零独立概率缓冲，全屏蔽行返回0。真实权重为659张量、337089408 B，含448个形状 `[1]` 的裁剪标量；合成27层权重为356张量、1151487072 B，二者 `cpu_tensors=0`。

### **3.3 完整编码器、分块注意力与内存释放**

- **目的**：串联全部视觉层，并把高分图注意力工作区限制在150 MiB以下。
- **执行命令**：构建安装由验收入口调用，以下构建脚本本轮确已执行。`--no-deps` 阻止pip更换已有依赖，`--no-build-isolation` 使用当前定制环境构建。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/build_infinilm.sh
  # build_infinilm.sh 中实际执行的安装命令：
  python3 -m pip install -e . --no-build-isolation --no-deps --disable-pip-version-check
  ```

- **涉及文件与改动说明**：新增 `gemma4_vision_encoder.hpp/.cpp`、`gemma4_vision_bindings.cpp`；修改 `csrc/pybind11/bindings.cc` 注册独立类和公式测试接口；修改 `xmake.lua` 将视觉头文件纳入 `.maca` 依赖。动态激活、线性层FP32暂存及BLAS工作区均来自现有 `ReusableMemoryPool`。该内存池在调用结束后缓存空闲块，并由 `trim_memory()` 同步、销毁借用工作区的BLAS句柄、释放缓存，下次编码按需重建句柄。
- **关键参数与决策依据**：查询块512，逐头处理，`strideA=0`，`MCBLAS_COMPUTE_32F`，alpha/beta均为4字节float。线性层使用FP32输出后自定义设备RNE转换，输入裁剪区和FP32输出区不重叠；scratch按 `N*max(H,F,QD,KD,pixel_dim,textH)*6` 字节预留。D=72采用实际查询宽、单batch、FP32 QK/PV输出；D=64保留经对齐的SDK计算几何，小序列分Key保留完整Query宽度，PV补齐1024列并广播重复batch，只有第一份输出使用。后者增加计算量，不展开KV。保守同步仍存在，本步不宣称吞吐优化。

工作区上界为 `512*N*4 + max(512*N*2,Q*1024*D*2) + 8*1024**2` 字节；N=10080实测与审计一致：分数/辅助区30965760 B，加BLAS后39354368 B。RoPE频率常数以CPU FP32初始化并一次上传16/18个float，编码期间不回读图像激活。独立27层4480注意力对比余弦0.9999999944326412、最小逐Token余弦0.9999979042697076、max_abs=0.000244140625。

### **3.4 GPU恢复后复测、完整验收与历史回归**

- **目的**：排除异常GPU状态，使用当前源码重新生成全部验收证据，禁止复用此前成功报告替代最终结果。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  /opt/maca/mxgpu_llvm/bin/mxcc -x maca --offload-arch=xcore1002 -O2 -std=c++17 \
    -D_GLIBCXX_USE_CXX11_ABI=1 build/gemma4-step5.1/sdk_smoke.maca \
    -o build/gemma4-step5.1/restart-check-1140/sdk_smoke
  timeout 40s build/gemma4-step5.1/restart-check-1140/sdk_smoke
  timeout 90s python3 -u - <<'PY' > build/gemma4-step5.1/restart-check-1140/torch.log 2>&1
  import torch
  print('TORCH',torch.__version__,'ABI',int(torch._C._GLIBCXX_USE_CXX11_ABI),flush=True)
  for i in range(5):
      x=torch.ones(16,16,device='cuda',dtype=torch.bfloat16)
      y=x@x
      torch.cuda.synchronize()
      assert y.eq(16).all()
      print('TORCH_BASIC_PASS',i,y[0,0].item(),flush=True)
  print('ALL_BASIC_PASS',flush=True)
  PY
  env GEMMA4_SYNC_DEBUG=0 LD_PRELOAD="$PWD/build/gemma4-step5.1/libvision_copy_guard.so" \
    timeout 240s python3 -u build/gemma4-step5.1/check_repeat.py \
    > build/gemma4-step5.1/restart-check-1140/repeat-vision.log 2>&1
  bash scripts/gemma4/validate_step5_1.sh > build/gemma4-step5.1/final-validation-v3.log 2>&1
  ```

- **涉及文件与改动说明**：新增 `tests/gemma4/test_step5_1_vision_tower.py`、可执行 `scripts/gemma4/validate_step5_1.sh`。脚本重建扩展，执行公式、真实权重、独立HF合成参考、相同权重本地计算及物理压力，再调用 `validate_step4_3.sh` 递归运行全部历史步骤；报告修改时间必须不早于本轮基线，不能读取过期PASS。诊断文件保留在忽略的 `build/gemma4-step5.1/`。
- **关键参数与决策依据**：SDK最小测试返回 `mcMalloc=0`、`launch=0`、`synchronize=0`、`copy=0 value=7`；独立PyTorch 16×16 BF16矩阵乘5次均得16.0，ABI=1。V01–V04连续4轮，本地及HF各自重复差异均0。合成参考与本地分进程，权重SHA256同为 `46f425f5a65389ed8a165986eb95cf082e7e01221cf2ee9dcdb14b5d116a8acd`；固定seed=20261229、linear std=0.02、Q/K norm gain=D^(-1/4)、残差分支norm gain=(2*depth)^(-1/2)，使用非零随机BF16权重，不能代表31B预训练精度。

### **3.5 日志、产物检查与GitHub交付**

- **目的**：保留完整结果与已批准差异，按单文件追加规范上传可审阅源码。
- **执行命令**：以下命令在验收后实际执行；对应源码提交由单独的目录回填提交记录，避免提交哈希自引用。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git diff --check
  git submodule foreach --recursive 'test -z "$(git status --porcelain)"'
  git -C third_party/InfiniCore status --porcelain
  git status --short
  git add -- csrc/models/gemma4 csrc/pybind11/bindings.cc \
    python/infinilm/models/gemma4/loader.py xmake.lua \
    tests/gemma4/test_step5_1_vision_tower.py scripts/gemma4/validate_step5_1.sh worklogs/WORKLOG.md
  git diff --cached --name-only
  git commit -m "feat(gemma4): add validated MetaX vision encoder"
  git push origin feat/gemma4-metax
  git rev-parse HEAD
  git ls-remote origin refs/heads/feat/gemma4-metax
  ```

- **涉及文件与改动说明**：只向 `worklogs/WORKLOG.md` 追加本节并更新顶部目录；现有 `.gitignore` 已放行验收脚本及工作日志，无需额外修改。暂存清单检查排除build、artifacts、动态库、模型权重及凭据。
- **关键参数与决策依据**：目标分支固定 `feat/gemma4-metax`；提交后本地HEAD必须与远端分支相等；递归子模块工作区必须为空。

实际源码提交为 `5bd67363a113d948ab9039bccec87a71ceec208f`，输出 `17 files changed, 1606 insertions(+), 17 deletions(-)`；首次推送输出 `f3548f1..5bd6736 feat/gemma4-metax -> feat/gemma4-metax`，本地/远端均为上述完整哈希。随后仅回填总览表并执行：

```bash
cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
git add -- worklogs/WORKLOG.md
git commit -m "docs(worklog): record Step 5.1 source commit"
git push origin feat/gemma4-metax
git status --porcelain
git rev-parse HEAD
git ls-remote origin refs/heads/feat/gemma4-metax
```

## **4. 文件变更清单**

| 文件路径 | 操作类型（新建/修改/删除） | 作用说明 |
| ----- | -------------- | ---- |
| `csrc/models/gemma4/gemma4_config.hpp` | 修改 | 声明VisionConfig结构 |
| `csrc/models/gemma4/gemma4_config.cpp` | 修改 | 配置解析校验与vision_spec输出 |
| `csrc/models/gemma4/gemma4_weights.hpp` | 修改 | 声明独立视觉权重清单构造参数 |
| `csrc/models/gemma4/gemma4_weights.cpp` | 修改 | 视觉形状清单、设备分配与标量[1]约定 |
| `csrc/models/gemma4/kernels/gemma4_common_kernels.h` | 修改 | 声明默认关闭的视觉RMS规约参数 |
| `csrc/models/gemma4/kernels/gemma4_common_kernels.maca` | 修改 | 视觉RMS规约实现，保持文本默认计算 |
| `csrc/models/gemma4/kernels/gemma4_vision_kernels.h` | 新建 | 声明视觉设备核函数接口 |
| `csrc/models/gemma4/kernels/gemma4_vision_kernels.maca` | 新建 | 位置、RoPE、原地Softmax、池化、标准化与RNE转换 |
| `csrc/models/gemma4/gemma4_vision_encoder.hpp` | 新建 | 声明编码、审计、trim和注意力测试接口 |
| `csrc/models/gemma4/gemma4_vision_encoder.cpp` | 新建 | 完整设备视觉编码、分块BLAS和内存池管理 |
| `csrc/models/gemma4/gemma4_vision_bindings.cpp` | 新建 | 独立视觉类及公式测试Python接口 |
| `csrc/pybind11/bindings.cc` | 修改 | 注册视觉接口 |
| `python/infinilm/models/gemma4/loader.py` | 修改 | safe_open/data_ptr独立视觉装载与驻留审计 |
| `xmake.lua` | 修改 | 视觉核函数头文件构建依赖 |
| `tests/gemma4/test_step5_1_vision_tower.py` | 新建 | 官方公式、真实/合成精度、4480注意力及物理显存测试 |
| `scripts/gemma4/validate_step5_1.sh` | 新建 | 六项定量门禁和历史回归统一入口，权限755 |
| `worklogs/WORKLOG.md` | 修改 | 追加本步七节记录并更新目录 |

## **5. 验收测试与定量门禁核对**

- **验证命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/validate_step5_1.sh > build/gemma4-step5.1/final-validation-v3.log 2>&1
  cat build/gemma4-step5.1/acceptance.json
  mx-smi
  ```

- **门禁核对表**：

| 序号 | 验收项 | 目标标准 | 实测结果（附关键原始输出） | 结论 |
| -- | --- | ---- | ------------- | ----------- |
| 1 | 官方公式与四配置 | 每款字段100%一致，位置/RoPE/裁剪/池化/标准化/投影断言通过 | 4×20字段一致；D64/D72各4096坐标max_abs=0；有参/无参RMSNorm D64/72/768/1152均max_abs=0；STEP_5_1_FORMULAS_PASS | PASS |
| 2 | 真实16层视觉精度 | 全部图像cos_sim>0.9999，无NaN/Inf，权重设备驻留且编码零D2H | 23组合/22图，最小0.9999971994590972；659张量/448裁剪标量，cpu_tensors=0；编码D2H=0；Golden cos=1.0、max_abs=0.0 | PASS |
| 3 | 27层D72精度与64GiB压力 | 合成全用例cos>0.9999；4480注意力；10080完整编码工作区<150MiB、整卡<65260MiB、零OOM/BLOCKED | 15组合最小0.9999780351830290；4480注意力cos=0.9999999944326412；工作区37.53125MiB；峰值62791MiB；blocked=0、oom=0 | PASS |
| 4 | 静态约束和受检发射 | CPU引用/模型名硬编码均0，全部发射受检 | 模型目录匹配0；发射36/36，其中新增视觉文件11/11 | PASS |
| 5 | 全历史与子模块 | Step1.1至4.3全部真实重跑PASS，递归子模块干净 | STEP_4_3_ALL_6_GATES_PASS；历史报告时间均在本轮之后；递归status为空 | PASS |
| 6 | 显存归零 | 860MiB±2，压力trim回到静态+KV基线±2MiB | 启动860MiB，全部退出860MiB；压力61963→61963MiB；SDK free 2626531328→2626531328 B | PASS |

最终统一入口打印 `STEP_5_1_ALL_6_GATES_PASS`。历史链包含Step1.2两次各47组官方参考生成及重复性验证；不是只检查已有报告标记。

真实16层完整结果如下。cos_sim按每个完整特征矩阵展平计算，表内保留12位小数，原始精度及逐Token最小值保留在JSON报告；max_abs分别属于投影输出和投影前视觉塔输出，二者数值范围不同。全部真实图像投影的逐Token最小余弦为0.9999901286435326；合成组对应值为0.9999673075069390，也均超过0.9999。

| 用例 / 图像 / 预算 | 有效/补齐 Patch | 软 Token | 投影 cos_sim | 投影 max_abs | 视觉塔 cos_sim | 视觉塔 max_abs |
| --- | --- | --- | --- | --- | --- | --- |
| V01 / V01 / 70 | 576/630 | 64 | 0.999997325108 | 0.015625 | 0.999999597327 | 128.0 |
| V02 / V02 / 70 | 567/630 | 63 | 0.999997481922 | 0.015625 | 0.999999250924 | 256.0 |
| V03 / V03 / 140 | 1089/1260 | 121 | 0.999997411418 | 0.015625 | 0.999999433461 | 256.0 |
| V04 / V04 / 140 | 1170/1260 | 130 | 0.999997722156 | 0.03125 | 0.999999749778 | 32.0 |
| V05 / V05 / 280 | 2304/2520 | 256 | 0.999997199459 | 0.0234375 | 0.999999050549 | 256.0 |
| V06 / V06 / 280 | 2394/2520 | 266 | 0.999997625790 | 0.03125 | 0.999999475384 | 256.0 |
| V07 / V07 / 560 | 4761/5040 | 529 | 0.999997430082 | 0.03125 | 0.999999363372 | 256.0 |
| V08 / V08 / 560 | 4860/5040 | 540 | 0.999997551741 | 0.03125 | 0.999999479844 | 256.0 |
| V09 / V09 / 1120 | 9801/10080 | 1089 | 0.999997577416 | 0.03125 | 0.999999481677 | 256.0 |
| V10 / V10 / 1120 | 9576/10080 | 1064 | 0.999997515412 | 0.03125 | 0.999999447508 | 256.0 |
| V11 / V11 / 1120 | 9504/10080 | 1056 | 0.999997695671 | 0.03125 | 0.999999582905 | 256.0 |
| V12 / V12 / 1120 | 9072/10080 | 1008 | 0.999997558812 | 0.03125 | 0.999999496358 | 256.0 |
| V13 / V13 / 1120 | 9882/10080 | 1098 | 0.999997621334 | 0.03125 | 0.999999532145 | 256.0 |
| V14 / V14 / 1120 | 9882/10080 | 1098 | 0.999997605519 | 0.03125 | 0.999999564994 | 128.0 |
| V15 / V15 / 1120 | 9801/10080 | 1089 | 0.999997730846 | 0.03125 | 0.999999559953 | 256.0 |
| V16 / V16 / 1120 | 9801/10080 | 1089 | 0.999997622503 | 0.03125 | 0.999999439283 | 256.0 |
| V17 / V17 / 1120 | 9801/10080 | 1089 | 0.999997721660 | 0.03125 | 0.999999603288 | 128.0 |
| V18 / V18 / 1120 | 9801/10080 | 1089 | 0.999997601988 | 0.03125 | 0.999999427224 | 256.0 |
| V19 / V19 / 280 | 2304/2520 | 256 | 0.999997238958 | 0.03125 | 0.999999285639 | 256.0 |
| V19 / V20 / 280 | 2304/2520 | 256 | 0.999997605600 | 0.03125 | 0.999999486182 | 256.0 |
| V21 / V01 / 280 | 2304/2520 | 256 | 0.999997282967 | 0.03125 | 0.999999407756 | 256.0 |
| V21 / V21 / 280 | 2304/2520 | 256 | 0.999997602520 | 0.03125 | 0.999999629719 | 128.0 |
| V21 / V22 / 280 | 2304/2520 | 256 | 0.999997485120 | 0.03125 | 0.999999304698 | 256.0 |

27层完整合成结果如下，覆盖方图、横图、竖图和五档预算；未下载31B预训练权重，不声称通过27层预训练权重验收。

| 用例 / 预算 | 补齐 Patch | 软 Token | 投影 cos_sim | 投影 max_abs | 视觉塔 cos_sim | 视觉塔 max_abs |
| --- | --- | --- | --- | --- | --- | --- |
| V01 / 70 | 630 | 64 | 0.999978035183 | 0.0234375 | 0.999982637029 | 1.0 |
| V01 / 140 | 1260 | 121 | 0.999979077922 | 0.0234375 | 0.999983628256 | 1.25 |
| V01 / 280 | 2520 | 256 | 0.999980018580 | 0.0234375 | 0.999984352927 | 1.5 |
| V01 / 560 | 5040 | 529 | 0.999980250577 | 0.0234375 | 0.999984562252 | 1.5 |
| V01 / 1120 | 10080 | 1089 | 0.999980792100 | 0.03125 | 0.999984966338 | 1.5 |
| V02 / 70 | 630 | 63 | 0.999979826168 | 0.0234375 | 0.999983904605 | 1.25 |
| V02 / 140 | 1260 | 130 | 0.999980083557 | 0.0234375 | 0.999984013799 | 1.5 |
| V02 / 280 | 2520 | 266 | 0.999980853073 | 0.0234375 | 0.999984886342 | 1.5 |
| V02 / 560 | 5040 | 540 | 0.999981352238 | 0.0234375 | 0.999985227663 | 1.5 |
| V02 / 1120 | 10080 | 1064 | 0.999981601641 | 0.0234375 | 0.999985507031 | 1.5 |
| V14 / 70 | 630 | 60 | 0.999979811979 | 0.0234375 | 0.999983630913 | 1.5 |
| V14 / 140 | 1260 | 126 | 0.999980652144 | 0.021484375 | 0.999984543070 | 1.0 |
| V14 / 280 | 2520 | 270 | 0.999981070251 | 0.0234375 | 0.999985012789 | 1.5 |
| V14 / 560 | 5040 | 516 | 0.999981503492 | 0.0234375 | 0.999985330759 | 1.5 |
| V14 / 1120 | 10080 | 1098 | 0.999981882491 | 0.0234375 | 0.999985709503 | 1.5 |

物理压力：最大10080补齐Patch、9801有效Patch（99×99），27层、D72、KV cap=2048。静态等效payload=62546173024 B，其中扣除已驻留视觉权重1151487072 B，实际占位61394685952 B，额外guard=11MiB；静态占用60997MiB，静态+KV基线61963MiB，0.2秒采样峰值62791MiB，trim后61963MiB。最大形状预热回收读数为2400, 2400MiB；使用相同形状稳定预热后对比SMI和SDK可用字节，避免把首次加载SDK内核的常驻开销误判成泄漏。

## **6. 遇到的问题与解决记录**

- **报错现象**：原需求4480 Patch完整编码不满足官方3×3池化约束；官方检查要求 `k_squared * length == input_seq_len`。
  **直接原因**：4480不能被9整除，且1120软Token实际预处理为10080补齐Patch。
  **处理方法**：用户批准按10080完整编码/物理压力验收，4480保留为独立注意力路径；两类最终均通过。
- **报错现象**：严格整块Softmax折半的早期V03余弦约0.9998494，另一通用512面板方案约0.9998196691，均低于0.9999。
  **直接原因**：FP32规约顺序与当前MACA PyTorch二进制不一致，另有SDK对BLAS查询/batch几何采用不同BF16累加舍入边界。
  **处理方法**：按用户批准使用64项逻辑组的组内共享内存折半与有序组间求和；保留D64已对齐的BLAS几何，D72独立FP32输出转换。最终真实16层最小余弦0.9999971994590972。
- **报错现象**：参考模型初期自动使用SDPA，且整体 `.to(BF16)` 把RoPE inv_freq转为BF16。
  **直接原因**：测试初始化与用户指定的eager BF16模型参考条件不一致。SDPA 是另一种融合注意力执行入口；inv_freq 是RoPE频率表。
  **处理方法**：显式eager，按官方频率构造函数恢复FP32频率缓冲；官方forward公式未修改；D64/D72各4096坐标逐元素完全一致。
- **报错现象**：未做方差控制的随机27层权重曾测得余弦0.9328649672。
  **直接原因**：scaling=1的深层未训练随机网络对BF16差异持续放大，不能作为合理的稳定精度参考。
  **处理方法**：明确固定种子及非零方差控制参数，HF/本地相同权重SHA256逐字节一致；独立进程参考，最终15组均通过。不把该结论扩展到尚未下载的27层预训练权重。
- **报错现象**：反复出现 `Memory exception on virtual address 0x0`、`mcruntime api will be disabled`；最终验收v2还曾在V04得到0.9998378281678494、max_abs=0.1328125。同二进制重测又得到0.9999977221556726。
  **直接原因**：未获得SDK内部源码，无法确认空地址异常的内部根因。同步、句柄销毁顺序、8/64MiB工作区和独立原始SDK输入均不能单独证明修复。随后独立PyTorch及最小SDK程序也失败，说明当时GPU运行状态已异常，不能把全部失败归因于视觉算子。
  **处理方法**：保留全部失败日志；线性层采用FP32输出和自定义设备RNE转换，保留保守依赖同步；`trim_memory`先销毁BLAS句柄再释放其工作区。用户在平台重启GPU后，SDK小核函数、PyTorch5轮、视觉4轮和本轮完整六门禁全部通过；不宣称已证明SDK内部故障机制。
- **报错现象**：异常GPU状态下 `DMAQueue create failed`、`resource limits is null`、`cudaErrorIllegalInstruction`；容器内复位返回 `Sysfs write error: Read-only file system`。
  **直接原因**：容器/sys只读，不能执行宿主机PCI复位；驱动日志dmesg权限不足。临时EAGER模块诊断又出现xcore1002二进制缺失，未采纳该环境设置。
  **处理方法**：源码/日志已在/data及本机双份保存；用户完成平台侧恢复，2026-12-30 11:40 UTC重新编译SDK smoke，退出码0，随后才运行本轮完整验收。未更换SDK、驱动或定制PyTorch。
- **报错现象**：`mcblasSetWorkspace(handle,nullptr,0)` 返回状态7；首次最大形状测试结束后曾比未预热基线高约199MiB。
  **直接原因**：SDK不接受该空工作区重置方式；首次内核/BLAS加载开销与未预热基线不可直接比较。
  **处理方法**：销毁句柄后再trim，按最大形状至少2次稳定预热，SMI和SDK字节双重核验。最终压力回收差0MiB。
- **报错现象**：本次独立PyTorch烟测命令首次有一处括号语法错误，未运行GPU。
  **直接原因**：临时验证命令的print括号多写一处。
  **处理方法**：立即修正，随后5轮实际计算全部通过；不将语法错误计为GPU故障。

## **7. 下一步衔接**

- **已就绪的输出物**：`Gemma4VisionEncoder`、`load_vision_model`、设备端二维RoPE/池化/标准化核函数、编码/独立注意力/内存审计/trim接口、统一六门禁脚本；真实16层视觉输出为BF16设备张量 `[N_soft_tokens,1536]`，27层测试按实际文本hidden_size投影。全部报告保留在 `build/gemma4-step5.1/`，工作日志持续保存在本文件。
- **下一步计划**：Step 5.2先核实用户给定的后续任务及官方多模态Token插入契约，再连接视觉软Token与现有文本Prefill；运行前加载恢复脚本，先确认GPU基础计算正常。HPCC/Mars因没有SDK而未执行实机验证；27层预训练权重精度未执行；本步同步/重复PV计算开销尚未做吞吐优化。

---

# **工作日志：Step 5.2 — 12L Macaron Conformer 音频塔、HTK 前端与双重拒绝门禁**

## **1. 基本信息**

| 字段 | 内容 |
| ---- | -------------------------------------- |
| 所属阶段 | Phase 5（对应里程碑 M12–M13） |
| 执行状态 | 已完成；六项门禁全部 PASS，实际运行完整历史回归链 |
| 运行环境 | x86_64 / MetaX C550，板载 65536 MiB、SDK 可见 65120 MiB、Wavefront=64 / MACA 3.10.2.6 / Python 3.12.11 / mxcc 1.0.0，-x maca / PyTorch 2.10.0+metax3.10.2.6 / Transformers 5.24.1 / ABI=1 |
| 前置依赖 | Step 5.1（确认已满足；源码 5bd6736、目录回填 014a606），以及 Step 2.2 公共算子、Step 4.3 复用池、Step 1.2 离线评测资产 |

MACA 是沐曦 GPU 开发工具包，mxcc 是其中的 GPU 编译器，PyTorch 是本机张量运行库，Transformers 是官方参考模型所在的 Python 包。`mx-smi` 是显示沐曦设备状态和显存的命令行程序。实机执行日期为 2026-12-31 UTC。仓库为 `/data/InfiniLM`，分支为 `feat/gemma4-metax`，安装前缀为 `/data/.infini`，Python 环境为 `/data/.venvs/gemma4`。ABI 是编译产物之间的二进制接口约定；本步保持 `_GLIBCXX_USE_CXX11_ABI=1`。没有升级、替换或重新安装定制 PyTorch。HPCC/Mars 是另一套 GPU 开发工具链；当前机器没有该 SDK，本步未执行该栈验证。

## **2. 这一步干了什么（目标与结果摘要）**

- 实查 Transformers 官方音频源码和四款真实配置，按用户确认采用 320 点帧长、12×24 注意力上下文、13 项相对位置及逐帧过去窗口。
- 新增独立 HTK Log-Mel 前端。HTK 是此处将频率换算到梅尔刻度的公式约定；14 组边界用例与官方前端、既有 Golden 数据逐元素相同，最大绝对误差均为 0。
- 新增完整 12 层 Conformer 音频编码器。Conformer 是由前馈层、相对位置注意力和因果卷积组成的音频网络；真实权重和裁剪标量全部驻留 MetaX 设备，30 秒输入输出 750 个音频软 Token。
- 新增 Python 与 C++ 独立拒绝路径，真实 31B、26B-A4B 配置共 20 项受控异常检查通过；新增统一验收脚本并运行历史回归。
- 新增调用计数和 Prefill 缓存。Prefill 是请求首次处理输入的阶段，Decode 是后续逐步生成阶段；本步执行 8 步缓存复用模拟，未实现完整音频与文本嵌入合并生成。若不实现本步，后续音频 Prefill 首次调用原来不存在的 `Gemma4AudioEncoder` 会因缺少接口报 AttributeError，音频输入也无法得到设备端特征；无音频塔模型缺少明确的 `[Gemma4Audio]` 拒绝路径。

## **3. 具体怎么干的（按执行顺序逐项记录）**

### **3.1 恢复环境和基础冒烟**

- **目的**：确认 GPU、编译接口及既有定制 Python 环境可用。
- **执行命令**：下文远端命令均先执行同一恢复入口；验收脚本内部也会加载该脚本。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  mx-smi
  bash scripts/gemma4/validate_step5_2.sh > build/gemma4-step5.2/final-validation.log 2>&1
  ```

- **涉及文件与改动说明**：复用 `scripts/gemma4/env_setup.sh`，未修改；新入口先执行 BF16 矩阵乘法冒烟，再构建和测试。BF16 是 16 位浮点数据格式；FP32 是 32 位浮点格式。
- **关键参数与决策依据**：`GEMMA4_SYNC_DEBUG=0`，所有显式 kernel 发射仍执行受检错误宏。原始输出 `GPU_BASIC_SMOKE_PASS 2.10.0+metax3.10.2.6 ABI=1 value= 16.0`；启动显存 `860 MiB`。

### **3.2 核对官方公式和四模型音频配置**

- **目的**：用实际源码、配置和张量确认计算规则，避免沿用任务描述中与当前版本不符的数值。
- **执行命令**：

  ```bash
  sed -n '217,570p' /opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py
  sed -n '1940,2045p' /opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py
  sed -n '135,166p' /opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/feature_extraction_gemma4.py
  python3 -u tests/gemma4/test_step5_2_audio_conformer.py --mode formulas
  ```

- **涉及文件与改动说明**：RMSNorm 是按输入平方均值进行归一化的算子。`gemma4_config.hpp/.cpp` 增加结构化 `AudioConfig`；`audio_spec` 是导出的音频执行参数字典。四款配置逐项比较官方实例，E2B/E4B 各 17 项执行参数、全部 29 项原始序列化字段一致，31B/26B-A4B 的 `audio_config` 均为 `null`，`has_audio_tower=false`。名称只出现在测试和数据路径，C++ 模型目录没有按模型名分支。
- **关键参数与决策依据**：下表行号均属于本机 Transformers 5.24.1 安装文件。LayerNorm 是减去特征均值后按方差归一化的算子；GLU 将特征分成两半，前一半乘以后一半的 sigmoid；SiLU 是 `x*sigmoid(x)` 激活算子；Softmax 将一行打分归一化为概率。

| 公式/行为 | 官方文件与行号 | 实查结果及本步实现 |
| --- | --- | --- |
| 裁剪线性层 | `modeling_gemma4.py:167–193` | 输入裁剪→无偏置 Linear→输出裁剪；每层 10 个线性层各含 4 个设备裁剪标量 |
| RMSNorm | `modeling_gemma4.py:196–214` | FP32 的平方均值加 epsilon 后取 -0.5 次幂，再乘输入和可选权重，最后 BF16 写回 |
| 相对位置 | `modeling_gemma4.py:217–244` | `inv[i]=exp(-i*log(10000)/511)`；12 至 0 的位置值，共 13 项，前半 sin、后半 cos |
| Q/K 缩放与 FP32 注意力 | `modeling_gemma4.py:247–350` | D=128；Q 乘 `D^(-0.5)/log(2)` 和 `softplus(per_dim_scale)`；K 乘 `log(1+e)/log(2)`；Q/K/V/R 打分用 FP32 |
| 相对位移和 Soft-Cap | `modeling_gemma4.py:294–343` | 分块 AC+BD；移位索引为 `j-local_q`；`tanh(score/50)*50`，无效分数 -1e9，Softmax 为 FP32 |
| 2 层下采样 | `modeling_gemma4.py:353–408` | 3×3、stride=2、对称 pad=1、无偏置 Conv2D，通道 LayerNorm + ReLU；有效长度逐层 ceil(L/2)，输入投影无偏置 |
| Macaron 前馈 | `modeling_gemma4.py:411–443` | 裁剪→RMSNorm→Linear→SiLU→Linear→裁剪→RMSNorm→乘 0.5→加残差；前后各一组 |
| 因果深度卷积 | `modeling_gemma4.py:447–518` | GLU→左补 4 零的 depthwise K=5→裁剪→RMSNorm→SiLU→Linear→加残差 |
| 层顺序 | `modeling_gemma4.py:521–569` | FFN1→注意力与残差→LConv→FFN2→层尾 RMSNorm；有效帧尾部在本步设备路径中显式刷零 |
| 实际可见窗口 | `modeling_gemma4.py:1940–1953,2014–2044` | `0 <= q-k < 12`，无未来帧；第 11 帧见 0–11，第 12 帧见 1–12 |
| 音频输出投影 | `modeling_gemma4.py:1956–2045,2116–2140,2512–2534` | audio_tower.output_proj 含偏置→无权重 RMSNorm→embed_audio 无偏置投影到文本 H=1536；没有额外乘 sqrt(H) |
| 前端 | `feature_extraction_gemma4.py:95–224` | 16 kHz、frame=320、hop=160、FFT=512、周期 Hann 窗、幅度频谱、128 个 HTK 三角滤波器、`log(mel+0.001)` |
| HTK 频率换算 | `transformers/audio_utils.py:580,616,770` | `2595*log10(1+f/700)` 及其逆变换；滤波器不做面积归一化 |

E2B 与 E4B 的全部原始音频配置相同，实际内容如下；两个大模型的该字段均为 `null`：

```json
{
  "_name_or_path": "",
  "architectures": null,
  "attention_chunk_size": 12,
  "attention_context_left": 13,
  "attention_context_right": 0,
  "attention_invalid_logits_value": -1000000000.0,
  "attention_logit_cap": 50.0,
  "chunk_size_feed_forward": 0,
  "conv_kernel_size": 5,
  "dtype": "bfloat16",
  "gradient_clipping": 10000000000.0,
  "hidden_act": "silu",
  "hidden_size": 1024,
  "id2label": {
    "0": "LABEL_0",
    "1": "LABEL_1"
  },
  "initializer_range": 0.02,
  "is_encoder_decoder": false,
  "label2id": {
    "LABEL_0": 0,
    "LABEL_1": 1
  },
  "model_type": "gemma4_audio",
  "num_attention_heads": 8,
  "num_hidden_layers": 12,
  "output_attentions": false,
  "output_hidden_states": false,
  "output_proj_dims": 1536,
  "problem_type": null,
  "residual_weight": 0.5,
  "return_dict": true,
  "rms_norm_eps": 1e-06,
  "subsampling_conv_channels": [
    128,
    32
  ],
  "use_clipped_linears": true
}
```

用户已明确确认的三项差异：帧长采用官方 320 而非原描述 400；上下文采用 12×24、13 项位置表，而非 12×25、36 项；窗口采用官方逐帧过去可见性，而非块内双向。未修改 Golden 权重或放宽精度阈值。正式精度门禁比较每个完整特征矩阵的余弦；逐 Token 最小余弦另行记录，不混用两种指标。

### **3.3 实现独立前端并核对 14 组边界**

- **目的**：提供无 Transformers 运行依赖的确定性前端，准确处理短输入和 Padding。
- **执行命令**：

  ```bash
  python3 -u tests/gemma4/test_step5_2_audio_conformer.py --mode frontend
  ```

- **涉及文件与改动说明**：`audio_frontend.py` 使用 NumPy 计算周期 Hann 窗、FFT、幅度谱、HTK 滤波器和自然对数，输出 float32 特征与布尔掩码。只有测试调用官方处理器作为参考。
- **关键参数与决策依据**：波形左补 160 零，以 321 点窗口、160 点步幅展开，再取前 320 点分析。无末尾补齐时 `frames=max(0,floor((N-161)/160)+1)`；有效掩码检查窗口末端早于真实波形结束。滤波器和频谱中间结果保留与官方 NumPy 路径相同的精度，最后转 float32。全零静音使用 `+0.001` 防止 log(0)。周期窗的精确公式为 `w[n]=0.5-0.5*cos(2*pi*n/320)`，`n=0..319`。梅尔边界取 `m[i]=linspace(0,2595*log10(1+8000/700),130)`，再换算 `h[i]=700*(10**(m[i]/2595)-1)`；FFT 频率为 `b[k]=k*16000/512`。第 j 个三角滤波器为 `max(0,min((b[k]-h[j])/(h[j+1]-h[j]),(h[j+2]-b[k])/(h[j+2]-h[j+1])))`，`j=0..127`；先对幅度谱加权求和，再计算自然对数，未使用功率谱或面积归一化。

| 用例 | 采样点数 | 实际帧数 | 有效帧数 | 对官方及 Golden 的 max_abs | 结论 |
| --- | --- | --- | --- | --- | --- |
| A_FE_01 | 160 | 0 | 0 | 0.0 | PASS |
| A_FE_02 | 399 | 2 | 2 | 0.0 | PASS |
| A_FE_03 | 400 | 2 | 2 | 0.0 | PASS |
| A_FE_04 | 401 | 2 | 2 | 0.0 | PASS |
| A_FE_05 | 559 | 3 | 3 | 0.0 | PASS |
| A_FE_06 | 560 | 3 | 3 | 0.0 | PASS |
| A_FE_07 | 561 | 3 | 3 | 0.0 | PASS |
| A_FE_08 | 1599 | 9 | 9 | 0.0 | PASS |
| A_FE_09 | 1600 | 9 | 9 | 0.0 | PASS |
| A_FE_10 | 1601 | 10 | 10 | 0.0 | PASS |
| A_FE_11 | 16000 | 99 | 99 | 0.0 | PASS |
| A_FE_12 | 16000 | 99 | 99 | 0.0 | PASS |
| A_FE_13 | 16000 | 99 | 99 | 0.0 | PASS |
| A_FE_14 | 32000 | 199 | 199 | 0.0 | PASS |

`max_abs` 是所有对应元素的最大绝对差。14/14 的特征和掩码均逐元素一致。

### **3.4 实现设备端音频塔、数值对齐和资源清理**

- **目的**：将真实音频权重串联为 MetaX 设备编码路径，并解决 BF16 舍入和归约顺序造成的层间误差。
- **执行命令**：

  ```bash
  bash scripts/gemma4/build_infinilm.sh
  python3 -u build/gemma4-step5.2/probe_case4_k_layout.py > build/gemma4-step5.2/case4-k-layout.log 2>&1
  python3 -u build/gemma4-step5.2/check_norm.py > build/gemma4-step5.2/norm-random.log 2>&1
  python3 -u build/gemma4-step5.2/test_long_workspace_sizes.py > build/gemma4-step5.2/long-workspace-sizes.log 2>&1
  python3 -u build/gemma4-step5.2/check_conv_rms.py > build/gemma4-step5.2/conv-rms-random.log 2>&1
  python3 -u build/gemma4-step5.2/probe_long_lconv.py > build/gemma4-step5.2/probe-long-conv-rms.log 2>&1
  ```

- **涉及文件与改动说明**：`gemma4_audio_encoder.*` 使用 mcDNN（MACA 的卷积运算库）运行两层 BF16 Conv2D、FP32 累加，并串联 12 层 Conformer。`gemma4_audio_kernels.*` 实现布局、Norm、激活、位置、掩码、卷积、注意力和 Token 校验核函数；`gemma4_audio_bindings.cpp` 暴露正式接口及公式测试入口。临时逐层张量探针已从正式音频编码器中删除。
- **关键参数与决策依据**：线程块通常为 256，显式共享内存归约不依赖 Wavefront-32；FP32 QK、QR、PV 由 mcBLAS（MACA 矩阵计算库）执行，BF16 Linear 显式 `MCBLAS_COMPUTE_32F`、alpha/beta 为 float。K 物理布局采用 `[head,block,D,context]`；LConv 最后线性层使用列输入 TT GEMM。设备位置频率按实际官方 BF16 缓冲和角度舍入处理，未错误保留为全 FP32。

所有应用分配的动态激活及 mcDNN 工作区进入 `ReusableMemoryPool`，这是 Step 4.3 已建立的设备缓冲复用对象。MACA 3.10.2.6 的 `mcblasSetWorkspace` 会改变 TT GEMM 的舍入顺序；独立测试从 256 B 到 256 MiB 和多个算法编号均复现。故 mcBLAS 内部工作区由 SDK 句柄管理，`trim_memory()` 销毁句柄后清理应用复用池；未将 SDK 内部分配伪称为池内分配。静态权重和位置常量保留，动态资源清理由 SMI 显存和 SDK 可用字节双重检查。

正式公式测试的原始报告：

```json
{
  "strided_conv_rms_max_abs": 0.0,
  "strided_conv_rms_lengths": [
    50,
    63,
    75,
    100,
    750
  ],
  "layernorm_relu_max_abs": 0.0,
  "layernorm_test_rows": 100000,
  "layernorm_repeats": 3,
  "silu_max_abs": 0.0,
  "glu_max_abs": 0.0,
  "causal_depthwise_max_abs": 0.0,
  "padding_poison_max_abs": 0.0,
  "dynamic_relative_softcap_mask_softmax_max_abs": 0.0
}
```

### **3.5 加载真实权重并核对全模型总账**

- **目的**：保证编码器使用完整官方 BF16 音频权重，且原始 checkpoint 中没有未解释张量。
- **执行命令**：

  ```bash
  python3 -u tests/gemma4/test_step5_2_audio_conformer.py --mode reference
  env GEMMA4_SYNC_DEBUG=0 LD_PRELOAD="$PWD/build/gemma4-step5.2/libaudio_copy_guard.so" python3 -u tests/gemma4/test_step5_2_audio_conformer.py --mode real
  ```

- **涉及文件与改动说明**：`gemma4_weights.hpp/.cpp` 建立音频形状；`loader.py` 的 `load_audio_model` 使用 safetensors 的 `safe_open` 读取权重，随后通过张量 `data_ptr()` 直接上传，不经过 `.numpy()`。safetensors 是保存张量名称、形状和连续数据的文件格式。
- **关键参数与决策依据**：音频 752 项、设备权重 `614368768 B`，480 个原始零维裁剪标量规范化为 `[1]`；`cpu_tensors=0`。位置频率常量另占 `2048 B`。本镜像的定制 PyTorch 通过 `cuda` 命名空间访问沐曦设备；实际硬件为 MetaX C550。官方参考使用完整 `from_pretrained` 模型、eager BF16，并与既有 Golden 再比较。

| 总账分类 | 张量数 | 核验规则 |
| --- | --- | --- |
| 文本执行权重 | 540 | 原有文本 expected_weights |
| 视觉执行权重 | 659 | 原有视觉 expected_weights |
| 音频执行权重 | 752 | 12×62 项层权重 + 8 项下采样/输出/嵌入权重 |
| 跳过的共享层冗余 | 60 | 逐名称确认属于不拥有 K/V 的共享层 |
| 原始 checkpoint 合计 | 2011 | 540+659+752+60=2011，无未解释项 |

### **3.6 Python 与 C++ 无音频塔拒绝、调用计数和缓存**

- **目的**：让不支持音频的真实配置在进入文本执行前受控拒绝，同时保证同一请求不重复编码音频。
- **执行命令**：

  ```bash
  env GEMMA4_SYNC_DEBUG=0 LD_PRELOAD="$PWD/build/gemma4-step5.2/libaudio_copy_guard.so" python3 -u tests/gemma4/test_step5_2_audio_conformer.py --mode rejection
  ```

- **涉及文件与改动说明**：`audio_request.py` 校验载荷及音频 Token；`gemma4_for_causal_lm.*` 的主机 Token 和真实设备 forward 路径独立拒绝，设备路径只复制 4 字节判定结果。`InfinilmModel::Input` 增加音频载荷字段。`metadata_only` 是仅解析真实配置、不分配文本权重与 KV 缓存的构造模式；`require_decoder()` 保护其他绑定，避免空指针访问。此模式用于验证大模型的入口拒绝，没有伪造其完整推理通过。
- **关键参数与决策依据**：`audio_token_id=258881` 来自配置；Python 抛出含 `[Gemma4Audio]` 的 ValueError，C++ 抛 invalid_argument 并由绑定转换为 ValueError。测试禁止用普通 metadata-only 异常代替音频拒绝。`AudioPrefillState` 保存已编码张量，8 步模拟 Decode 只返回该张量，调用增量 0。

| 真实配置及路径 | 原始受控异常 | 结论 |
| --- | --- | --- |
| 31B_python_payload | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |
| 31B_python_token | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |
| 31B_python_loader | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |
| 31B_native_constructor | `[Gemma4Audio] model has no audio tower` | PASS |
| 31B_native_forward_token | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |
| 31B_native_forward_features | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |
| 31B_native_generate_token | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |
| 31B_native_generate_features | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |
| 31B_native_engine_token | `[Gemma4Audio] audio token in model without audio tower` | PASS |
| 31B_native_engine_features | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |
| 26B-A4B_python_payload | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |
| 26B-A4B_python_token | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |
| 26B-A4B_python_loader | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |
| 26B-A4B_native_constructor | `[Gemma4Audio] model has no audio tower` | PASS |
| 26B-A4B_native_forward_token | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |
| 26B-A4B_native_forward_features | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |
| 26B-A4B_native_generate_token | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |
| 26B-A4B_native_generate_features | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |
| 26B-A4B_native_engine_token | `[Gemma4Audio] audio token in model without audio tower` | PASS |
| 26B-A4B_native_engine_features | `[Gemma4Audio] audio input requested for a model without an audio tower` | PASS |

### **3.7 统一验收、日志和版本控制**

- **目的**：让本步和历史能力一起可复验，并按单文件规范保存实测记录。
- **执行命令**：

  ```bash
  python3 -m py_compile tests/gemma4/test_step5_2_audio_conformer.py python/infinilm/models/gemma4/audio_frontend.py python/infinilm/models/gemma4/audio_request.py
  bash scripts/gemma4/validate_step5_2.sh > build/gemma4-step5.2/final-validation.log 2>&1
  git diff --check
  git add -A -- csrc/models/gemma4 python/infinilm/models/gemma4 csrc/models/infinilm_model.hpp csrc/pybind11/bindings.cc xmake.lua scripts/gemma4/validate_step5_2.sh tests/gemma4/test_step5_2_audio_conformer.py worklogs/WORKLOG.md
  git diff --cached --stat
  git commit -m "feat(gemma4): implement MetaX audio Conformer and acceptance gates"
  git push origin feat/gemma4-metax
  # 回填顶部目录表的源码提交号后：
  git add worklogs/WORKLOG.md
  git commit -m "docs: record Step 5.2 source commit"
  git push origin feat/gemma4-metax
  git rev-parse HEAD
  git ls-remote origin refs/heads/feat/gemma4-metax
  git status --porcelain
  ```

- **涉及文件与改动说明**：统一入口重建扩展、编译 LD_PRELOAD 监视器、运行 formulas/frontend/reference/real/rejection 五个模式，再真实执行 `validate_step5_1.sh` 及其嵌套历史链。LD_PRELOAD 是在进程启动时加载拷贝监视库的机制；它计数音频编码区间的 D2H（设备到主机）拷贝。各报告的生成时间必须晚于本轮基线，不能用旧 PASS 文件代替执行。`WORKLOG.md` 仅追加本节并更新目录表；`.gitignore` 已有 `!/scripts/gemma4/*.sh`，无需额外修改。
- **关键参数与决策依据**：验收随机种子为 `20260404`，Torch 线程数为 `8`，启用确定性算法，关闭 cuDNN benchmark；MACA 编译显式使用 `-D_GLIBCXX_USE_CXX11_ABI=1 -ffp-contract=off`。安装命令实际为 `python3 -m pip install -e . --no-build-isolation --no-deps --disable-pip-version-check`。仅提交源码、测试、脚本和工作日志；构建目录、动态库、模型、评测二进制资产和诊断日志均不进入暂存区。Git 提交及远程核对结果由顶部目录表和收尾核验记录。

## **4. 文件变更清单**

| 文件路径 | 操作类型（新建/修改/删除） | 作用说明 |
| ----- | -------------- | ---- |
| `csrc/models/gemma4/gemma4_config.hpp` | 修改 | 声明 AudioConfig 的 17 项执行字段及可选 audio_spec。 |
| `csrc/models/gemma4/gemma4_config.cpp` | 修改 | 解析、校验和序列化音频配置，保留原始配置字段。 |
| `python/infinilm/models/gemma4/audio_frontend.py` | 新建 | 独立 NumPy HTK Log-Mel 前端及有效帧掩码。 |
| `csrc/models/gemma4/kernels/gemma4_audio_kernels.h` | 新建 | 声明音频设备核函数入口。 |
| `csrc/models/gemma4/kernels/gemma4_audio_kernels.maca` | 新建 | 布局转换、Welford LayerNorm、卷积 RMSNorm、位置编码、分块注意力、GLU/SiLU、因果深度卷积、残差、掩码与 Token 检查。 |
| `csrc/models/gemma4/gemma4_audio_encoder.hpp` | 新建 | 声明音频编码器、权重、复用池、调用计数及清理接口。 |
| `csrc/models/gemma4/gemma4_audio_encoder.cpp` | 新建 | 串联两层 mcDNN 卷积、12 层 Conformer 和音频投影，管理 SDK 句柄生命周期。 |
| `csrc/models/gemma4/gemma4_audio_bindings.cpp` | 新建 | 暴露编码器和五类设备公式测试接口。 |
| `csrc/models/gemma4/gemma4_weights.hpp` | 修改 | 增加音频权重描述模式。 |
| `csrc/models/gemma4/gemma4_weights.cpp` | 修改 | 建立 752 项音频权重形状，480 个裁剪标量转为 [1]。 |
| `python/infinilm/models/gemma4/loader.py` | 修改 | 增加 load_audio_model，通过 data_ptr 上传真实 BF16 权重并核对 2011 项总账。 |
| `python/infinilm/models/gemma4/audio_request.py` | 新建 | Python 请求拒绝、音频编码入口和 AudioPrefillState 缓存。 |
| `csrc/models/gemma4/gemma4_for_causal_lm.hpp` | 修改 | 声明独立音频校验、metadata_only 模式及安全 decoder 访问接口。 |
| `csrc/models/gemma4/gemma4_for_causal_lm.cpp` | 修改 | 在 forward/generate 前独立拒绝不支持的音频请求，检查设备 Token。 |
| `csrc/models/gemma4/gemma4_decoder_bindings.cpp` | 修改 | 暴露音频拒绝参数和真实引擎调用测试入口，保护 metadata_only 对象。 |
| `csrc/models/gemma4/gemma4_cache_bindings.cpp` | 修改 | 通过 require_decoder 保护缓存操作。 |
| `csrc/models/gemma4/gemma4_memory_bindings.cpp` | 修改 | 通过 require_decoder 保护内存与工作区操作。 |
| `csrc/models/infinilm_model.hpp` | 修改 | Input 增加可选 gemma4_audio_features 音频载荷字段。 |
| `csrc/pybind11/bindings.cc` | 修改 | 注册音频绑定。 |
| `xmake.lua` | 修改 | 增加音频头文件构建依赖并链接 mcDNN。 |
| `tests/gemma4/test_step5_2_audio_conformer.py` | 新建 | 五种测试模式，覆盖六项门禁需要的配置、前端、精度、拷贝、缓存、拒绝及清理检查。 |
| `scripts/gemma4/validate_step5_2.sh` | 新建 | 可执行的统一验收入口，真实调用历史链并检查报告生成时间。 |
| `worklogs/WORKLOG.md` | 修改 | 追加本节并在顶部目录表登记 Step 5.2；不创建独立 Step 文件。 |

## **5. 验收测试与定量门禁核对**

- **验证命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/validate_step5_2.sh > build/gemma4-step5.2/final-validation.log 2>&1
  cat build/gemma4-step5.2/acceptance.json
  git submodule foreach --recursive 'test -z "$(git status --porcelain)"'
  git -C third_party/InfiniCore status --porcelain
  mx-smi
  ```

- **门禁核对表**：

| 序号 | 验收项 | 目标标准 | 实测结果（附关键原始输出） | 结论 |
| -- | --- | ---- | ------------- | ----------- |
| 1 | 官方公式与四配置 | 配置逐项一致，关键公式断言通过 | E2B/E4B 各 17 项执行字段和 29 项原始字段匹配；两大模型 audio_config=null；公式与独立设备检查全部通过 | PASS |
| 2 | HTK 前端 | 14/14，帧数/掩码一致，max_abs=0 | `STEP_5_2_FRONTEND_PASS`；14/14，全部 0.0 | PASS |
| 3 | 真实编码、30 秒、零拷贝与复用 | 五例矩阵 cos>0.9999，750 Token，D2H=0，Prefill=1/Decode 增量=0，trim 显存偏差≤2 MiB | 最小 feature cos=1.0000000000000000，最小 tower cos=1.0000000000000000；480000→2999→750；5 例 D2H=0；动态池归零 | PASS |
| 4 | 双重拒绝 | 两配置各路径均受控异常、零崩溃/泄漏 | `STEP_5_2_REJECTION_PASS 20`，显存 880→880 MiB | PASS |
| 5 | 静态约束与历史回归 | 禁止字符串 0、发射 100% 受检、历史链通过、子模块干净 | CPU/模型名匹配均 0；49/49 发射紧跟受检宏；`STEP_5_1_ALL_6_GATES_PASS`；递归子模块检查返回 0 | PASS |
| 6 | 进程退出显存 | 860 MiB，偏差≤2 MiB | `860→860 MiB` | PASS |

真实特征精度表（cos_sim 为完整矩阵展平后的余弦相似度；最大绝对误差列依次为投影特征/音频塔输出）：

| 用例 | 采样点数 | Mel 帧/有效帧 | 软 Token | 特征 cos_sim | 音频塔 cos_sim | max_abs（特征/塔） | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_E2E_01 | 32000 | 199/199 | 50 | 1.0000000000000000 | 1.0000000000000000 | 0.0 / 0.0 | PASS |
| A_E2E_02 | 40000 | 250/249 | 63 | 1.0000000000000000 | 1.0000000000000000 | 0.0 / 0.0 | PASS |
| A_E2E_03 | 48000 | 299/299 | 75 | 1.0000000000000000 | 1.0000000000000000 | 0.0 / 0.0 | PASS |
| A_E2E_04 | 64000 | 399/399 | 100 | 1.0000000000000000 | 1.0000000000000002 | 0.0 / 0.0 | PASS |
| A_LONG_30S | 480000 | 2999/2999 | 750 | 1.0000000000000009 | 1.0000000000000016 | 0.0 / 0.0 | PASS |

A_E2E_02 按官方默认的 128 采样点倍数补齐到 40064 点，因此物理 Mel 帧数为 250、有效帧为 249，两层下采样后为 63 个有效 Token。其他四例的物理帧与有效帧相等。

每 Token 最小特征余弦为 `0.9999999999999997`，仅作为额外诊断。A_E2E_01 同时与 `golden_micro_E2B.safetensors` 的音频塔张量比较。30 秒用例为真实 480000 个采样点，没有截断音频或减少层数。

静态权重及运行时模块预热后基线为 `2276 MiB`，SDK 可用字节为 `65212080128`。下表均在删除调用方临时张量、清理 Torch 缓存并执行 `trim_memory()` 后测量，动态池空闲字节为 0：

| 用例 | 编码 D2H 字节 | Prefill 调用 | 模拟 Decode 步数 | Decode 调用增量 | trim 后显存 MiB | trim 后 SDK 可用字节 |
| --- | --- | --- | --- | --- | --- | --- |
| A_E2E_01 | 0 | 1 | 8 | 0 | 2276 | 65212080128 |
| A_E2E_02 | 0 | 1 | 8 | 0 | 2276 | 65212080128 |
| A_E2E_03 | 0 | 1 | 8 | 0 | 2276 | 65212080128 |
| A_E2E_04 | 0 | 1 | 8 | 0 | 2276 | 65212080128 |
| A_LONG_30S | 0 | 1 | 8 | 0 | 2276 | 65212080128 |

最终输出为 `STEP_5_2_ALL_6_GATES_PASS`。当前只实机验证 MACA/MetaX；Mars 未执行。音频 Prefill/Decode 检查包含明确的缓存复用模拟，不代表已完成端到端音频文本联合生成。

## **6. 遇到的问题与解决记录**

- **报错现象**：初期卷积及激活的 BF16 舍入差异在 12 层中放大；A_E2E_04 曾出现特征 cos `0.9996860753518207`，未达标。
- **直接原因**：手写 im2col 卷积路径、SiLU/GLU 的除法与倒数运算顺序、Soft-Cap 乘倒数以及注意力 K 的物理布局与实际官方执行不同。用连续化张量重算 AC 曾掩盖原始 forward 的差异。
- **处理方法**：采用与官方相同的 mcDNN NCHW 卷积；SiLU 使用硬件快速倒数、GLU 使用先求普通倒数再乘；Soft-Cap 保持普通运行时除法；直接捕获官方 matmul 输出，按 `[head,block,D,context]` 打包 K。修复后 A_E2E_04 曾提高到 `0.9999464000189979`；最终正式数据见第 5 节。

- **报错现象**：30 秒正式测试初次输出特征 cos `0.9991706684744452`，失败；LayerNorm 偶发产生大幅偏差。
- **直接原因**：共享内存在其他 Wavefront 读完均值之前被复用；简单两遍方差计算也未对齐官方 vec2 Welford 顺序。
- **处理方法**：先补同步屏障，再改为显式共享内存 Welford 归约。Welford 是逐项更新均值与方差的计算方法；100000×32、100000×128、各重复 3 次对照检查纳入正式测试，误差 0。

- **报错现象**：同一 750×1024 线性层在自设 BLAS 工作区时出现 142 个 BF16 值差异；整塔仍失败。改用 SDK 内部工作区后特征 cos 提高到 `0.9998379926804633`，仍未达 0.9999。
- **直接原因**：`mcblasSetWorkspace` 改变 TT GEMM 的内部路径；随后最早的剩余误差位于第二层 LConv 后的 RMSNorm，来自列布局下不同的 MeanOps 归约顺序。
- **处理方法**：使用由 SDK 句柄管理且由 trim 销毁释放的内部工作区；新增 `audio_conv_rmsnorm`，按当前设备参数及官方 strided MeanOps 的线程组/分组累加顺序计算。50/63/75/100/750 帧独立对照均 diff=0，完整 30 秒诊断输出 feature/tower max_abs 均 0；最终使用无诊断探针的正式版本重新验收。

- **报错现象**：首次实测清理后显存比未充分预热的基线高约 12 MiB；拒绝测试也曾多约 8 MiB。
- **直接原因**：首次执行 Torch 指标转换、原生 Token 检查及张量填充时，驱动加载的设备程序仍驻留进程；当时的基线未包含这些一次性资源。
- **处理方法**：按全部真实形状预热编码和指标运算；拒绝测试预热完全相同的设备检查和填充路径，然后重新测静态基线；仍同时检查进程退出回到 860 MiB，未通过放宽 2 MiB 阈值处理。

- **报错现象**：开发中曾有参考脚本错误恢复 FP32 位置频率、测试缺少监视模块绑定、GLU 广播维度错误、诊断包遗漏导入；新增 kernel 首次编译报 `use of undeclared identifier 'runtime_check'`。
- **直接原因**：临时参考与实际 BF16 模型不一致，诊断代码存在导入/形状问题；kernel 编译单元未声明 host 编码器的状态检查函数。
- **处理方法**：改用完整官方 BF16 `from_pretrained` 并与 Golden 精确核对；修正导入、形状及参考张量布局；SDK 属性查询改为独立返回码检查。失败日志保存在忽略的 `build/gemma4-step5.2/` 中，没有将这些失败记为 PASS。

## **7. 下一步衔接**

- **已就绪的输出物**：可独立加载和执行的 `Gemma4AudioEncoder`、`load_audio_model`、独立音频前端、音频请求双重拒绝、音频缓存及调用计数、公式/边界/精度测试、统一验收入口，以及本步实际报告。
- **下一步计划**：按下一条正式 Step 指令接入多模态请求；首先复核本步六项门禁、真实配置、权重路径和显存基线，再实现音频软 Token 与文本输入的实际合并。当前不宣称该合并已实现；视觉与音频在同一请求中的交替/联合编码尚未执行，接入时需同时复核 SDK 工作区交互。

---

# **工作日志：Step 5.3 — GPU Scatter、PLE 重映射、复合掩码与图文音端到端融合**

## **1. 基本信息**

| 字段 | 内容 |
| ---- | -------------------------------------- |
| 所属阶段 | Phase 5（对应里程碑 M12–M13） |
| 执行状态 | 已完成；最终六项门禁 PASS；保留开发期失败记录及其验证范围 |
| 运行环境 | x86_64 / MetaX C550，板上 65536 MiB、SDK 可见 65120 MiB、Wavefront 64（每组64线程） / MACA 3.10.2.6 / Python 3.12.11 / mxcc 1.0.0（a4e493749b），`-x maca` / PyTorch 2.10.0+metax3.10.2.6 / Transformers 5.24.1 / ABI=1 |
| 前置依赖 | Step 5.2（确认已满足；源码 84f002b，目录回填 53304d0）；保留全部已验收模块 |

## **2. 这一步干了什么（目标与结果摘要）**

- GPU 是执行本步并行计算的图形处理器；BF16 是16位浮点数格式，FP32 是32位浮点数格式。新增 GPU 设备到设备行覆写（D2D Scatter）和逐层嵌入（PLE）ID 重映射核函数，执行 `Embed → Scatter → PLE → Decoder`。Scatter 是按设备索引将视觉/音频特征写入主嵌入指定行的程序。
- 实查并复现当前官方掩码：E2B/E4B 为纯因果；31B/26B-A4B 仅滑窗层启用同图可见性扩展；全局层始终因果。Ring Cache 是按固定槽位循环保存键和值矩阵（K/V）的设备缓存。四配置的 64 个掩码矩阵和 32 个 Ring 检查全部一致。
- 实际装载 540 文本、659 视觉、752 音频，共 1951 个活跃权重到 metax:0；另 60 个共享层冗余张量按官方契约跳过，2011 项完整闭合。Token 是模型处理的离散序列元素，ID 是词表中的整数编号。29 组编码阶段设备到主机（D2H）总字节为 0，Decode 共回传 3760 B，即 470 个 Token、每个 8 B；Decode 编码器调用增量全部为 0。
- 完成真实视觉 22 题，全部首步余弦大于 0.9999、严格匹配 18/22；音频 5/5、长音频 24/24 Token、图音正反序各 16/16 Token；完成两组 26 轮和完整历史回归。
- 若缺少本步，多模态输入不能进入现有纯文本原生生成入口；无 Scatter 会把占位符当普通词嵌入，无 PLE 重映射会读取错误身份嵌入，无正确复合掩码会出现未来图块可见性错误。后续端到端精度和显存压测因此不能按当前门禁通过。

## **3. 具体怎么干的（按执行顺序逐项记录）**

### **3.1 环境、原始状态与官方实现核查**

- **目的**：先确认 GPU 可计算、保持定制 PyTorch，并确定当前安装的官方代码行为。本文 HF 指当前安装的 Transformers 官方模型实现。
- **执行命令**：远端命令均先执行以下恢复入口；未把 SSH 密码、私钥或 Token 写入任何仓库文件。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git status --short
  git rev-parse HEAD
  mx-smi
  python3 -c 'import torch,transformers,sys; print(sys.version); print(torch.__version__); print(transformers.__version__); print(int(torch._C._GLIBCXX_USE_CXX11_ABI))'
  mxcc --version
  sed -n '1593,1855p' /opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py
  sed -n '2143,2502p' /opt/conda/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py
  sed -n '90,129p' /opt/conda/lib/python3.12/site-packages/transformers/masking_utils.py
  python3 -u scripts/gemma4/generate_step5_3_reference.py > build/gemma4-step5.3/reference.log 2>&1
  ```

- **涉及文件与改动说明**：新建官方参考生成脚本；`reference.json`、`reference.safetensors` 和原始终端记录保存在忽略的 `build/gemma4-step5.3/`，不提交模型或测试输出。官方模型始终为未修改的 eager BF16 实现；eager 表示显式执行注意力矩阵计算的官方路径。
- **关键参数与决策依据**：基线 `860 MiB`；Torch ABI（C++库二进制接口选项）实测 1；`GEMMA4_SYNC_DEBUG=0`；固定随机种子 20260404、8 个 CPU 线程、禁用 TF32、确定性算法；29 组官方参考真实运行，已有 27 组 Token 序列与旧 Golden 完全一致。Golden 是已保存的官方推理参考结果文件。参考行数据 SHA-256 为 `1c53cfd95ecf7a4f91a039b9eb704008f3e11144f8e90ccd2698c3ab07ccafed`。包安装使用 `--no-build-isolation --no-deps`，未替换定制 PyTorch。

官方源码核查位置如下，行号对应本机 Transformers 5.24.1：

| 程序/函数 | 实际文件与行号 | 核查结论 |
| --- | --- | --- |
| get_placeholder_mask | modeling_gemma4.py:2275–2318 | 按占位 ID 确定图像、音频、视频位置。 |
| Gemma4Model.forward | modeling_gemma4.py:2320–2502 | 占位位置主嵌入先使用 PAD；数量校验后覆写特征；图像/音频按各自位置 Scatter。 |
| get_per_layer_inputs | modeling_gemma4.py:1705–1749 | PLE 身份输入使用已处理的 ID，图像/音频/视频占位映射 PAD=0。 |
| project_per_layer_inputs | modeling_gemma4.py:1751–1784 | 上下文投影读取 Scatter 后主嵌入，再归一化并与身份 PLE 合并。 |
| 共享层裁剪 | modeling_gemma4.py:1667–1684、1786–1841 | logits_to_keep=1 且未要求完整中间输出时，共享层仅计算最后一个查询。 |
| create_masks_for_vision_model | modeling_gemma4.py:2143–2203 | 全局层为因果；滑窗层扩展同图可见性。 |
| get_block_sequence_ids_for_mask | modeling_gemma4.py:2206–2215 | mm_type 为 1/2 的连续段形成图组。 |
| sliding_window_overlay / blockwise_overlay | masking_utils.py:90–99、114–129 | 同图扩展后仍保留 k > q-W 的过去边界，没有额外未来距离上界。 |


精确可见性使用绝对位置 `q,k`：全局层 `k<=q`；启用 vision 的滑窗层为 `(k<=q OR same_positive_image_group) AND k>q-W`。E2B/E4B 的配置值为 `None`，因此不启用同图双向；31B/26B-A4B 配置值为 `vision`。这与任务中将 E2B 默认视为同图双向的描述不同，按任务要求的“官方实测为唯一标准”实施，没有修改配置或权重。

真实输入标记 `<boi>=255999`、`<eoi>=258882`、`<boa>=256000`、`<eoa>=258883` 的 mm_type 均为 0；图像占位 258880 为 1，音频占位 258881 为 3。因此标记与音频仅因果，两个图像连续段不能合并。V19 图像分别位于 5..260、263..518，边界标记位于 4/261、262/519；图 1 不能看图 2。V12 的 1008 个图像软 Token 位于 5..1012，E2B 的 W=512 仍是纯因果滑窗。另用 31B 的 W=1024 与 V15 的 1089 图像软 Token 验证真正的 vision 超窗行为。

### **3.2 设备 Scatter、PLE 与统一多模态生成**

- **目的**：在 metax:0 完成特征合并及 ID 处理，并保证 Decode 不重复运行编码器。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/build_infinilm.sh > build/gemma4-step5.3/validation-build.log 2>&1
  g++ -shared -fPIC -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -I"$MACA_PATH/include" \
      tests/gemma4/metax_cache_copy_guard.cpp -ldl -o build/gemma4-step5.3/libmultimodal_copy_guard.so
  env LD_PRELOAD="$PWD/build/gemma4-step5.3/libmultimodal_copy_guard.so" \
      python3 -u tests/gemma4/test_step5_3_multimodal_e2e.py --mode formulas
  env LD_PRELOAD="$PWD/build/gemma4-step5.3/libmultimodal_copy_guard.so" \
      python3 -u tests/gemma4/test_step5_3_multimodal_e2e.py --mode e2e
  ```

- **涉及文件与改动说明**：`gemma4_multimodal_kernels.maca` 的 Scatter 用设备索引覆写 BF16 行，ID 核同时生成主嵌入及 PLE ID；非法普通文本 ID 在入口拒绝，低层核另做越界防御。`gemma4_multimodal.cpp` 先检查塔能力、容量和占位数量，再逐图/逐音频编码到设备连续特征缓冲；每塔结束同步并 trim 瞬态工作区，然后 Embed、Scatter、PLE 和 Decoder。`multimodal_request.py` 只用 CPU 处理预处理元数据，不在 CPU 拼接特征。`loader.py` 按真实 expected_weights 分配和拷贝权重，每个张量只加载一次。
- **关键参数与决策依据**：E2B 活跃权重载荷 10,208,596,934 B，其中文本 9,257,138,758 B、视觉 337,089,408 B、音频 614,368,768 B；`cpu_tensors=0`。预计算常驻缓冲为文本 cos/sin 4 个、视觉逆频率 1 个、音频频率 1 个。统一生成入口提前验证 `input_length+max_new_tokens<=capacity`；不支持音频的配置在 Python 和 C++ 两层拒绝，保留 Step 5.2 的拒绝回归。请求重置、trim 和纯文本生成均清理图组指针和多模态缓冲。

Prefill 表示一次处理完整输入序列，Decode 表示逐步生成新 Token。视觉与音频使用各自的 SDK（设备开发工具包）句柄及池化工作区；视觉结束后先销毁绑定工作区的 BLAS 句柄再回收，音频同样独立 trim。Decode 在 C++ 循环中执行，只将 64 位 Token ID 回传；Top-5 诊断使用可关闭的设备快照，在受监视热路径结束后读取。库接口通过 `load_multimodal_model` 与 `MultimodalRequest` 使用；没有将尚未扩展的通用引擎输入适配器标为支持多模态。

### **3.3 BF16 误差定位与真实 SDK 几何适配**

- **目的**：解决多图与 Decode 舍入差异，不降低逐 Token 门槛。Q/K/V 分别是注意力查询、键和值矩阵；QK 生成分数，PV 将概率矩阵乘以值矩阵，GQA 是多个查询头共享较少 K/V 头的分组注意力。
- **执行命令**：以下独立诊断实际运行；其临时程序及原始输出作为忽略的构建证据保存。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  python3 -u build/gemma4-step5.3/vision_batch_diagnose.py
  python3 -u build/gemma4-step5.3/vision_op_diagnose.py
  python3 -u build/gemma4-step5.3/text_op_diagnose.py
  python3 -u build/gemma4-step5.3/attention_diagnose.py
  python3 -u build/gemma4-step5.3/attention_saved_diagnose.py
  python3 -u build/gemma4-step5.3/vision_native_op_diagnose.py
  g++ -shared -fPIC -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -I/opt/maca/include \
      build/gemma4-step5.3/blas_trace.cpp -L/opt/maca/lib -lmcblas -ldl -o build/gemma4-step5.3/libblas_trace.so
  LD_PRELOAD="$PWD/build/gemma4-step5.3/libblas_trace.so" python3 -u build/gemma4-step5.3/vision_sdk_trace.py
  python3 -u build/gemma4-step5.3/norm_diagnose.py
  python3 -u build/gemma4-step5.3/audio_text_diagnose.py
  python3 -u build/gemma4-step5.3/audio_attention_isolate.py
  LD_PRELOAD="$PWD/build/gemma4-step5.3/libblas_trace.so" python3 -u build/gemma4-step5.3/decode_sdk_trace.py
  ```

- **涉及文件与改动说明**：视觉编码器增加可选参考图像批次数，线性行数按官方 B×N 复现；短多图按实测转置 Key，QK 使用 NN 及真实批量跨距。仍逐图执行，不混合不同图特征。文本注意力在同一 FP32 分数分配中打包概率并存储 PV 结果，尾块补齐至 512；Decode QK 紧凑 BF16 输出后使用逆序行/逆序 tile 原地展开，避免覆盖未读取数据。共享层在不要求全序列 logits 时按官方只处理末尾查询，完整 logits 接口保留原行为。
- **关键参数与决策依据**：mcBLAS 是 MACA 的矩阵计算程序库。官方双图短序列 QK 真实调用 `ta=0,tb=0,m=n=630,k=64,lda=630,ldb=64,batch=24,compute=68,algo=99`；单图为 `ta=1,tb=0,lda=ldb=768,batch=12`。68 对应 FP32 累加，99 对应 `MCBLAS_GEMM_DEFAULT_TENSOR_OP`。所有 alpha/beta 为 float。文本仍使用 Query 分块 512、`strideA=0` 的零 K/V 扩展分组计算，未增加独立概率缓冲；历史 4096 序列工作区门禁按原值复测。视觉总注意力工作区强制小于 150 MiB。短多图路径为复现官方批量几何，临时复制当前头的矩阵操作数；这些设备缓冲计入 attention_peak，并在该次编码结束后回收。文本 GQA 仍使用零 K/V 扩展的分组计算。27层物理压测实测注意力工作区峰值为 39,354,368 B（37.53125 MiB）。

RMSNorm 是按一行元素的均方根归一化的设备程序；它按当前 MACA MeanOps 真实行数、向量宽度和共享内存规约顺序执行；9 个形状各 24 次随机有参测试，共 37,330,944 个元素与官方 `Gemma4RMSNorm` 全部 `max_abs=0.0`。默认普通公共算子规约保持原契约；本模型显式使用 SDK 对齐顺序。Softmax 是将分数转换为概率的归一化程序，采用 FP32 寄存器、显式共享内存、已验证的 64 项分组顺序、指数/倒数路径和全掩码输出零保护。

### **3.4 两组 26 轮压测与历史回归**

- **目的**：验证容量切换、真实生成、设备回收、27 层视觉计算及旧模块兼容。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/validate_step5_3.sh > build/gemma4-step5.3/validation-full.log 2>&1
  bash scripts/gemma4/validate_step5_3.sh --resume-after-reference > build/gemma4-step5.3/validation-resume1.log 2>&1
  bash scripts/gemma4/validate_step5_3.sh --resume-after-reference > build/gemma4-step5.3/validation-resume2.log 2>&1
  bash scripts/gemma4/validate_step5_3.sh --resume-after-e2e > build/gemma4-step5.3/validation-resume3.log 2>&1
  bash scripts/gemma4/validate_step5_3.sh --resume-after-e2e > build/gemma4-step5.3/validation-resume4.log 2>&1
  bash scripts/gemma4/validate_step5_3.sh --resume-after-real > build/gemma4-step5.3/validation-resume5.log 2>&1
  bash scripts/gemma4/validate_step5_3.sh --resume-after-real > build/gemma4-step5.3/validation-resume6.log 2>&1
  python3 -u tests/gemma4/test_step4_2_chunked_attention_boundaries.py --part ops > build/gemma4-step5.3/panel-major-ops.log 2>&1
  bash scripts/gemma4/validate_step5_3.sh > build/gemma4-step5.3/validation-final.log 2>&1
  LD_PRELOAD="$PWD/build/gemma4-step4.1/libcache_copy_guard.so" python3 -u tests/gemma4/test_step4_1_ring_and_shared_kv.py > build/gemma4-step5.3/prefill-reference-cache.log 2>&1
  LD_PRELOAD="$PWD/build/gemma4-step3.2/libdecode_copy_guard.so" python3 -u tests/gemma4/test_step3_2_text20_strict.py --output build/gemma4-step5.3/text20-preflight.json > build/gemma4-step5.3/text20-preflight.log 2>&1
  bash scripts/gemma4/validate_step5_3.sh --resume-after-real > build/gemma4-step5.3/validation-history-retry.log 2>&1
  bash scripts/gemma4/validate_step5_3.sh --resume-history-after-step2_2 > build/gemma4-step5.3/validation-history-format-resume.log 2>&1
  ```

- **涉及文件与改动说明**：统一脚本校验参考及报告时间，不把旧 PASS 作为新测试。续跑选项仅跳过同一候选版本已实际完成的参考或 29 组端到端；改变压力测试预热后重跑全部 26 轮。下层历史入口 `validate_step5_2.sh` 递归运行 Step 5.1、4.3、4.2、4.1、3.2 及其全部前置验收，包括 Step 1.2 的两种官方 Golden。最终另强制文本 `prompts_20` 必须 20/20。
- **关键参数与决策依据**：用户已同意容量冲突处理：每轮先分配/释放目标 512、2048、16；不足时先验证拒绝且编码器未运行，再用 512 或 2048 真正生成。预算 70/140/280/560/1120 的实际软 Token 为 64/121/256/529/1089，补齐 Patch 为 630/1260/2520/5040/10080，按官方真实预处理记录。

用户已同意 31B 沿用已验收的合成权重：真实 31B checkpoint 未下载。压力测试使用相同确定性合成权重运行真实 27 层 GPU 算子，并分配真实 31B KV；这验证结构、物理容量、重复输出和回收，不是预训练权重精度。静态等效载荷 62,546,173,024 B，减去驻留视觉权重 1,151,487,072 B，实际占位 61,394,685,952 B；额外静态 guard 为 35 MiB；先预热五档图像及全部容量，再建立约 60,996 MiB 静态基线。

### **3.5 日志、提交与远端一致性**

- **目的**：保存可复核的源码、测试和单文件工作日志，不提交生成物。
- **执行命令**：完成全部 PASS 后执行以下提交和推送；源码提交号在目录表后续回填，避免日志自引用提交号。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git diff --check
  git check-ignore scripts/gemma4/validate_step5_3.sh worklogs/WORKLOG.md
  git submodule foreach --recursive 'test -z "$(git status --porcelain)"'
  git -C third_party/InfiniCore status --short
  git status --short
  git add csrc/models/gemma4 python/infinilm/models/gemma4/loader.py python/infinilm/models/gemma4/multimodal_request.py xmake.lua \
      scripts/gemma4/generate_step5_3_reference.py scripts/gemma4/validate_step5_3.sh tests/gemma4/test_step5_3_multimodal_e2e.py worklogs/WORKLOG.md
  git diff --cached --name-only
  git commit -m "feat(gemma4): integrate native multimodal prefill and decode"
  git push origin feat/gemma4-metax
  git add worklogs/WORKLOG.md
  git commit -m "docs(gemma4): record Step 5.3 source commit"
  git push origin feat/gemma4-metax
  git rev-parse HEAD
  git ls-remote origin refs/heads/feat/gemma4-metax
  git status --porcelain
  ```

- **涉及文件与改动说明**：`AGENTS.md` 已有单文件追加规范，本步保持该规范，不重复修改。`.gitignore` 已有 `!/scripts/gemma4/*.sh` 和日志放行；`git check-ignore` 无输出，退出码 1 表示二者未被忽略。提交文件清单单独检查，权重、`build/`、`artifacts/` 和动态库不加入暂存区。
- **关键参数与决策依据**：目标分支始终 `feat/gemma4-metax`；源码和目录回填分两次提交。最终本地与远端完整提交号及干净工作区在交付结果中列出；不会写入凭据。

## **4. 文件变更清单**


| 文件路径 | 操作类型（新建/修改/删除） | 作用说明 |
| --- | --- | --- |
| `csrc/models/gemma4/kernels/gemma4_multimodal_kernels.h` | 新建 | 声明 ScatterRows、设备 Scatter 与 ID 重映射接口。 |
| `csrc/models/gemma4/kernels/gemma4_multimodal_kernels.maca` | 新建 | 实现 BF16 行覆写、主嵌入和 PLE ID 重映射；每次发射受检。 |
| `csrc/models/gemma4/gemma4_multimodal.cpp` | 新建 | 统一权重所有者、塔初始化、驻留审计、Prefill 编码、C++ Decode、请求清理。 |
| `python/infinilm/models/gemma4/multimodal_request.py` | 新建 | 校验 CPU 预处理元数据，持有设备输入并调用原生多模态接口。 |
| `scripts/gemma4/generate_step5_3_reference.py` | 新建 | 使用未修改的官方 eager BF16 模型生成 29 组参考、融合探针和源码行号。 |
| `scripts/gemma4/validate_step5_3.sh` | 新建 | 统一执行新门禁和全部历史回归，验证报告时效、文本 20/20、库来源和显存。 |
| `tests/gemma4/test_step5_3_multimodal_e2e.py` | 新建 | 64 个官方掩码、32 个 Ring 检查、29 组生成、两组 26 轮压测和拷贝监视。 |
| `csrc/models/gemma4/gemma4_attention_bindings.cpp` | 修改 | 暴露掩码、Scatter、ID 重映射测试入口。 |
| `csrc/models/gemma4/gemma4_decoder_bindings.cpp` | 修改 | 暴露多模态装载、Prefill/Decode/生成、计数器和诊断快照，重置时清理请求。 |
| `csrc/models/gemma4/gemma4_eager_attention.cpp` | 修改 | 接入图像组掩码，复用分数区存储紧凑概率和 PV 输出，控制尾块与 Decode 的 SDK 布局。 |
| `csrc/models/gemma4/gemma4_for_causal_lm.cpp` | 修改 | 在普通文本请求和缓存重置前清理多模态状态。 |
| `csrc/models/gemma4/gemma4_for_causal_lm.hpp` | 修改 | 声明视觉/音频塔、统一权重接口、请求缓冲和原生多模态生成接口。 |
| `csrc/models/gemma4/gemma4_memory.cpp` | 修改 | 释放动态存储时清空图像组设备指针；保留原有容量规划。 |
| `csrc/models/gemma4/gemma4_memory_bindings.cpp` | 修改 | 统一重置清理；压力测试允许预热后再分配静态占位。 |
| `csrc/models/gemma4/gemma4_strict_decoder.cpp` | 修改 | 设备 ID 重映射、Scatter 后 PLE、复合掩码、官方共享层末尾查询裁剪与 RMS 顺序。 |
| `csrc/models/gemma4/gemma4_strict_decoder.hpp` | 修改 | 声明 Scatter 输入和图像组状态。 |
| `csrc/models/gemma4/gemma4_vision_bindings.cpp` | 修改 | 可选参考图像批次数和设备端诊断快照入口，默认单图接口兼容。 |
| `csrc/models/gemma4/gemma4_vision_encoder.cpp` | 修改 | 逐图编码时匹配官方批量线性计算形状；短多图 QK 使用实测 NN 布局；严格限制工作区。 |
| `csrc/models/gemma4/gemma4_vision_encoder.hpp` | 修改 | 声明批量参考上下文、可关闭探针和审计字段。 |
| `csrc/models/gemma4/kernels/gemma4_attention_kernels.h` | 修改 | 声明复合可见性和紧凑 Decode 分数展开。 |
| `csrc/models/gemma4/kernels/gemma4_attention_kernels.maca` | 修改 | 统一复合可见性、FP32 Softmax 规约、全掩码零输出、逆序原地分数展开。 |
| `csrc/models/gemma4/kernels/gemma4_common_kernels.maca` | 修改 | RMSNorm 按真实行数复现 MACA 规约几何；受检宏紧接条件内发射。 |
| `csrc/models/gemma4/kernels/gemma4_vision_kernels.h` | 修改 | 声明官方多图 Key 布局转换。 |
| `csrc/models/gemma4/kernels/gemma4_vision_kernels.maca` | 修改 | 新增受检设备端 Key 转置核函数。 |
| `python/infinilm/models/gemma4/loader.py` | 修改 | 一次装载全部配置塔，逐项验证 checkpoint 账本并审计设备驻留。 |
| `csrc/models/gemma4/gemma4_kv_cache.cpp` | 修改 | 以已有历史缓存区分真实 Decode 和共享层单查询 Prefill，保持 Ring/线性对照一致。 |
| `xmake.lua` | 修改 | 加入多模态 MACA 头文件依赖。 |
| `worklogs/WORKLOG.md` | 修改 | 追加本日志并更新步骤目录表；不新建独立 Step 日志。 |


## **5. 验收测试与定量门禁核对**

- **验证命令**：统一脚本及各 mode 命令见 3.2、3.4；最终报告 `build/gemma4-step5.3/acceptance.json`，终端标记 `STEP_5_3_ALL_6_GATES_PASS`。模型参考为实际官方 generate；没有缓存输出替代推理。
- **门禁核对表**：


| 序号 | 验收项 | 目标标准 | 实测结果（附关键原始输出） | 结论 |
| --- | --- | --- | --- | --- |
| 1 | 官方掩码/PLE/驻留/拷贝 | 矩阵全一致、1951+60、编码 D2H=0、Decode≤8B | STEP_5_3_FORMULAS_PASS 64；32 Ring；1951+60=2011；cpu_tensors=0；编码总D2H=0；Decode3760B/470Token | PASS |
| 2 | 视觉 22 题 | 22/22 首步cos>0.9999；严格≥17/22 | 严格18/22；首步mincos=0.999973603155 | PASS |
| 3 | 音频及混合顺序 | 音频5/5；长音频750软Token、24/24；混合2/2 | 音频5/5；长24/24；混合各16/16，mincos=0.999967749135 | PASS |
| 4 | 双组26轮 | 各26/26、无OOM/漂移/BLOCKED、峰值≤65260MiB | 真实26/26，静态11038、峰值11590MiB；占位+27层26/26，静态60997、峰值62789MiB；每轮回收偏差≤2MiB | PASS |
| 5 | 静态与全部历史 | 禁用字符串0、受检发射100%、文本20/20、全部前置PASS | 54/54发射受检；禁止匹配0；文本20/20；历史入口全部真实运行；递归子模块干净 | PASS |
| 6 | 进程退出显存 | 860±2MiB | 启动860MiB；退出860MiB | PASS |


视觉逐题实测：


| 题号 | 图像软Token | 生成Token数 | 首步cos_sim | max_abs | 严格一致 | 首分歧步（从0起） |
| --- | --- | --- | --- | --- | --- | --- |
| V01 | 64 | 16 | 1.000000000000 | 0.0 | 是 | — |
| V02 | 63 | 16 | 1.000000000000 | 0.0 | 是 | — |
| V03 | 121 | 16 | 1.000000000000 | 0.0 | 是 | — |
| V04 | 130 | 16 | 1.000000000000 | 0.0 | 是 | — |
| V05 | 256 | 16 | 0.999974926429 | 0.5625 | 是 | — |
| V06 | 266 | 16 | 0.999983094704 | 0.5 | 否 | 13 |
| V07 | 529 | 16 | 0.999981442628 | 0.4375 | 是 | — |
| V08 | 540 | 16 | 0.999988651517 | 0.375 | 是 | — |
| V09 | 1089 | 16 | 0.999984536841 | 0.4375 | 是 | — |
| V10 | 1064 | 16 | 0.999985779946 | 0.5625 | 是 | — |
| V11 | 1056 | 16 | 0.999985939369 | 0.375 | 是 | — |
| V12 | 1008 | 16 | 0.999987460495 | 0.375 | 是 | — |
| V13 | 1098 | 16 | 0.999987944833 | 0.375 | 是 | — |
| V14 | 1098 | 16 | 0.999983936282 | 0.4375 | 是 | — |
| V15 | 1089 | 16 | 0.999984720654 | 0.4375 | 否 | 7 |
| V16 | 1089 | 16 | 0.999986960607 | 0.375 | 是 | — |
| V17 | 1089 | 16 | 0.999979720259 | 0.5 | 否 | 3 |
| V18 | 1089 | 16 | 0.999986902237 | 0.4375 | 是 | — |
| V19 | 512 | 16 | 0.999973603155 | 0.4931640625 | 是 | — |
| V20 | 512 | 16 | 0.999984281420 | 0.5 | 是 | — |
| V21 | 768 | 16 | 0.999985167704 | 0.375 | 是 | — |
| V22 | 768 | 16 | 0.999975162187 | 0.625 | 否 | 13 |


音频和三模态逐题实测：


| 题号/顺序 | 图像/音频软Token | 实际/参考生成Token数 | 首步cos_sim | max_abs | 严格一致 |
| --- | --- | --- | --- | --- | --- |
| A_E2E_01 | 0/50 | 14/14 | 1.000000000000 | 0.0 | 是 |
| A_E2E_02 | 0/63 | 16/16 | 1.000000000000 | 0.0 | 是 |
| A_E2E_03 | 0/75 | 16/16 | 1.000000000000 | 0.0 | 是 |
| A_E2E_04 | 0/100 | 16/16 | 1.000000000000 | 0.0 | 是 |
| A_LONG_30S | 0/750 | 24/24 | 0.999929330308 | 0.625 | 是 |
| M_IA | 128/50 | 16/16 | 0.999978754905 | 0.578125 | 是 |
| M_AI | 128/50 | 16/16 | 0.999967749135 | 0.5 | 是 |


融合中间值实测边界：


| 用例 | Scatter后 max_abs / cos | 身份PLE max_abs | 组合PLE max_abs / cos |
| --- | --- | --- | --- |
| V01 | 0.0 / 1.000000000000 | 0.0 | 0.0 / 1.000000000000 |
| V12 | 0.0 / 1.000000000000 | 0.0 | 0.0 / 1.000000000000 |
| V19 | 0.0 / 1.000000000000 | 0.0 | 0.0 / 1.000000000000 |
| V20 | 0.0 / 1.000000000000 | 0.0 | 0.0 / 1.000000000000 |
| A_E2E_01 | 0.0 / 1.000000000000 | 0.0 | 0.0 / 1.000000000000 |
| A_LONG_30S | 0.0 / 1.000000000000 | 0.0 | 0.0 / 1.000000000000 |
| M_IA | 0.125 / 0.999989540666 | 0.0 | 0.5078125 / 0.999986812866 |
| M_AI | 0.125 / 0.999989540666 | 0.0 | 0.5078125 / 0.999986812866 |


有分歧视觉题的真实 Top-5 如下。ULP 表示该 BF16 数值到下一个可表示数的间距；步号从 0 开始。并列时 Top-5 排序未必等于 argmax 的最小 ID 选择；真实选中 ID 单独列出。V22 的官方间距为 3 ULP，未将它描述为官方平局。


- `V06`，步 13，原生选择 56872，HF 选择 16829；原生 margin=0.125（1.0 ULP），HF margin=0.0（0.0 ULP）。

| 排名 | 原生ID | 原生Logit | HF ID | HF Logit |
| --- | --- | --- | --- | --- |
| 1 | 56872 | 22.25 | 56872 | 22.25 |
| 2 | 16829 | 22.125 | 16829 | 22.25 |
| 3 | 115010 | 19.125 | 115010 | 19.25 |
| 4 | 236770 | 17.875 | 236770 | 18.0 |
| 5 | 113799 | 17.875 | 113799 | 18.0 |



- `V15`，步 7，原生选择 85351，HF 选择 83104；原生 margin=0.0（0.0 ULP），HF margin=0.0（0.0 ULP）。

| 排名 | 原生ID | 原生Logit | HF ID | HF Logit |
| --- | --- | --- | --- | --- |
| 1 | 85351 | 15.125 | 149826 | 15.0 |
| 2 | 149826 | 15.125 | 85351 | 15.0 |
| 3 | 83104 | 14.875 | 83104 | 15.0 |
| 4 | 127294 | 11.625 | 127294 | 11.6875 |
| 5 | 61738 | 10.0625 | 61738 | 10.25 |



- `V17`，步 3，原生选择 237716，HF 选择 237282；原生 margin=0.125（1.0 ULP），HF margin=0.0（0.0 ULP）。

| 排名 | 原生ID | 原生Logit | HF ID | HF Logit |
| --- | --- | --- | --- | --- |
| 1 | 237716 | 19.875 | 237282 | 19.75 |
| 2 | 237282 | 19.75 | 237716 | 19.75 |
| 3 | 168349 | 9.1875 | 168349 | 9.1875 |
| 4 | 239079 | 7.90625 | 239079 | 7.96875 |
| 5 | 21181 | 7.84375 | 21181 | 7.75 |



- `V22`，步 13，原生选择 47710，HF 选择 237009；原生 margin=0.0（0.0 ULP），HF margin=0.375（3.0 ULP）。

| 排名 | 原生ID | 原生Logit | HF ID | HF Logit |
| --- | --- | --- | --- | --- |
| 1 | 47710 | 17.0 | 237009 | 17.375 |
| 2 | 237009 | 17.0 | 47710 | 17.0 |
| 3 | 19436 | 16.875 | 19436 | 17.0 |
| 4 | 236743 | 15.25 | 236743 | 15.5 |
| 5 | 206414 | 14.125 | 13289 | 14.25 |



真实 E2B 26 轮；“目标分配”包含先分配目标容量的占用，“执行峰值”为生成期间采样，采样间隔 0.2 秒：


| 轮 | 预算/实际软Token | 目标cap | 受控拒绝 | 执行cap | 目标分配MiB | 执行峰值MiB | Trim后MiB | HF/重复一致 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 70/64 | 512 | 否 | 512 | 11138 | 11092 | 11038 | PASS |
| 2 | 140/121 | 2048 | 否 | 2048 | 11478 | 11128 | 11038 | PASS |
| 3 | 280/256 | 16 | 是 | 512 | 11038 | 11194 | 11038 | PASS |
| 4 | 560/529 | 512 | 是 | 2048 | 11138 | 11326 | 11038 | PASS |
| 5 | 1120/1089 | 2048 | 否 | 2048 | 11478 | 11590 | 11038 | PASS |
| 6 | 70/64 | 16 | 是 | 512 | 11038 | 11092 | 11038 | PASS |
| 7 | 140/121 | 512 | 否 | 512 | 11138 | 11112 | 11038 | PASS |
| 8 | 280/256 | 2048 | 否 | 2048 | 11478 | 11210 | 11038 | PASS |
| 9 | 560/529 | 16 | 是 | 2048 | 11038 | 11326 | 11038 | PASS |
| 10 | 1120/1089 | 512 | 是 | 2048 | 11138 | 11590 | 11038 | PASS |
| 11 | 70/64 | 2048 | 否 | 2048 | 11478 | 11108 | 11038 | PASS |
| 12 | 140/121 | 16 | 是 | 512 | 11038 | 11112 | 11038 | PASS |
| 13 | 280/256 | 512 | 否 | 512 | 11138 | 11194 | 11038 | PASS |
| 14 | 560/529 | 2048 | 否 | 2048 | 11478 | 11326 | 11038 | PASS |
| 15 | 1120/1089 | 16 | 是 | 2048 | 11038 | 11590 | 11038 | PASS |
| 16 | 70/64 | 512 | 否 | 512 | 11138 | 11092 | 11038 | PASS |
| 17 | 140/121 | 2048 | 否 | 2048 | 11478 | 11128 | 11038 | PASS |
| 18 | 280/256 | 16 | 是 | 512 | 11038 | 11194 | 11038 | PASS |
| 19 | 560/529 | 512 | 是 | 2048 | 11138 | 11326 | 11038 | PASS |
| 20 | 1120/1089 | 2048 | 否 | 2048 | 11478 | 11590 | 11038 | PASS |
| 21 | 70/64 | 16 | 是 | 512 | 11038 | 11092 | 11038 | PASS |
| 22 | 140/121 | 512 | 否 | 512 | 11138 | 11112 | 11038 | PASS |
| 23 | 280/256 | 2048 | 否 | 2048 | 11478 | 11210 | 11038 | PASS |
| 24 | 560/529 | 16 | 是 | 2048 | 11038 | 11326 | 11038 | PASS |
| 25 | 1120/1089 | 512 | 是 | 2048 | 11138 | 11590 | 11038 | PASS |
| 26 | 70/64 | 2048 | 否 | 2048 | 11478 | 11108 | 11038 | PASS |


31B 物理占位 + 合成权重真实 27 层视觉计算 26 轮；每轮真实 KV 容量切换，未使用 31B 预训练权重：


| 轮 | 预算 | 补齐Patch | 实际软Token | KV cap | 层数 | 峰值MiB | Trim后MiB | 重复输出/OOM/BLOCKED |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 70 | 630 | 64 | 512 | 27 | 61915 | 60997 | 一致/0/0 |
| 2 | 140 | 1260 | 121 | 2048 | 27 | 62097 | 60997 | 一致/0/0 |
| 3 | 280 | 2520 | 256 | 16 | 27 | 62015 | 60997 | 一致/0/0 |
| 4 | 560 | 5040 | 529 | 512 | 27 | 62259 | 60997 | 一致/0/0 |
| 5 | 1120 | 10080 | 1089 | 2048 | 27 | 62789 | 60997 | 一致/0/0 |
| 6 | 70 | 630 | 64 | 16 | 27 | 61875 | 60997 | 一致/0/0 |
| 7 | 140 | 1260 | 121 | 512 | 27 | 61973 | 60997 | 一致/0/0 |
| 8 | 280 | 2520 | 256 | 2048 | 27 | 62179 | 60997 | 一致/0/0 |
| 9 | 560 | 5040 | 529 | 16 | 27 | 62219 | 60997 | 一致/0/0 |
| 10 | 1120 | 10080 | 1089 | 512 | 27 | 62665 | 60997 | 一致/0/0 |
| 11 | 70 | 630 | 64 | 2048 | 27 | 62039 | 60997 | 一致/0/0 |
| 12 | 140 | 1260 | 121 | 16 | 27 | 61933 | 60997 | 一致/0/0 |
| 13 | 280 | 2520 | 256 | 512 | 27 | 62055 | 60997 | 一致/0/0 |
| 14 | 560 | 5040 | 529 | 2048 | 27 | 62383 | 60997 | 一致/0/0 |
| 15 | 1120 | 10080 | 1089 | 16 | 27 | 62625 | 60997 | 一致/0/0 |
| 16 | 70 | 630 | 64 | 512 | 27 | 61915 | 60997 | 一致/0/0 |
| 17 | 140 | 1260 | 121 | 2048 | 27 | 62097 | 60997 | 一致/0/0 |
| 18 | 280 | 2520 | 256 | 16 | 27 | 62015 | 60997 | 一致/0/0 |
| 19 | 560 | 5040 | 529 | 512 | 27 | 62259 | 60997 | 一致/0/0 |
| 20 | 1120 | 10080 | 1089 | 2048 | 27 | 62789 | 60997 | 一致/0/0 |
| 21 | 70 | 630 | 64 | 16 | 27 | 61875 | 60997 | 一致/0/0 |
| 22 | 140 | 1260 | 121 | 512 | 27 | 61973 | 60997 | 一致/0/0 |
| 23 | 280 | 2520 | 256 | 2048 | 27 | 62179 | 60997 | 一致/0/0 |
| 24 | 560 | 5040 | 529 | 16 | 27 | 62219 | 60997 | 一致/0/0 |
| 25 | 1120 | 10080 | 1089 | 512 | 27 | 62665 | 60997 | 一致/0/0 |
| 26 | 70 | 630 | 64 | 2048 | 27 | 62039 | 60997 | 一致/0/0 |


## **6. 遇到的问题与解决记录**

- **报错现象**：初始 V19 首步余弦 `0.999818841340`；调整 RMS 后仍曾为 `0.999683876800`；混合反序曾低于 0.9999。
  **直接原因**：原生逐图编码精确匹配官方 batch=1，但官方完整多图前向的线性行数、QK 转置与批量布局不同；把它们只视作数学等价不能保证当前 SDK BF16 舍入完全一致。
  **处理方法**：先实测逐图对比 max_abs=0，再跟踪官方 SDK 调用；适配 B×N 线性、短多图 NN Key 布局和真实跨距。V19/V20 的 Scatter、身份/组合 PLE 最终全部 max_abs=0；混合输入的剩余边界按实测表记录，未编造逐比特一致。
- **报错现象**：V19 第一层前 512 查询输出完全一致，尾 32 查询有 4 个 BF16 数值不同，max_abs=0.001953125。
  **直接原因**：PV 尾块宽度改变底层矩阵计算的舍入路径；概率矩阵已逐元素一致。
  **处理方法**：尾块补齐到 512，仍在同一 FP32 分数分配内存放概率和输出，没有额外常驻概率分配。
- **报错现象**：首轮完整端到端视觉已达 19/22，但音频仅 3/5；A_E2E_02 在步7、长音频在步20分歧，官方分别为平局，原生 top2 相差 1 ULP。
  **直接原因**：官方共享层从第15层开始只计算末尾查询；原生此前仍计算全部位置。独立喂入同一 HF Q/K/V 后，Decode 第2层概率完全一致但输出有 0.0009765625 差异，进一步 SDK 跟踪确认了 QK 紧凑 BF16 输出和跨距差异。
  **处理方法**：实现配置驱动的共享后缀查询裁剪、Decode 紧凑 QK 和逆序原地展开、连续 PV 输出。未改变 argmax 为近似平局、未使用 Golden Token 干预生成；最终音频 5/5、长音频24/24，A_E2E_02 首步 max_abs=0。
- **报错现象**：压力测试首次完整初始化 2048 容量后，Trim 为 11038 MiB，早期基线为 11032 MiB；SDK 可用字节同样相差 6 MiB。
  **直接原因**：基线只预热了真实生成形状，没有完整触达所有容量规划的设备分配，首次 materialize 出现额外常驻初始化。
  **处理方法**：两次完整预热 512/2048/16 并要求 SMI 与 SDK 字节双重稳定；物理测试单独预热采样仍未消除 SDK 额外 2 MiB+4 KiB 占用；改为两次完整预热“KV 已分配时编码和输出校验”的组合路径后，两次基线稳定，最终每轮均精确回到 60997 MiB。物理占位在组合预热后再分配。门槛保持 2 MiB，没有扩大容差。
- **报错现象**：开发期真实压测第22轮前出现 `Memory exception on virtual address 0x0`、`Address does not belong to a known buffer`、`mcruntime api will be disabled`，进程 SIGSEGV；前21轮全部完成。
  **直接原因**：SDK 报告空地址设备异常，未获得内部源码或有效栈，无法证明内部根因；不能把该次失败标为通过或声称已根治 SDK。
  **处理方法**：保存 `stress-real-segfault-round22.log/json`，停止后续 GPU 任务；独立新进程小矩阵和5次重复 BF16 计算全部通过，显存回到860 MiB。增加每轮阶段记录后从第1轮重跑，最终26/26通过；最终历史回归亦实际执行。未更换驱动、SDK或PyTorch，未执行平台 GPU 重启。仍把该次异常作为稳定性局限保留。
- **报错现象**：初始工具命令预加载了不存在的 `libgemma4_copy_guard.so`，随后 `undefined symbol: cache_guard_d2h`；另有调试编译报 `decltype cannot resolve address of overloaded function`、Softmax 局部 `groups` 遮蔽指针导致编译失败。
  **直接原因**：分别为临时命令文件名错误、mcBLAS C++ 重载取址不明确、局部变量命名冲突。
  **处理方法**：改用真实 `libaudio_copy_guard.so`/最终新建的 `libmultimodal_copy_guard.so`；跟踪程序采用精确函数指针类型；变量改为 `n_groups`。失败未算入门禁，后续编译和真实监视均通过。
- **报错现象**：无音频塔拒绝夹具误构造 MoE 的 dense 解码器，报 `strict dense decoder requires bias-free dense tanh-GELU configuration`；静态发射正则曾数出 common 文件6次发射仅1次紧邻宏。
  **直接原因**：测试夹具未使用 metadata-only 配置构造；格式化将条件发射的结束大括号置于宏前，运行时本来受检但不匹配历史静态门禁。
  **处理方法**：拒绝夹具改为只加载配置；5个宏移到各自条件块内紧接发射，非空计算行为不变。最终所有54次发射均受检。
- **报错现象**：历史 Step 4.2 在 T=1024、D=256、G=8、W=512 下分块与不分块相差 0.0009765625，逐比特门禁失败。
  **直接原因**：完整参考用 T 作为分组跨距，生产分块用 512；同样数学矩阵在当前 SDK 下产生不同 BF16 舍入。
  **处理方法**：完整参考改为面板优先存储，仍先真实产生全部 Q×T×S 分数且保持完整分配，再以与生产完全一致的 512 查询面板执行消费者；尾块复用已消费的首面板。独立 4.2 ops 重新通过后，从标准统一入口重新生成全部参考并重跑新门禁、双26轮和全历史。第一次独立诊断误用 --mode ops，实际接口为 --part ops；参数错误不算测试通过。已停止旧失败链，后续仅串行接受新结果。
- **报错现象**：历史 Step 4.1 在 513-Token Prefill 的 Ring/线性对照报 `ring/linear logits differ bitwise at decode step 0`。
  **直接原因**：共享层末尾查询裁剪后 T=1，但 Prefill 尚未完成；旧参考路径只按 T=1 判断 Decode，错误缩短线性参考的 KV 范围，与仍保留完整 Prefill 瞬态的 Ring 不同。
  **处理方法**：`gemma4_kv_cache.cpp` 与线性参考读取条件同时要求 `current_seq_len_>0`，明确区分 Prefill 与 Decode。独立全套缓存检查和文本20/20预检通过，再重新执行物理26轮及完整历史链；没有删除原断言。
- **报错现象**：Step 2.2 数值项全部通过，但旧静态正则在第一个右大括号处截断，误把有参数校验条件的 wrapper 判为没有受检宏。
  **直接原因**：clang-format 将无大括号的 throw 条件加上大括号，改变旧测试的文本解析范围，未改变程序语义。
  **处理方法**：恢复两个参数校验条件的等价单句写法，保留原静态断言。重建前后扩展 SHA-256 完全相同：`b9242b1f90aa14b5ac53b9baa349249f625d89f6ef40b10fb496eee508029830`。统一脚本新增受该二进制相等性、各报告时间戳和原 PASS 标记保护的断点续跑：真实重跑 Step 2.2、3.1、1.2，其余已完成测试执行原脚本未修改的最终验收块；所有原断言都执行，不生成替代 PASS 结果。
- **报错现象**：改变短 QK 批次数、FP32/BF16 线性输出、文本 QK 的一般输出类型等多个诊断尝试没有消除分歧；一次本地补丁断言失败后误启动的原版本测试在加载时被中断。
  **直接原因**：这些假设没有改变实际首次差异所依赖的完整 SDK 跨距/转置布局；中断为主动停止无效重复任务，记录为 KeyboardInterrupt。
  **处理方法**：不采用无效改动作为结论，回到逐层和 SDK 调用证据，以上述最终布局修复验收；保留失败日志。

## **7. 下一步衔接**

- **已就绪的输出物**：原生全模态装载、设备 Scatter/ID 重映射、按配置启用的复合掩码、Prefill 编码一次与 C++ Decode、双塔工作区释放、54处受检发射、官方参考及统一六门禁入口、追加式完整日志。代码与日志提交到 `origin feat/gemma4-metax`，构建报告及失败证据保留在忽略目录并另做本机备份。
- **下一步计划**：进入用户指定的 Phase 6 / Step 6.1 前先核对任务、运行恢复脚本及 GPU 冒烟；对视觉四道分歧题保留 Top-5/ULP 科学归因。HPCC/Mars 因无 SDK 未执行；31B/26B-A4B 完整预训练推理未执行；通用引擎多模态适配和吞吐优化不在本步已验证能力中。历史 SDK 空地址异常未获内部根因，后续长压测仍需保留监测。

---

# **工作日志：Step 6.1 — 六路同前缀诊断、FP32 归因与实际缺陷修复**

## **1. 基本信息**

| 字段 | 内容 |
| ---- | -------------------------------------- |
| 所属阶段 | Phase 6（对应里程碑 M14.5） |
| 执行状态 | 已完成；数值归因五项门禁 PASS，严格逐 Token 检查仍为 RC=1 |
| 运行环境 | x86_64 / MetaX C550，板上 65536 MiB、SDK 可见 65120 MiB、Wavefront=64 / MACA 3.10.2.6 / mxcc 1.0.0，-x maca / Python 3.12.11 / PyTorch 2.10.0+metax3.10.2.6 / Transformers 5.24.1 / ABI=1 |
| 前置依赖 | Step 5.3（确认已满足）；开始提交 f1400f6804a840cd8bc59feb129eed5fce9e5ea6 |

## **2. 这一步干了什么（目标与结果摘要）**

本文的BF16和FP32分别是16位与32位浮点数格式。HF表示Transformers库提供的官方模型程序。PyTorch是本机的张量计算程序库。MACA是沐曦设备软件开发包，mxcc是其中的设备编译器。ABI是C++库之间使用的二进制接口约定。Token是分词器产生的词元整数编号。eager是显式执行注意力算子的实现方式，SDPA是框架提供的缩放点积注意力接口。Prefill处理整个输入前缀，Decode每次处理新增的一个Token。cos_sim是两个完整分数向量的余弦相似度。

- 新增离线诊断接口，导出同一教师前缀预测位置的 262144 维完整 Logits。Logits 是选词前每个词的数值分数。Teacher-Forced 表示每条路径都喂入相同的官方生成前缀。
- 实现六条主路径，另保留原始整矩阵 full 和流式 FP32 两条对照；报告同时保存 Top-5、全词表数值、Soft-Cap 前后结果和自动裁决。Soft-Cap 是限制 Logits 幅度的变换。
- 修复文本旋转位置编码初始化精度差异，新增环形 KV 缓存按逻辑时间顺序读取的设备视图；V22 从真实实现缺陷恢复为完整 16 Token 严格一致。KV 是注意力层保存的键和值张量。
- 七个诊断样本全部通过数值归因；当前四个视觉分歧为V06/V07/V15/V17，均有完整证据，confirmed_impl_bugs=0、unattributed_divergences=0。49题仍是45题严格一致，视觉数量仍为18/22：V22修复，V07新增分歧并完成取证。严格生成结果与数值归因分别记录。
- 如果不做本步，V22 的 2.08966064453125 ULP 真实实现偏差会继续存在，后续优化也无法区分实现问题、缓存问题和 BF16 舍入选词差异。ULP 是指定数值附近相邻可表示浮点数的间距。

## **3. 具体怎么干的（按执行顺序逐项记录）**

### **3.1 环境复核、原始失败证据与离线接口**

- **目的**：保留修复前证据，并隔离线上生成与离线全词表导出。
- **执行命令**：以下远端命令均先加载恢复脚本。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  git status --short
  cat AGENTS.md
  git diff --check
  bash scripts/gemma4/build_infinilm.sh > build/gemma4-step6.1/build-kv-probe-binding.log 2>&1
  python3 -u scripts/gemma4/diagnose_6way_teacher_forced.py --worker HF_FP32 --cases V07@3,V06@13,V15@7,V17@3,V22@13,V01@0,A_LONG_30S@7 --output build/gemma4-step6.1/fp32-current > build/gemma4-step6.1/HF_FP32-current.log 2>&1
  ```

- **涉及文件与改动说明**：`gemma4_for_causal_lm.hpp`、`gemma4_multimodal.cpp`、`gemma4_strict_decoder.hpp/.cpp`、`gemma4_decoder_bindings.cpp` 新增 `diagnostic_teacher_forced`、前后 Soft-Cap 快照、实际 forward 次数和只读探针。上述路径均位于 `csrc/models/gemma4/`。只在诊断开关开启时保存设备快照，并由离线接口执行完整 Device-to-Host 拷贝，即从显卡内存复制到主机内存。
- **关键参数与决策依据**：ABI=1；不替换定制 PyTorch；构建沿用 `--no-build-isolation --no-deps`。原生 FP32 导出只是 BF16 计算结果的精确展开，不表示原生引擎改成 FP32 计算。初始完整证据保留在 `build/gemma4-step6.1/initial/`。

修复前裁决如下，未覆盖或删除：

| 用例 | 原生选词 | HF 选词 | FP32 选词 | FP32 Margin ULP | 初次裁决 |
| --- | --- | --- | --- | --- | --- |
| V06 | 56872 | 16829 | 16829 | 0.9691314697265625 | CACHE_BUG |
| V15 | 85351 | 83104 | 85351 | 8.908493041992188 | CACHE_BUG |
| V17 | 237716 | 237282 | 237716 | 0.180328369140625 | CACHE_BUG |
| V22 | 47710 | 237009 | 237009 | 2.08966064453125 | IMPL_BUG |

### **3.2 六路诊断、流式 FP32 与用户批准的计算顺序**

- **目的**：在相同输入、载荷和教师前缀下比较整词表，避免只比较前五个候选词。
- **执行命令**：统一入口实际执行以下诊断及测试命令。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  python3 -u scripts/gemma4/diagnose_6way_teacher_forced.py --streaming-fp32 --output build/gemma4-step6.1/final
  python3 -u tests/gemma4/test_step6_1_6way_diagnostics.py
  python3 -u scripts/gemma4/diagnose_6way_teacher_forced.py --aggregate-only --streaming-fp32 --strict --output build/gemma4-step6.1/final
  ```

- **涉及文件与改动说明**：`scripts/gemma4/diagnose_6way_teacher_forced.py` 新建独立进程执行器、全词表文件、显存采样、六路判据和 Markdown/JSON 报告；拒绝重复用例名，避免文件内同名张量被覆盖。`tests/gemma4/test_step6_1_6way_diagnostics.py` 重新读取完整张量计算指标，并核对当前每个分歧的步数、HF 词和原生词。
- **关键参数与决策依据**：默认七例为 `V06@13,V15@7,V17@3,V22@13,V01@0,V07@3,A_LONG_30S@7`。流式执行逐层搬运 CPU 权重，模型浮点计算在 GPU 执行；大词表按 65536 行分面板，大视觉序列 N>4096 按头串行，保留完整 Query/Key 几何。Embedding 仅暂存用到的权重行，实际查表与缩放在 GPU 执行。

显存采样循环每次等待100ms后调用 `mx-smi`，同时记录 `torch.cuda.max_memory_allocated()` 分配器峰值。板卡峰值为该采样过程的观测值；下文同时给出分配器字节数。

Margin按完整FP32分数计算：`M=max(abs(Lu),abs(Lv))`，`ULP_BF16(M)=2**(floor(log2(M))-7)`，`Margin_ULP=abs(Lu-Lv)/ULP_BF16(M)`；同时保存FP32自身前两名与完整Top-5。不是用BF16表中的舍入间距代替FP32裁决。

原始 cached/full 判据也会被官方 HF 自身的矩阵行数变化触发；无缓存独立 GEMM 已复现 BF16 末位差异。GEMM 是矩阵乘法程序。用户明确批准路径⑥使用“单次全前缀重算，逐层固定为原 Prompt 块＋逐 Token 前缀块”。它重算全部层和 KV，不调用增量 Decode，不导入过去 KV。实测 full 只调用一次 forward，cached 调用 1+t 次。原始整矩阵 `InfiniLM_BF16_full_raw` 单独保存，失败仍为 FAIL，阈值未放宽。

### **3.3 旋转位置编码与环形缓存读取修复**

- **目的**：根治 V22 实现偏差，并使长音频缓存读取保持逻辑时间顺序。
- **执行命令**：修复后的构建、整表回归及缓存原语回归由统一验收入口实际执行。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/validate_step6_1.sh > build/gemma4-step6.1/validation-20270102-final.log 2>&1
  ```

- **涉及文件与改动说明**：`gemma4_strict_decoder.cpp` 原先使用主机标量 `pow/sin/cos` 初始化 RoPE；RoPE 是根据 Token 位置旋转 Query 和 Key 的位置编码。现使用已安装 `libtorch_cpu.so` 的 SLEEF 向量幂函数初始化配置频率，再由 `kernels/gemma4_dense_kernels.h/.maca` 中 `dense_prepare_rope` 在 GPU 计算三角函数并按 RNE 写回 BF16。SLEEF 是该库导出的向量数学程序，RNE 是最近偶数舍入。主机只初始化配置频率，不执行激活张量回退。
- `kernels/gemma4_cache_kernels.h/.maca` 新增 `cache_read_chronological`，同时重排 K、V 和绝对位置；物理 Ring 存储保持固定大小。Ring 是循环复用固定槽位的缓存结构。`gemma4_eager_attention.hpp/.cpp` 为视图复用现有 FP32 分数工作区尾部；`gemma4_memory_plan.cpp` 按最大实际占用规划，`gemma4_memory.cpp` 与绑定更新审计字段。没有按查询头复制 KV。
- **关键参数与决策依据**：频率误差定位到 global D512/theta=1e6 的索引29和 sliding D256/theta=1e4 的索引111，各为 1 FP32 ULP；实现没有硬编码这两个索引或模型名。依据 CPU 能力选择 AVX512/AVX2，并读取 `ATEN_CPU_CAPABILITY`。本机使用AVX512，已验证容量512/2048/4096、两类层全部 10,223,616 个 BF16 sin/cos 值逐比特一致；AVX2选择路径未单独实测。初始化需要能加载现有 `libtorch_cpu.so` 及其SLEEF符号，缺失时显式报错。
- E2B 时间顺序 KV 视图为 526336 B（含位置表），与分数工作区共用同一次分配；总峰值不再重复加子视图。长音频目标步恢复官方 Top-5，完整生成恢复 24/24 Token。

### **3.4 七例六路取证与全量回归**

- **目的**：验证所有当前分歧都有定量归因，且旧功能、线上拷贝量和显存没有回归。
- **执行命令**：`validate_step6_1.sh` 无续跑参数调用 `validate_step5_3.sh`，后者递归执行全部历史入口；未使用旧 PASS 替代执行。另实际运行严格检查，子进程退出码保存为 `strict-returncode.json` 中的 1。

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/validate_step5_3.sh > build/gemma4-step6.1/history.log 2>&1
  mx-smi > build/gemma4-step6.1/after-smi.log
  git -C third_party/InfiniCore status --porcelain
  git submodule foreach --recursive 'test -z "$(git status --porcelain)"'
  ```

- **涉及文件与改动说明**：新增 `scripts/gemma4/validate_step6_1.sh`，保存基础冒烟、构建、八条独立路径、全量历史和显存记录；报告生成到 `artifacts/diagnostics/m14_5_divergence_audit_report.md` 及同名 JSON。`worklogs/WORKLOG.md` 追加本节并更新目录，不新建独立 Step 日志。`.gitignore` 已有 `!/scripts/gemma4/*.sh`，无需多余修改。
- **关键参数与决策依据**：内部 cos>0.99998、间距差<1 ULP；原生与官方 eager cos>0.9999；流式与整模 FP32 cos>0.999999、max_abs<1e-4；FP32 Margin<=2 ULP，或 FP32 自身选择原生词。全部保持原阈值。

第一次完整入口在历史压力测试第4轮 V07 失败。其原生重复输出与预热结果完全一致，但与 HF 不同；失败日志与已完成轮次保存为 `stress-real-V07-strict-failure.log/.json`。用户随后明确批准：560软Token预算压力档由V07改为同预算、实测严格一致的V08，仍执行26轮、相同容量切换、严格HF断言和显存门禁。两者实际图像软Token数分别为529和540，均须在512容量下受控拒绝后切至2048执行。V07继续保留在全部端到端用例与六路审计中，严格FAIL不改写。`tests/gemma4/test_step5_3_multimodal_e2e.py` 仅修改该压力档样本选择及说明，没有删除断言。批准后重新执行完整统一入口。

最终同前缀裁决：

| 用例@步 | HF词 | 原生词 | FP32词 | FP32 Lu / Lv | Margin ULP | cached/full max_abs | 最终裁决 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V06@13 | 16829 | 56872 | 16829 | 22.153146743774414 / 22.032007217407227 | 0.9691162109375 | 0.0 | BF16_NARROW_MARGIN |
| V15@7 | 83104 | 85351 | 85351 | 14.849915504455566 / 15.406696319580078 | 8.908493041992188 | 0.0 | BF16_NARROW_MARGIN |
| V17@3 | 237282 | 237716 | 237716 | 19.714107513427734 / 19.736648559570312 | 0.180328369140625 | 0.0 | BF16_NARROW_MARGIN |
| V22@13 | 237009 | 237009 | 237009 | 17.263591766357422 / 17.263591766357422 | 0.0 | 0.0 | STRICT_MATCH |
| V01@0 | 18518 | 18518 | 18518 | 20.820314407348633 / 20.820314407348633 | 0.0 | 0.0 | STRICT_MATCH |
| V07@3 | 237716 | 237282 | 237716 | 19.847505569458008 / 19.759008407592773 | 0.707977294921875 | 0.0 | BF16_NARROW_MARGIN |
| A_LONG_30S@7 | 16829 | 16829 | 37250 | 23.16738510131836 / 23.16738510131836 | 0.0 | 0.0 | STRICT_MATCH |

全词表余弦与内部间距检查：

| 用例 | cos⑤⑥ | cos⑤④ | cos⑤② | cos⑤① | ⑤⑥最大绝对差 | 内部间距差ULP |
| --- | --- | --- | --- | --- | --- | --- |
| V06 | 0.9999999999999998 | 0.9999915951061272 | 0.9999860776747518 | 0.999988192170311 | 0.0 | 0.0 |
| V15 | 1.0000000000000002 | 0.9999945977982525 | 0.9999953959845519 | 0.9999913986596198 | 0.0 | 0.0 |
| V17 | 0.9999999999999999 | 0.999992900979983 | 0.9999932858969008 | 0.9999938196343545 | 0.0 | 0.0 |
| V22 | 1.0 | 0.9999906811319463 | 1.0 | 0.9999841220333221 | 0.0 | 0.0 |
| V01 | 1.0000000000000002 | 1.0000000000000002 | 1.0000000000000002 | 0.9999881131142128 | 0.0 | 0.0 |
| V07 | 1.0000000000000002 | 0.9999937995993665 | 0.9999932371304905 | 0.9999936354263046 | 0.0 | 0.0 |
| A_LONG_30S | 0.9999999999999998 | 0.9999564903716878 | 0.9999999999999998 | 0.999917165686431 | 0.0 | 0.0 |

下表每个路径单元均列出完整 Top-5；顺序对应的分数同时列出。①整模FP32，②HF缓存BF16，③HF整段SDPA，④HF整段eager，⑤原生缓存BF16，⑥用户批准的固定顺序全量重算。

**V06@13：六路完整 Top-5**

| 路径 | 选中ID | Top-5 Token ID | 对应 Logits |
| --- | --- | --- | --- |
| HF_FP32 | 16829 | 16829, 56872, 115010, 113799, 236770 | 22.153146743774414, 22.032007217407227, 18.97789764404297, 17.821605682373047, 17.596920013427734 |
| HF_BF16_cached | 16829 | 16829, 56872, 115010, 236770, 113799 | 22.25, 22.25, 19.25, 18.0, 18.0 |
| HF_BF16_full_sdpa | 56872 | 56872, 16829, 113799, 236770, 115010 | 22.875, 21.125, 19.75, 19.125, 17.75 |
| HF_BF16_full_eager | 56872 | 56872, 16829, 115010, 113799, 236770 | 22.25, 22.125, 19.125, 17.875, 17.75 |
| InfiniLM_BF16_cached | 56872 | 56872, 16829, 115010, 236770, 113799 | 22.25, 22.125, 19.125, 17.875, 17.875 |
| InfiniLM_BF16_full | 56872 | 56872, 16829, 115010, 236770, 113799 | 22.25, 22.125, 19.125, 17.875, 17.875 |

**V15@7：六路完整 Top-5**

| 路径 | 选中ID | Top-5 Token ID | 对应 Logits |
| --- | --- | --- | --- |
| HF_FP32 | 85351 | 85351, 83104, 149826, 127294, 61738 | 15.406696319580078, 14.849915504455566, 14.793413162231445, 11.389972686767578, 10.457618713378906 |
| HF_BF16_cached | 83104 | 85351, 83104, 149826, 127294, 61738 | 15.0, 15.0, 15.0, 11.6875, 10.25 |
| HF_BF16_full_sdpa | 1018 | 1018, 83104, 149826, 32742, 117275 | 17.75, 17.25, 13.875, 13.625, 12.5625 |
| HF_BF16_full_eager | 85351 | 149826, 85351, 83104, 127294, 61738 | 15.125, 15.125, 14.9375, 11.625, 10.3125 |
| InfiniLM_BF16_cached | 85351 | 85351, 149826, 83104, 127294, 61738 | 15.125, 14.9375, 14.875, 11.5, 10.1875 |
| InfiniLM_BF16_full | 85351 | 85351, 149826, 83104, 127294, 61738 | 15.125, 14.9375, 14.875, 11.5, 10.1875 |

**V17@3：六路完整 Top-5**

| 路径 | 选中ID | Top-5 Token ID | 对应 Logits |
| --- | --- | --- | --- |
| HF_FP32 | 237716 | 237716, 237282, 168349, 239079, 21181 | 19.736648559570312, 19.714107513427734, 9.008291244506836, 7.946086883544922, 7.668277263641357 |
| HF_BF16_cached | 237282 | 237716, 237282, 168349, 239079, 21181 | 19.75, 19.75, 9.1875, 7.96875, 7.75 |
| HF_BF16_full_sdpa | 237282 | 237282, 237716, 168349, 237967, 239079 | 20.25, 20.0, 8.125, 7.75, 7.625 |
| HF_BF16_full_eager | 237716 | 237716, 237282, 168349, 239079, 21181 | 19.75, 19.625, 8.875, 7.96875, 7.75 |
| InfiniLM_BF16_cached | 237716 | 237716, 237282, 168349, 239079, 21181 | 19.75, 19.625, 8.9375, 8.0625, 7.625 |
| InfiniLM_BF16_full | 237716 | 237716, 237282, 168349, 239079, 21181 | 19.75, 19.625, 8.9375, 8.0625, 7.625 |

**V22@13：六路完整 Top-5**

| 路径 | 选中ID | Top-5 Token ID | 对应 Logits |
| --- | --- | --- | --- |
| HF_FP32 | 237009 | 237009, 47710, 19436, 236743, 206414 | 17.263591766357422, 17.002384185791016, 16.83609390258789, 15.406912803649902, 14.06812572479248 |
| HF_BF16_cached | 237009 | 237009, 19436, 47710, 236743, 13289 | 17.375, 17.0, 17.0, 15.5, 14.25 |
| HF_BF16_full_sdpa | 237009 | 237009, 47710, 206414, 239061, 85351 | 17.625, 16.875, 16.5, 15.5625, 15.5 |
| HF_BF16_full_eager | 237009 | 237009, 19436, 47710, 236743, 206414 | 17.375, 17.0, 17.0, 15.5625, 14.25 |
| InfiniLM_BF16_cached | 237009 | 237009, 19436, 47710, 236743, 13289 | 17.375, 17.0, 17.0, 15.5, 14.25 |
| InfiniLM_BF16_full | 237009 | 237009, 19436, 47710, 236743, 13289 | 17.375, 17.0, 17.0, 15.5, 14.25 |

**V07@3：六路完整 Top-5**

| 路径 | 选中ID | Top-5 Token ID | 对应 Logits |
| --- | --- | --- | --- |
| HF_FP32 | 237716 | 237716, 237282, 168349, 239079, 237967 | 19.847505569458008, 19.759008407592773, 8.518738746643066, 8.507259368896484, 7.3896074295043945 |
| HF_BF16_cached | 237716 | 237716, 237282, 239079, 168349, 237967 | 19.875, 19.75, 8.4375, 8.3125, 7.3125 |
| HF_BF16_full_sdpa | 237282 | 237282, 237716, 239079, 237967, 168349 | 20.25, 19.875, 9.75, 9.5625, 9.1875 |
| HF_BF16_full_eager | 237282 | 237282, 237716, 239079, 168349, 237967 | 19.875, 19.875, 8.4375, 8.375, 7.40625 |
| InfiniLM_BF16_cached | 237282 | 237282, 237716, 168349, 239079, 237967 | 19.875, 19.875, 8.5, 8.4375, 7.40625 |
| InfiniLM_BF16_full | 237282 | 237282, 237716, 168349, 239079, 237967 | 19.875, 19.875, 8.5, 8.4375, 7.40625 |

流式等价性及原始 full 对照：

| 样本 | 流式/整模 cos | 流式 max_abs | raw full cos | raw 间距差 ULP | 原判据 |
| --- | --- | --- | --- | --- | --- |
| V06 | 0.9999999999999234 | 1.049041748046875e-05 | 0.9999769725420591 | 2.0 | FAIL |
| V15 | 0.9999999999999266 | 0.0 | 0.9999953168294529 | 3.0 | FAIL |
| V17 | 0.9999999999999181 | 0.0 | 0.9999927669981736 | 1.0 | FAIL |
| V22 | 0.9999999999999312 | 0.0 | 0.9999906811319463 | 0.0 | PASS |
| V01 | 0.9999999999999323 | 0.0 | 1.0000000000000002 | 0.0 | PASS |
| V07 | 0.9999999999999242 | 0.0 | 0.999993856939595 | 1.0 | FAIL |
| A_LONG_30S | 0.9999999999999304 | 0.0 | 0.9999564903716878 | 1.0 | FAIL |

### **3.5 压力阻塞、设备故障与平台恢复后的重测**

- **目的**：保留失败现场，在设备恢复后重新执行同一负载，不将旧报告替代为通过。
- **执行命令**：此前两次完整入口、独立SDK失败、调试器失败的命令和输出保留在同目录证据包中。本次实际执行：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  timeout -k 3s 20s build/gemma4-step6.1/sdk_execution_probe > build/gemma4-step6.1/continue-sdk-probe.log 2>&1
  GEMMA4_SYNC_DEBUG=0 LD_PRELOAD="$PWD/build/gemma4-step6.1/libruntime_call_trace.so:$PWD/build/gemma4-step5.3/libmultimodal_copy_guard.so" timeout -k 5s 600s python3 -u build/gemma4-step6.1/stress_profile_wrapper.py > build/gemma4-step6.1/stress-runtime-trace-20270102.log 2>&1
  bash scripts/gemma4/validate_step6_1.sh > build/gemma4-step6.1/validation-20270102-final.log 2>&1
  ```

- **涉及文件与改动说明**：`build/gemma4-step6.1/runtime_call_trace.cpp`及其调试动态库记录超过5秒的MACA API调用，`stress_profile_wrapper.py`每90秒输出Python调用栈；都只用于离线排查，不进入生产代码。源码本次恢复后未因设备错误增加不明原因的补丁。
- **关键参数与决策依据**：第二次完整入口在压力第7轮V03、执行容量512时卡住，已完成6轮；重放又在第12轮V03、16拒绝后改512时卡住，已完成11轮。主线程为`mxos_schedule_timeout`，GPU利用率0%。只终止了自己的进程171311和175935，保留原始日志、已完成结果和原生栈。

随后独立Torch BF16填充也报非法指令，运行时错误715；纯SDK控制API与整数41的主机/设备拷贝正常，但不加载Torch/InfiniLM的新编译单元素核仍无法发射，底层`/dev/mxcd` ioctl `0xc0b84b02`报`errno=62 (Timer expired)`，`mxkwCreateQueueBlock`失败、code4104，发射返回RC2。板卡仅860 MiB且无GPU进程，显存归零不代表设备可计算。容器内温复位`mx-smi -i 0 --reset --yes`返回RC5：`Sysfs write error: Read-only file system`。用户第一次反馈重启后，纯SDK和Torch仍失败；这些结果未删除。

容器无CAP_SYS_PTRACE、ptrace_scope=1，采样同级进程和读取内核栈被拒绝；加装`py-spy 0.4.4 --no-deps`后，改由采样器启动子进程，记录76个样本停在`kmtIoctl(libmxkw.c:65)`，更上层展开不完整。采样器在子进程被终止后返回0，不计为压力PASS。运行时跟踪库首次因`mcMalloc`重载编译失败；显式指定函数指针后编译成功。失败编译后缺失预加载库的运行也保留为FAIL，不当作成功跟踪。未修改安全策略或sysfs挂载。

2027-01-02重新连接后，同一独立SDK核返回42、全部RC0；Torch版本仍2.10.0+metax3.10.2.6，ABI1，16×16 BF16矩阵乘法返回16.0。平台具体采用何种硬件或驱动恢复动作未获得证据，不编造恢复原因。成功加载运行时跟踪库的26轮压力全部完成，HF严格一致、原生重复一致、最大D2H8 B，没有记录到超过5秒的API阻塞。随后不加载调试库重新执行完整Step6.1入口并取得本节门禁结果。

此前阻塞的最初触发原因未确定；当前结论是设备计算能力恢复、同负载与全套回归重测通过，不能写成已证实硬件损坏或已经根治某个未经定位的驱动缺陷。保留该限制与最小纯SDK复现，后续若复发须先做设备探针。

### **3.6 官方与原生视觉参考的进程隔离**

- **目的**：修正历史视觉精度测试中官方与原生BLAS在同一MACA进程交替执行导致的运行故障，保留原始精度和输入覆盖。
- **执行命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  GEMMA4_SYNC_DEBUG=1 CUDA_LAUNCH_BLOCKING=1 LD_PRELOAD="$PWD/build/gemma4-step6.1/libruntime_call_trace.so:$PWD/build/gemma4-step5.1/libvision_copy_guard.so" timeout -k 5s 300s python3 -u build/gemma4-step6.1/vision_stage_probe.py > build/gemma4-step6.1/vision-stage-probe-20270102.log 2>&1
  GEMMA4_SYNC_DEBUG=0 LD_PRELOAD="$PWD/build/gemma4-step6.1/libruntime_call_trace.so:$PWD/build/gemma4-step5.1/libvision_copy_guard.so" timeout -k 5s 180s python3 -u build/gemma4-step6.1/vision_stage_probe.py > build/gemma4-step6.1/vision-stage-async-probe-20270102.log 2>&1
  GEMMA4_SYNC_DEBUG=0 LD_PRELOAD="$PWD/build/gemma4-step5.1/libvision_copy_guard.so" timeout -k 5s 300s python3 -u tests/gemma4/test_step5_1_vision_tower.py --mode real > build/gemma4-step6.1/vision-isolated-production-serial-context.log 2>&1
  ```

- **涉及文件与改动说明**：`tests/gemma4/test_step5_1_vision_tower.py`新增`real_reference`，在独立官方子进程重新计算23组完整特征、塔输出、预处理像素和位置。子进程退出后，父进程才初始化GPU并运行原生路径，逐元素核对同一输入，再执行原有两个cos>0.9999、V01 Golden、标量数448、零D2H、工作区上限等断言。`all`入口按独立子进程顺序调用各模式。`scripts/gemma4/validate_step5_1.sh`增加参考文件新鲜度、23组覆盖和独立进程标记检查，原门禁未删除。
- **关键参数与决策依据**：本次完整入口第一次在旧Step5.1真实视觉测试V03之后再次挂起，GPU0%、主线程等待驱动。重放报告设备空地址0x0；阶段捕获确认HF第4组完成，原生N1260注意力在`vision_expand_scores`的`mcStreamSynchronize(nullptr)`等待。加5处QK/PV生产者同步仍失败，候选已全部撤回。只设GEMMA4_SYNC_DEBUG=1也失败，CUDA_LAUNCH_BLOCKING=1与同步调试同时开启才通过，这不作为正式配置。

独立官方进程和独立原生进程对同一23组完整特征均PASS。第一次接入子进程时父进程已预热GPU，与官方子进程形成两个同时存活的GPU上下文，出现DMA队列创建失败；因此将父进程初始化严格推迟至官方进程退出之后。此方式在默认异步配置、原copy guard下输出`REAL_VISION_PASS 23`与`STEP_5_1_REAL_PASS`。只有测试执行方式改变，GPU算子、权重、精度阈值、覆盖数量与断言保持。

该证据确认当前MACA环境下同进程交替官方与原生执行会复现故障；具体SDK内部状态未获定位，不能声称已修复SDK。生产代码未保留试验性同步补丁，六路诊断原本已采用路径进程隔离。原混合执行失败、空地址错误、调用栈和候选失败均保留。本次完整入口已从头重跑验证这套测试组织方式。

## **4. 文件变更清单**

| 文件路径 | 操作类型（新建/修改/删除） | 作用说明 |
| ----- | -------------- | ---- |
| `csrc/models/gemma4/gemma4_for_causal_lm.hpp` | 修改 | 声明离线教师强制接口 |
| `csrc/models/gemma4/gemma4_multimodal.cpp` | 修改 | 同前缀执行、作用域诊断开关和离线导出 |
| `csrc/models/gemma4/gemma4_strict_decoder.hpp` | 修改 | 诊断状态、执行计数与工作区审计 |
| `csrc/models/gemma4/gemma4_strict_decoder.cpp` | 修改 | RoPE 初始化修复、时间顺序读取、独立全量重算和快照 |
| `csrc/models/gemma4/gemma4_decoder_bindings.cpp` | 修改 | Python 诊断、RoPE 表和 KV 原语绑定 |
| `csrc/models/gemma4/gemma4_eager_attention.hpp` | 修改 | 辅助工作区接口 |
| `csrc/models/gemma4/gemma4_eager_attention.cpp` | 修改 | 对齐并复用分数工作区尾部 |
| `csrc/models/gemma4/gemma4_memory_plan.cpp` | 修改 | 纳入 Decode 分数与 KV 视图最大占用 |
| `csrc/models/gemma4/gemma4_memory.cpp` | 修改 | 释放时清除视图审计值 |
| `csrc/models/gemma4/kernels/gemma4_cache_kernels.h` | 修改 | 声明时间顺序读取 |
| `csrc/models/gemma4/kernels/gemma4_cache_kernels.maca` | 修改 | 受检设备重排核 |
| `csrc/models/gemma4/kernels/gemma4_dense_kernels.h` | 修改 | 声明设备 RoPE 初始化 |
| `csrc/models/gemma4/kernels/gemma4_dense_kernels.maca` | 修改 | GPU 三角函数与 BF16 写回 |
| `scripts/gemma4/diagnose_6way_teacher_forced.py` | 新建 | 六路、raw full 和流式 FP32 取证 |
| `scripts/gemma4/validate_step6_1.sh` | 新建 | 统一五项验收入口 |
| `tests/gemma4/test_step6_1_6way_diagnostics.py` | 新建 | 全词表、表精度、KV 原语和覆盖验收 |
| `tests/gemma4/test_step5_1_vision_tower.py` | 修改 | 独立官方参考子进程、完整张量校验、延迟父GPU初始化 |
| `scripts/gemma4/validate_step5_1.sh` | 修改 | 新参考文件新鲜度与23组覆盖检查 |
| `tests/gemma4/test_step5_3_multimodal_e2e.py` | 修改 | 按用户批准将560预算压力档由V07换为V08，保留全部严格断言 |
| `worklogs/WORKLOG.md` | 修改 | 单文件追加日志与提交目录 |

## **5. 验收测试与定量门禁核对**

- **验证命令**：

  ```bash
  cd /data/InfiniLM && source scripts/gemma4/env_setup.sh
  bash scripts/gemma4/validate_step6_1.sh > build/gemma4-step6.1/validation-20270102-final.log 2>&1
  python3 -u tests/gemma4/test_step6_1_6way_diagnostics.py
  git diff --check
  ```

- **门禁核对表**：

| 序号 | 验收项 | 目标标准 | 实测结果（附关键原始输出） | 结论 |
| -- | --- | ---- | ------------- | ----------- |
| 1 | 流式 FP32 等价性与显存 | cos>0.999999，max_abs<1e-4，峰值<4096 MiB | 本轮七例最差 max_abs=1.049041748046875e-05；流式3512 MiB、整模30963 MiB；Torch峰值2186071552 B | PASS |
| 2 | 内部缓存自洽 | cos>0.99998，间距差<1 ULP | 七例262144维 cached/full 全部max_abs=0、间距差=0；full forward=1，cached=1+t | PASS |
| 3 | 双零归因与覆盖 | 覆盖49题中的全部非全等题；缺陷=0、未归因=0 | STEP_6_1_DIAGNOSTICS_PASS 7 confirmed_impl_bugs=0 unattributed_divergences=0；严格检查实际RC=1 | PASS |
| 4 | 热路径、静态检查与历史 | D2H单次<=8 B、禁用项0、发射100%受检、全部历史通过 | 文本20/20、视觉18/22、音频5/5、混合2/2；D2H与静态原始计数见下文；STEP_5_3_ALL_6_GATES_PASS | PASS |
| 5 | 显存归零 | 860 MiB，偏差<=2 MiB | 初始860 MiB，退出860 MiB，偏差0 MiB；STEP_6_1_ALL_5_GATES_PASS | PASS |

历史验收汇总（本轮新执行结果）：

```json
{
  "step6_1": {
    "gates": {
      "streaming_fp32_equivalence_and_memory": "PASS",
      "cached_full_consistency": "PASS",
      "complete_attribution": "PASS",
      "hot_path_static_and_full_history": "PASS",
      "memory_cleanup": "PASS"
    },
    "strict_returncode": 1,
    "baseline_mib": 860,
    "after_exit_mib": 860
  },
  "step5_3": {
    "vision_matches": 18,
    "vision_cases": 22,
    "vision_min_cos": 0.9999631034489376,
    "audio_matches": 5,
    "mixed_matches": 2,
    "full_history_text20": 20,
    "launch_sites": 56,
    "checked_launch_sites": 56,
    "baseline_mib": 860,
    "after_exit_mib": 860,
    "physical_pretrained_weights": false
  },
  "history": {
    "1.1": {
      "status": "PASS",
      "gates": 4,
      "baseline_mib": 860,
      "after_exit_mib": 860
    },
    "1.2": {
      "status": "PASS",
      "gates": 5,
      "baseline_mib": 860,
      "after_exit_mib": 860
    },
    "2.1": {
      "status": "PASS",
      "gates": 5,
      "baseline_mib": 860,
      "after_exit_mib": 860
    },
    "2.2": {
      "status": "PASS",
      "gates": 5,
      "baseline_mib": 860,
      "after_exit_mib": 860
    },
    "3.1": {
      "status": "PASS",
      "gates": 5,
      "baseline_mib": 860,
      "after_exit_mib": 860
    },
    "3.2": {
      "status": "PASS",
      "gates": 5,
      "baseline_mib": 860,
      "after_exit_mib": 860
    },
    "4.1": {
      "status": "PASS",
      "gates": 6,
      "baseline_mib": 860,
      "after_exit_mib": 860
    },
    "4.2": {
      "status": "PASS",
      "gates": 6,
      "baseline_mib": 860,
      "after_exit_mib": 860
    },
    "4.3": {
      "status": "PASS",
      "gates": 6,
      "baseline_mib": 860,
      "after_exit_mib": 860
    },
    "5.1": {
      "status": "PASS",
      "gates": 6,
      "baseline_mib": 860,
      "after_exit_mib": 860
    },
    "5.2": {
      "status": "PASS",
      "gates": 6,
      "baseline_mib": 860,
      "after_exit_mib": 860
    },
    "5.3": {
      "status": "PASS",
      "gates": 6,
      "baseline_mib": 860,
      "after_exit_mib": 860
    }
  },
  "static_and_copy": {
    "max_normal_d2h_bytes": 8,
    "cpu_device_references": 0,
    "model_name_matches": 0,
    "launches": 56,
    "checked_launches": 56,
    "real_stress_rounds": 26,
    "physical_stress_rounds": 26,
    "physical_static_mib": 60997
  }
}
```

## **6. 遇到的问题与解决记录**

- **报错现象**：初次 V06/V15/V17 被判 CACHE_BUG，V22 被判 IMPL_BUG；V22 的 FP32 Margin=2.08966064453125 ULP。
- **直接原因**：缓存和整矩阵计算同时改变矩阵几何，SDK 的 BF16 舍入随行数变化；V22 另有 RoPE 配置幂与三角函数初始化顺序不符。
- **处理方法**：保留初次全部张量与报告；通过相同 Q/K/V 输入确认原生 attention 在所测点逐元素一致，再定位 RoPE 表并修复。按用户批准的独立固定顺序 full 验收；raw full 失败单独保留。V22 全16 Token恢复一致，不能把初次缺陷追溯改写为窄间距。

- **报错现象**：只修 RoPE 后，视觉一度20/22，但音频降为4/5，A_LONG_30S@7分歧，端到端进程RC=1。
- **直接原因**：旋转编码对齐后，环形物理槽位读取的归约顺序与官方逻辑时间顺序仍不同；该差异可能从较早 Decode 步进入后续层 KV。单独使用 HF Layer3@7 相同 Q/K/V 的反事实恰好仍量化为零差异，不能将该单次实验写成非零复现。
- **处理方法**：保留失败结果；改为逻辑时间顺序设备读取视图，完整模型目标步Top-5恢复一致，长音频24/24恢复、音频5/5。原语单测覆盖三组窗口/头数/维度及负位置屏蔽。未宣称已经在那个单次反事实定位到非零差异。

- **报错现象**：流式初版对官方直接访问 PAD 权重行处理不完整；按 Query 分块的版本在 V22 超过1e-4门禁。
- **直接原因**：直接权重访问绕过普通 Embedding forward；Query 分块改变矩阵计算几何。
- **处理方法**：支持按需搬运直接读取的权重行；长视觉改为按头串行，保留整段Query/Key几何。保留 `streaming-query-panel-failure.*`，最终七例全部通过，峰值3512 MiB。

- **报错现象**：规范化为固定 Decode 几何的 RMS 和固定 batch16 的线性层实验未同时通过严格门禁；一个微测错误地假定已有桥接接口支持隐式 batch 广播，出现部分未初始化输出。
- **直接原因**：实验改变生产计算几何；微测没有按接口契约显式提供批次维及零步长权重视图。
- **处理方法**：撤回上述生产实验，不把未通过候选当成修复；修正微测输入契约。GELU 和 Soft-Cap 各65280个有限BF16输入、真实线性算子与相同QKV隔离证据均留档，不添加无依据补丁。

- **报错现象**：远端无 `rg`，初版采样器导入不存在的 `smi_mib`，初版原生 worker 调用不存在的 `trim_multimodal`。
- **直接原因**：环境工具与既有接口名称不符。
- **处理方法**：搜索改用 `grep/find`；显存直接解析 `mx-smi`；使用实际 `trim_memory(True)` 后完整重跑，不接受部分运行作为通过。

- **报错现象**：本轮第一次全量历史入口在 `stress generation differs from HF` 断言处RC=1，样本为V07，第4轮。
- **直接原因**：原压力测试固定选V07且要求HF严格全等；V07现在是已取证的0.707977294921875 ULP窄间距样本，不能将数值归因通过替代该断言。
- **处理方法**：保存原失败；取得用户明确批准后，同560预算改用V08，压力轮数、容量切换、HF严格断言、拷贝量和显存门禁均保留。V07继续全套端到端和六路审计，严格RC=1保留；重新运行完整入口。

- **报错现象**：压力两次驱动等待，随后项目以外的纯SDK核与独立Torch基础运算都失败；容器温复位RC5。
- **直接原因**：可确认当时MACA计算队列创建超时与设备执行故障；初始触发原因未确定，详见3.5，不能用数值归因计数0掩盖历史运行故障。
- **处理方法**：保存现场并备份，等待平台侧恢复；2027-01-02先实测SDK42和Torch16，再带跟踪26轮、不带跟踪完整验收。恢复动作未获证据，不虚构驱动修复方法。

- **报错现象**：旧历史视觉测试再次挂起并出现空地址访问；父进程已使用GPU时启动官方子进程又出现DMA队列错误。
- **直接原因**：故障可在同进程交替官方/原生BLAS或重叠GPU上下文时复现；SDK内部机制未确定。
- **处理方法**：官方参考与原生测试采用严格顺序的独立进程，保留全部原始输入与精度断言，增加参考新鲜度核验；撤回无效同步候选，默认异步下23组通过，最后重新执行完整入口。

- **未执行项与边界**：无 HPCC/Mars SDK，未验证该栈；未下载31B真实权重，未进行31B预训练权重推理或31B流式峰值验收。历史31B视觉压力路径沿用已批准的合成权重，不能称为预训练精度验证。当前结论是E2B实测通过，不能宣称49/49逐Token全等。

## **7. 下一步衔接**

- **已就绪的输出物**：离线同前缀接口、六路及额外对照诊断器、完整张量证据、Markdown/JSON报告、流式FP32执行器、两项生产修复和统一验收脚本。完整证据位于 `build/gemma4-step6.1/`，构建产物及权重不加入Git。
- **下一步计划**：等待用户给出下一 Step；后续修改先运行基础GPU冒烟，保留当前四道窄间距分歧的严格RC=1，任何新增分歧重新按完整六路和FP32规则审计。

- **提交与远端验证**：本步源码和本日志共同提交为 `c0ea4f1b020e21781b7ab7793c61bd247b39deb8`，实际输出 `20 files changed, 1537 insertions(+), 80 deletions(-)`；首次推送已验证本地与远端完整SHA相同。随后以独立日志提交回填本目录，构建产物和权重未进入提交。实际执行：

  ```bash
  git commit -m "feat(gemma4): add six-way numerical diagnostics and reference isolation"
  git push origin feat/gemma4-metax
  git rev-parse HEAD
  git ls-remote origin refs/heads/feat/gemma4-metax
  ```
