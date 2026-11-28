# 部署到腾讯云 CloudStudio —— 分步操作手册

本文是把云端后端跑在腾讯云 **Cloud Studio** 上的完整步骤，包含**要放入哪些文件**、每步的
验证方式，以及已知的坑。

---

## 0. 先理解这台机器的性质

> **CloudStudio 是「带 GPU 的远程开发机」，不是常驻服务器。**
> 算力按「机时」计费，只要开着应用的 IDE 标签页就在消耗；**关掉全部 IDE 标签页约 10 分钟
> 后系统释放算力，服务随之停止。** 资源包用尽后不自动停，转按量付费继续扣绑定账号余额。

所以本方案的定位是：**训练/生成期间保持工作空间开着，跑完点「停止使用」**。

如果你要的是 7×24 在线的推理 API，见文末 §10。

---

## 1. 选规格

官方计费规格（2026-08 文档，购买前以[购买页](https://cloud.tencent.com/document/product/1039/131894)为准）：

| 规格 | 配置 | 显存 | 抵扣因子 | 单价 |
| --- | --- | --- | --- | --- |
| GPU T4 | 8 核 / 32G | 16 G | 1.2 机时/时 | 1.2 元/时 |
| GPU A10 | 20 核 / 116G | 24 G | 3.3 | 3.3 元/时 |
| GPU V100 | 8 核 / 40G | 32 G | 3.6 | 3.6 元/时 |
| GPU L40 | 48 核 / 192G | 48 G | 8 | 8 元/时 |
| GPU A800 | 124 核 / 1929G | 80 G | 14 | 14 元/时 |

对照本项目各基座的显存包络（`irodori_tts/desktop/base_models.py` 里的实测值）：

| 基座 | LoRA 训练（固定 + 每条录音） | 生成峰值 | 建议 |
| --- | --- | --- | --- |
| `v4.1-small` | 4.0 GiB + 1.0 GiB | 3.3 GB | **T4**，可开 batch 4~8 |
| `v4-large` | 13.5 GiB + 3.0 GiB | 13.1 GB | **A10** 起步，L40 更稳 |

### 关于 T4 的 bf16（容易误判，务必看）

T4 是 Turing 架构（计算能力 **7.5**），**没有原生 bf16**。但 `torch.cuda.is_bf16_supported()`
从 torch 2.x 起默认带 `including_emulation=True`：只要能在该设备上创建一个 bf16 张量就返回
`True`。所以 **T4 上这行会显示 `True`，但它只代表"能模拟"，不代表快**。

更关键的是：`train.py` 用的正是这个默认调用，因此 **T4 上不会回退 fp32**，训练会真的走
bf16 autocast 的模拟路径。后果是慢，不会报错。

| 卡 | 计算能力 | 原生 bf16 | 训练实际走向 |
| --- | --- | --- | --- |
| T4 | 7.5 | 否 | bf16 模拟（慢，不报错） |
| V100 | 7.0 | 否 | bf16 模拟（慢，不报错） |
| A10 | 8.6 | 是 | bf16 原生 |
| L40 | 8.9 | 是 | bf16 原生 |
| A800 | 8.0 | 是 | bf16 原生 |

**T4 上把 `batch_size` 设为 1**。要真正的 bf16 速度，选 A10 及以上。
`scripts/cloudstudio_check.sh` 会区分"原生"与"模拟"，并在模拟时给出提示。

---

## 2. 要放入工作空间的文件

### 2.1 最简做法：直接克隆仓库

仓库已包含全部所需文件，**根目录即应用根**：

```
https://github.com/zejiew/irodori-cloudtranin-v1
```

CloudStudio 创建应用时选 **「从 Git 仓库导入」**，粘贴上址即可。**不需要手工放任何文件。**

### 2.2 如果手工上传，这些是必须的

| 路径 | 必须？ | 作用 |
| --- | --- | --- |
| `irodori_tts/` 整个目录 | **必须** | 核心库 + 云端后端 + 桌面模块。**少了跑不起来** |
| `train.py` | **必须** | 服务端训练时作为子进程调用 |
| `configs/train_v4_small_lora.yaml` | **必须** | 训练配置模板（`training.py` 会读） |
| `pyproject.toml` | 必须 | 声明依赖与 `cloud` extra |
| `scripts/cloudstudio_start.sh` | **必须** | 启动脚本 |
| `scripts/cloudstudio_check.sh` | 建议 | 环境体检 |
| `scripts/fetch_models.py` | 建议 | 断点续传下载模型（见 §4.1，国内网络几乎必需） |
| `.vscode/preview.yml` | **必须** | CloudStudio 靠它启动服务、暴露端口 |
| `requirements.txt` | 建议 | 依赖清单备查 |
| `docs/` | 可选 | 文档 |
| `examples/` | 可选 | 示例音频（`training_page.py` 会引用 `examples/desktop`） |
| `infer.py`、`gradio_app*.py`、`prepare_manifest.py`、`quantize_checkpoint.py`、`convert_checkpoint_to_safetensors.py`、`irodori_cli.py`、`desktop_app.py`、`UPSTREAM_SOURCE.json`、`LICENSE`、`README.md` | 可选 | 桌面端/Gradio/命令行入口，服务端不需要 |
| `uv.lock` | 可选 | 若要 `uv sync` 复现环境才需要 |

`irodori_tts/` 内部结构（服务端会加载的）：

```
irodori_tts/
├── cloud/               ← 云端后端本体（server、runners、client、protocol…）
├── config.py            ← ModelConfig（runners 读 checkpoint 元数据用）
├── upstream.py          ← 定位 train.py / 配置的路径
├── task_control.py
└── desktop/
    ├── base_models.py   ← 基座注册表与架构匹配（无 Qt）
    ├── resources.py     ← 编解码器/水印资源规格
    ├── storage.py       ← read_json/write_json 等
    ├── messages.py      ← 报错文案
    └── model_files.py   ← 模型清单
```

> 这些 `desktop/` 模块**不依赖 PySide6**，可放心在服务器上 import（已实测）。

### 2.3 不要放进去的

| 排除项 | 原因 |
| --- | --- |
| `runtime/`（6.5 GB） | CUDA DLL 等二进制，最大单文件 866 MB |
| `resources/`（163 MB） | 已解包的 ASR 附加组件 |
| `package-manifest.json`（9 MB） | 打包残留的哈希清单，含上万条本机路径，无代码引用 |
| `.irodori-cloud-token` | 令牌，**绝不能进仓库** |
| `cloud-jobs/` | 运行时任务目录 |
| 任何 `*.safetensors` / `*.pt` / `*.pth` | 模型权重，另按 §4 解决 |

这些都已写进 `.gitignore`。

---

## 3. 创建并进入工作空间

1. 打开 <https://cloudstudio.net/>，登录。
2. **创建应用** → **从 Git 仓库导入** → 粘贴 §2.1 的地址（支持 GitHub/Gitee/GitLab 等）。
3. 创建后**选 GPU T4**（或按 §1 上表），等待工作空间启动、进入 IDE。
4. 绑定腾讯云账号：**首次绑定送 20 机时**，够试很多次。

---

## 4. 解决基座模型（三条路，按环境选）

先把一件事说清楚：**后端只需要一个基座和一个编解码器**，不是桌面端列表里的六项。

| 桌面端列表里的项 | 后端需要？ |
| --- | --- |
| **Irodori-TTS v4.1 Small**（3.51 GB） | ✅ **必须**（训练与生成都用它） |
| v4.1 Small: 低显存（921 MB） | ❌ 给 4 GB 显卡的生成变体 |
| v4.1 Small: 快速（3.10 GB） | ❌ 生成加速变体 |
| v4 Large / v4 Large 低显存 | ❌ 除非要训 Large |
| whisper-large-v3 等 ASR 模型 | ❌ 转写是桌面端的事 |

真正需要的是：

```
Aratako/Irodori-TTS-v4.1-Small            3.06 GB
  model.safetensors
  tokenizer/tokenizer.json
  tokenizer/tokenizer_config.json

Aratako/Semantic-DACVAE-Japanese-32dim     430 MB
  weights.pth        （仅生成需要；训练不需要）
```

服务端启动时按以下顺序找基座（`runners.BaseResolver`）：

| 顺序 | 方式 | 说明 |
| --- | --- | --- |
| 1 | `--base-map "v4.1-small=/path/to/model"` | 目录或 `.safetensors` 文件，**最快最省**，离线可用 |
| 2 | `--resources /path/to/data/resources` | 复用桌面数据目录已安装的基座 |
| 3 | Hugging Face | 首次使用时下载到 `~/.cache/irodori-cloud`（约 3 GB） |

### 4.1 国内网络必看：`peer closed connection` 断流

直连 Hugging Face 下载 3 GB 的 `model.safetensors` 时，常见这个报错：

```
peer closed connection without sending complete message body
(received 130729955 bytes, expected 349928289)
```

这是**连接中途被对方关闭**，不是磁盘或权限问题。`huggingface_hub` 自己的下载器遇到它会
整体失败，所以大文件永远下不完。服务端**支持 Range 续传**（返回 `206` + `Content-Range`），
但需要客户端主动分段。

本仓库带了一个续传脚本，专治这个：

```bash
# 只下后端需要的基座（默认写到 ./models）
python scripts/fetch_models.py --what base

# 连编解码器一起（生成用）
python scripts/fetch_models.py --what all

# 指定目录
python scripts/fetch_models.py --what base --dest ~/models
```

它的行为：

* 每次请求 4 MiB，**断一次只损失这一块**，下次从 `.part` 的末尾接着下（`Range: bytes=N-`）；
* 连续失败会退避重试，最多 40 次；**中途 Ctrl-C 也没关系，重跑同一条命令就是续传**；
* 实时显示百分比与速度；
* 文件下完后 `.part` 改名为正式文件，并报告总大小。

**镜像**：脚本读 `HF_ENDPOINT` 环境变量。若直连不稳，可换镜像：

```bash
HF_ENDPOINT=https://hf-mirror.com python scripts/fetch_models.py --what all
```

**代理**：脚本走标准 `HTTPS_PROXY` / `HTTP_PROXY`。

> 实测参考：本机直连约 0.5–1 MB/s 且频繁断流；用脚本续传后，一次 410 MB 的下载中途断了
> 一次、自动接上，最终 sha256 与仓库固定值完全一致。

### 4.2 下好之后怎么给服务端

```bash
bash scripts/cloudstudio_start.sh \
  --base-map "v4.1-small=$HOME/models/Irodori-TTS-v4.1-Small"
```

`--base-map` 给**目录**（里面有 `model.safetensors`）或直接给 `.safetensors` 文件都行。
`scripts/cloudstudio_start.sh` 会原样透传后面的参数。

**把模型放在工作空间里**（如 `~/models`），不要放在临时目录——工作空间重置会清掉。

> 编解码器不走 `--base-map`：它在生成时由 `RuntimeKey.codec_repo` 交给
> `DACVAECodec.load()`，会自己去 HuggingFace 缓存里找。所以**只训练不需要 codec**；
> 要生成的话，把 `weights.pth` 也下到缓存，或确保那台机器能连 HuggingFace。

---

## 5. 装依赖（关键，别踩坑）

> **不要在工作空间里裸跑 `pip install -e ".[cloud]"`。**
> `pyproject.toml` 的 `dependencies` 里写的是 `torch>=2.10.0`，PyPI 默认给 **CPU 版**，
> 会**覆盖 GPU 模板自带的 CUDA 版 torch**。覆盖后 `torch.cuda.is_available()` 变 False，
> 训练和生成立刻报错。

正确做法：

```bash
# 1) 先体检，看缺什么
bash scripts/cloudstudio_check.sh
```

### 缺 `peft` / `torchdata`（训练必需，最常见）

这两个是 LoRA 训练的**硬依赖**，缺任何一个，`train.py` 起来几秒就退出，而服务端本身
一切正常（能启动、能生成、能接任务）——所以从后端日志上看不出问题。

两者的失败时机不同：

| 包 | 什么时候 import | 缺了的表现 |
| --- | --- | --- |
| `torchdata` | `train.py` **模块级**（第 24 行） | 启动即死，`ModuleNotFoundError` |
| `peft` | `apply_lora()` 内部（`irodori_tts/lora.py` 的 `_require_peft()`） | 走到约第 4209 行才死 |

> 因为 `torchdata` 先失败，**装完 `torchdata` 才会看到 `peft` 的报错**——别以为修好了，
> 两个都要确认。

```bash
python -m pip install "peft>=0.18.0" "torchdata>=0.11.0"
```

验证（用 `-m pip` 是为了保证装进跑服务的那个解释器）：

```bash
python3 -c "import importlib.util as u; print({n: bool(u.find_spec(n)) for n in ('peft','torchdata')})"
```

顺带把训练链其余可能缺的也装上：

```bash
python -m pip install dacvae datasets pyyaml wandb
```

> 不会碰 torch。若 pip 提示要升级 transformers 等，**先不要升**——transformers 被项目约束在
> `<6`，升级可能破坏兼容。

> 这两项现在由 `scripts/cloudstudio_start.sh` 启动时自动检查并补齐；装失败只告警、不阻塞
> 启动（生成不需要它们）。上面的手动命令用于工作空间里没有自动执行启动脚本、或想立刻
> 装好而不重启后端的情况。

### 只缺 web 层时

如果只有 fastapi / python-multipart / uvicorn 缺：

```bash
python -m pip install "fastapi>=0.110" "python-multipart>=0.0.9" "uvicorn>=0.29"
```

> 这一步其实**不用手动做**——`scripts/cloudstudio_start.sh` 启动时会自动检测并补装这三个包。

### 连 torch 都没有时（极少见）

GPU 镜像通常自带。若确实没有：

```bash
# 装与驱动匹配的 CUDA 版：https://pytorch.org/get-started/locally/
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# 再装项目其余依赖，但不要让它碰 torch
python -m pip install -e ".[cloud]" --no-deps
python -m pip install dacvae datasets huggingface-hub peft pyyaml safetensors \
    soundfile sentencepiece tqdm torchdata transformers
```

**验证 torch 仍是 CUDA 版**：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 期望类似：2.10.0+cu128 True
# 若显示 2.10.0+cpu，说明被覆盖了，按上面的 cu128 命令重装
```

### 补充：其实可以完全不装

已实测：**干净克隆 + `cd` 进仓库 + 直接 `bash scripts/cloudstudio_start.sh` 就能启动**，
因为 Python 会把当前目录加入 `sys.path`，`import irodori_tts` 直接生效。前提是镜像里已有
torch / transformers / safetensors / soundfile / huggingface-hub。但**训练仍需 `peft` 和
`torchdata`**——启动脚本会自己补这两项，所以通常不用管。

---

## 6. 启动后端

两种方式，任选其一：

### 方式 A：点 CloudStudio 的「运行」（推荐）

`.vscode/preview.yml` 已经配好，应用启动时会自动执行：

```yaml
apps:
  - port: 7863
    run: bash scripts/cloudstudio_start.sh
    root: ./
    name: Irodori TTS cloud backend
    mainPort: true
```

### 方式 B：在终端手动启动

```bash
bash scripts/cloudstudio_start.sh
```

（要指定基座：`bash scripts/cloudstudio_start.sh --base-map "v4.1-small=$HOME/models/Irodori-TTS-v4.1-Small"`）

### 启动成功的样子

终端会打印：

```
──────────────────────────────────────────────────────────────
 Irodori TTS cloud backend
   workspace : /home/... 
   jobs      : /home/.../irodori-cloud-jobs
   port      : 7863
   token     : xxxxxxxxxxxxxxxxxxxxxxxxx
   desktop   : https://<space-key>--7863.<region>.cloudstudio.club
 (paste that address and the token into Settings → Cloud backend)
──────────────────────────────────────────────────────────────
```

**把 `token` 和 `desktop` 这两行记下来**，下一步要用。

脚本做的事：

* 把 HF 缓存和模型放在 `$WORKSPACE/.cache/`（而不是家目录），工作空间重置不丢；
* **令牌只生成一次**，存 `$WORKSPACE/.irodori-cloud-token`（权限 600）。**不要每次换令牌**，
  否则桌面端保存的那份失效；
* 缺 web 三个包时自动补装；
* 监听 `0.0.0.0:7863`，并拼出预览 URL。

---

## 7. 拿到桌面端要填的地址

CloudStudio 的预览 URL 规则（官方文档）：

```
https://${X_IDE_SPACE_KEY}--${PORT}.${X_IDE_SPACE_REGION}.${X_IDE_SPACE_HOST}
```

即 `https://<32位空间ID>--7863.ap-shanghai2.cloudstudio.club` 这种形式。

三个要点：

1. **端口必须与服务实际监听一致**（7863）；
2. 服务必须监听 `0.0.0.0`（脚本已是），监听 `127.0.0.1` 外部访问不到；
3. 这个地址是 **HTTPS**，客户端自动处理，不用加参数。

> 如果启动日志显示的是 `http://127.0.0.1:7863`，说明 CloudStudio 没注入那三个环境变量。
> 此时到 IDE 的 **端口/预览** 面板里查 7863 对应的公网地址，手动填。

---

## 8. 在桌面端配置并验证

1. 打开桌面版 → **设置 → 云端后端**。
2. 打开开关。
3. 服务器地址：填 §7 的 `https://...` 地址。
4. 访问令牌：填 §6 启动日志里的 `token`。
5. 点 **测试连接**。

**测试连接会校验三件事**：能否连通、协议版本是否一致、**令牌是否正确**。
（`/health` 本身不需要令牌，所以客户端会额外请求一个需鉴权的接口来验证凭据。）

期望结果：`已连接。设备：Tesla T4，PyTorch 2.10.0。`（或对应型号）

---

## 9. 跑一次训练并收尾

1. 桌面端准备录音、完成**预处理**（这步始终在本机）。
2. 训练页保持云端开启，基座选 `Irodori-TTS v4.1 Small`，填步数（小样本建议 100~300 步）。
3. 点 **开始训练**。桌面端上传潜变量（几十 MB），服务端起 `train.py`。
4. **训练期间不要关 CloudStudio 的 IDE 标签页**。关掉约 10 分钟后算力释放，任务中断
   （服务端会把它标为 `failed` 并写明「服务器重启时该任务仍在运行」）。
5. 进度、损失曲线、剩余时间在桌面端照常显示。中途结束点 **保存并停止**，训练器会在安全
   边界保存检查点，桌面端随即下载。
6. **跑完点工作空间的「停止使用」**，避免继续扣机时。

---

## 10. 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| 页面打不开 / 连接被拒 | 服务没监听 `0.0.0.0`，或 URL 端口与实际不一致。检查 `preview.yml` 的 `port:` 是否被删 |
| `torch.cuda.is_available()` 变 False | 装依赖时覆盖了 CUDA 版 torch，见 §5 重装 cu128 |
| 测试连接报「令牌被拒绝」 | 桌面端填的与 `$WORKSPACE/.irodori-cloud-token` 不一致；抄启动日志那行 |
| 测试连接报「需要令牌」 | 桌面端令牌留空了 |
| `no such device` / CUDA 不可用 | 模板自带 CPU 版 torch，见 §5 |
| 显存不足 OOM | `batch_size` 降 1、勾选 gradient checkpointing；`v4-large` 在 T4 上跑不动，换 A10+ |
| 训练一启动就失败，报 `ModuleNotFoundError` | 缺 `peft` 或 `torchdata`。`torchdata` 先于 `peft` 报错，装上它之后才会看到下一个。见 §5 |
| 训练失败报 `FileNotFoundError: ... input/latents\\xxx.pt` | 桌面端在 Windows 上预处理的清单里写的是反斜杠路径，云端 Linux 把它当成一个文件名。用修复后的版本重新「新训练」；旧的运行不能直接重试 |
| 训练失败只显示 `the trainer ended with code 1` | 服务器跑的是旧版 `runners.py`（新版会把最后的异常行带进这条消息）。`git pull` 后**重启后端**再试 |
| 训练中途失败，提示服务器重启 | IDE 标签页被关闭超时。重开工作空间→重跑启动脚本→桌面端用 **继续训练**（服务端恢复状态还在的话） |
| 费用比预期高 | 忘了点「停止使用」。账单有约 2 小时延迟 |
| `bad interpreter: /bin/bash^M` | 脚本被转成 CRLF。仓库已有 `.gitattributes` 强制 `.sh` 用 LF；手工拷贝时注意 |

---

## 11. 安全提醒

* 预览 URL 在**公网可达**，令牌是唯一的门。别贴到聊天记录，别提交进仓库
  （`.gitignore` 已含 `.irodori-cloud-token`）。
* 令牌是整台服务器的唯一凭据，**没有按用户区分的账号**。
* 需要更强隔离：换成同账号的 GPU 云服务器（CVM），用安全组只放行你的 IP，或 SSH 隧道把
  端口转到本地。
* 服务端在没有令牌且监听非回环地址时**会拒绝启动**（防止把显卡敞在公网上）。

---

## 12. 需要常驻服务时（CloudStudio 不合适的情况）

如果目标是 7×24 在线推理 API、几十小时不断的长训练、多卡并行或大容量数据盘，
应改用 **GPU 云服务器（CVM）/ 容器服务**，跑同一个命令：

```bash
python -m irodori_tts.cloud.server --host 0.0.0.0 --port 7863 --token <secret>
```

此时还需：systemd/supervisor 守护进程、TLS 终止（Nginx/Caddy）、`--root` 指向数据盘。
**应用侧无需任何改动**，协议一致。

---

## 13. 环境自检命令速查

```bash
bash scripts/cloudstudio_check.sh          # 依赖、GPU、显存、bf16
python scripts/fetch_models.py --what all  # 续传下载模型（国内网络适用）
python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
python -m irodori_tts.cloud.selftest       # 协议自检（不需要 GPU/模型）
python -m irodori_tts.cloud.e2e_check      # 桌面侧端到端自检
python -m irodori_tts.cloud.check_messages # 界面文案完整性
```

---

## 附：文件对照速查

| 作用 | 文件 |
| --- | --- |
| 启动后端 | `scripts/cloudstudio_start.sh` |
| 环境体检 | `scripts/cloudstudio_check.sh` |
| 模型续传下载 | `scripts/fetch_models.py` |
| CloudStudio 启动配置 | `.vscode/preview.yml` |
| 服务端 | `irodori_tts/cloud/server.py` |
| 任务执行（训练/推理） | `irodori_tts/cloud/runners.py` |
| 客户端传输层 | `irodori_tts/cloud/client.py` |
| 协议定义 | `irodori_tts/cloud/protocol.py` |
| 桌面端云端逻辑 | `irodori_tts/desktop/cloud_link.py` |
| 协议文档 | `docs/cloud.md`（英文）/ `docs/cloud.zh.md`（中文） |
