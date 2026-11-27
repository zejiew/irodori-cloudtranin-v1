# 在云端 GPU 上训练与生成

English version: [cloud.md](cloud.md)

桌面版默认在本机训练 LoRA 适配器、合成语音。**云端后端**把这份计算搬到另一台有 GPU 的
电脑上：录音、界面、历史记录都留在桌面端，只有计算离开。

它适用于两种情况：

* 本机没有可用的 NVIDIA 显卡（或显存不足以训练你想要的基座规模），但仍然希望
  *在本机决定、在本机验收*；
* 某次训练对桌面端的显卡来说太重，可以租一台机器跑完，得到的音色仍然以本地检查点的
  形式拿回来。

## 这里的「云端」指什么

没有厂商，也没有账号。后端就是**本仓库里的一个程序**，由你自己运行在任何有 GPU 的机器
上——实验室服务器、租用的实例、同一局域网内的游戏机：

```bash
python -m irodori_tts.cloud.server --host 0.0.0.0 --port 7863 --token <密钥>
```

它运行的是与桌面端完全相同的那份锁定上游代码（`train.py`、推理运行时、编解码器），
所以那边训出来的检查点在这里能加载，这里做出的音色在那边能说话。协议很小，写在
`irodori_tts/cloud/protocol.py` 里；其中没有任何东西依赖特定主机，因此可以在前面套上另
一种传输方式（共享目录、SSH 隧道、消息队列）而不必改动应用本身。

## 部署步骤

1. 在 GPU 机器上取到本程序及其依赖，包含服务端那组可选依赖：

   ```bash
   pip install -e ".[cloud]"
   ```

   训练与生成还需要桌面端所需的一切：torch（CUDA）、上游源码、以及基座模型。服务端按
   以下顺序查找基座：

   * `--base-map "v4.1-small=/data/Irodori-TTS-v4.1-Small"`（本地目录，或一个
     `model.safetensors` 文件）；
   * `--resources <数据目录>/resources`（某个桌面数据目录里已安装的基座）；
   * Hugging Face——从目录中的仓库下载，首次使用时落到 `~/.cache/irodori-cloud`。

2. 带令牌启动。只要监听的不是回环地址，就**必须**提供令牌；没有令牌时服务端拒绝启动，
   因为一个敞开的端口等于一张敞开的显卡：

   ```bash
   python -m irodori_tts.cloud.server \
       --host 0.0.0.0 --port 7863 \
       --root /data/irodori-cloud-jobs \
       --token "$(python -c 'import secrets; print(secrets.token_urlsafe(24))')" \
       --base-map "v4.1-small=/data/Irodori-TTS-v4.1-Small"
   ```

3. 在桌面端打开 **设置 → 云端后端**：打开开关，填入地址（如
   `http://192.168.1.10:7863`）与令牌，点 **测试连接**。返回结果会写明设备型号与 PyTorch
   版本——云端任务运行时，状态栏显示的就是这行内容。

两端必须使用同一个协议版本（也就是同一个构建的本程序）；版本不一致会直接报错，而不是
半好半坏地跑起来。

## 一个任务经历了什么

```
桌面端                                          云端服务器
  预处理（本地，需要编解码器）                     |
  POST /api/v1/jobs  ── manifest + latents ──►   任务目录、一个线程、停止文件
        ▲                                        train.py（上游，未改动）
        │  GET /jobs/{id}/events?since=N  ◄────  进度 / loss / 阶段信息
        │  GET /jobs/{id}                    ◄──  状态、步数、产物
        └─ GET /jobs/{id}/files/adapter.zip ◄──  LoRA 适配器（打成 zip）
  解压到 runs/<run>/checkpoints/checkpoint_cloud
```

* 预处理始终在桌面端完成：录音、编解码器、编码后的潜变量都在本地。上传的只有潜变量
  （几十 MB）。
* 训练是服务端把真正的 `train.py` 作为子进程跑起来，并带 `--stop-file`，因此
  **保存并停止** 与本地完全一致：训练器在一个安全边界上写出完整检查点，桌面端再下载它。
* 任务的事件会镜像进任务自己的日志，所以损失曲线、进度条、剩余时间估算都照常工作。
* **继续训练** 与 **恢复** 继续的是**同一个**云端任务：训练器的恢复状态（优化器、随机数
  状态、数据加载位置）留在服务端，从不通过网络传输。
* 云端跑完的一次训练就是项目里的一次普通训练：照样列出步数、有样本、可导出，也能像其他
  任何音色一样用于生成。

生成走同样的路子：上传参考音频（如果音色是训练出来的，再把适配器打成 zip 一并上传），
服务端合成，wav 连同记录回到 `generations/<id>/`。批量生成只上传一次参考音频，按条返回
各自的 wav。

## 可靠性

涉及网络时真正要紧的几点：

* **每次提交任务都带一个请求 id**（`X-Irodori-Request`）。服务端会记住它：应答丢失后
  重试的客户端，拿到的是它已经启动的那个任务，而不是又开一次训练。上传失败时沿用同一个
  id 重试，总共最多尝试 3 次。
* **任务目录就是状态本身。** `job.json` 保存状态、计数与产物；`events.jsonl` 保存带编号
  的日志。重启后的服务端保留原有任务，并把当时正在跑的任务标记为失败、附上一句说明，而
  不是假装它还在跑。
* **服务器失联不会把窗口挂死。** 连续 5 次轮询失败后，任务以「云端服务器已停止响应」结束；
  服务端此前已发布的检查点会保留下来（等它恢复可达后，下一次轮询会报告）。
* **停止在安全边界上生效**，绝不在写盘中途：用的是训练器自己的停止文件，桌面端等待任务
  进入终态，而不是掐断连接。
* **产物在投入使用前会先校验**：会解压到任务目录之外的 zip 一律拒绝；提前结束的下载会
  重试而不是留下半截文件；适配器只有在 `complete.json` 标记与权重都在时才会被登记。

## 成本与限制

* 默认每张 GPU 同时跑一个任务（`Service.concurrency`），其余任务排队。
* 任务目录按 `--keep` 保留最近若干个（默认 40），更早的连同文件一起清理。
* 令牌是整个服务端共用的一个密钥，没有按用户区分的账号。请把它当密码对待；不在可信网络
  内时，把服务端放到 VPN、SSH 隧道或做 TLS 终止的反向代理后面。客户端不加任何参数即可
  使用 HTTPS。
* 桌面端的 **本地 API**（设置 → 本地 API）是另一回事：它面向本机其他程序提供生成接口，
  与云端后端无关。

## 无需 GPU 的自检

不用 GPU、不用基座模型、也不用 torch，就能把传输协议和桌面侧的工作进程跑一遍：

```bash
python -m irodori_tts.cloud.selftest       # 协议：上传、幂等、事件、下载、取消、报错
python -m irodori_tts.cloud.e2e_check      # 桌面侧：设置 → 载荷 → 运行记录 → 任务 → 检查点
python -m irodori_tts.cloud.check_messages # 代码里用到的每个消息键在两种语言里都存在
```

`selftest` 会在真实套接字上起一个真实服务端，只把 GPU 那部分换成桩，然后检查上传、
请求 id 的幂等性、事件顺序、产物下载、工作进程的解包与检查点记录、取消，以及各条错误
路径。

## 文件

| 路径 | 作用 |
| --- | --- |
| `irodori_tts/cloud/protocol.py` | 双方约定的报文格式与失败类型 |
| `irodori_tts/cloud/client.py` | 桌面端传输层：任务、事件、产物 |
| `irodori_tts/cloud/worker.py` | 桌面侧的计算任务（上传、等待、下载） |
| `irodori_tts/cloud/server.py` | HTTP 服务：任务注册表、队列、FastAPI 路由 |
| `irodori_tts/cloud/runners.py` | 任务真正执行的东西：训练器、推理运行时 |
| `irodori_tts/cloud/selftest.py` | 协议自检 |
| `irodori_tts/cloud/e2e_check.py` | 桌面侧端到端自检 |
| `irodori_tts/cloud/check_messages.py` | 界面消息键的完整性检查 |
| `irodori_tts/cloud/add_messages.py` | 把新增消息写入两种语言的词条表 |
| `irodori_tts/desktop/cloud_link.py` | 窗口侧的视角：设置、载荷、任务标记 |

## 接口一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/v1/health` | 版本、可执行的任务类型、设备与就绪状态（不需要令牌） |
| POST | `/api/v1/jobs` | 提交任务：multipart，含 `kind`、`request`（JSON）与文件 |
| GET | `/api/v1/jobs` | 本令牌最近的若干任务 |
| GET | `/api/v1/jobs/{id}` | 状态、计数、消息、产物 |
| GET | `/api/v1/jobs/{id}/events?since=N` | 序号大于 N 的进度与日志行 |
| POST | `/api/v1/jobs/{id}/cancel` | 请求在安全边界上停止 |
| POST | `/api/v1/jobs/{id}/continue` | 让一个已完成的训练任务按新的步数预算继续训练 |
| GET | `/api/v1/jobs/{id}/files/{name}` | 下载一个已完成的产物 |
