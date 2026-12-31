# parl-train

在同一台服务器上运行 MobileGym、GUI-Owl / UI-TARS 采样、扰动注入、裁判评分和在线 LoRA 训练。默认使用双卡，入口为 `mg_train/run.sh`。UI-TARS 另支持四卡常驻模式。参阅 [UI-TARS 修改与验证报告](mg_train/UI_TARS_REPORT.md) 了解训练配置、奖励版本、历史回放与评测方法。

## 新机器首次运行

适用环境为 Ubuntu 22.04 x86_64、Bash、Git、Conda、Python 3.12、支持 CUDA 12.8 和 BF16 的两张 NVIDIA GPU。脚本依赖 `nvidia-smi`、`curl`、`tar`、`openssl`、`dpkg-deb`、常用 Chromium 系统库。原实验使用两张 RTX PRO 6000 96 GB，32 个 CPU 核。建议把仓库放到数据盘并预留至少 100 GiB，长时间训练还需为截图、队列和检查点留足空间。

在克隆目录中执行以下命令。只跑一批可以先验证整条链路。

```bash
MG_RUN_NAME=gui-owl-mobilegym-v1 bash mg_train/run.sh --max-batches 1
```

同一实验继续运行到第 240 批，或在全新机器上直接从 Base 开始连续训练。

```bash
MG_RUN_NAME=gui-owl-mobilegym-v1 bash mg_train/run.sh
```

交互终端会依次提示输入 Judge Base URL、模型名和 API Key，密钥输入时不回显。也可以在启动前设置 `JUDGE_BASE_URL`、`JUDGE_MODEL`、`JUDGE_API_KEY`。裁判需支持 OpenAI 兼容的 Chat Completions、图片和 JSON。提交裁判会发送部分任务、模型输出和截图并产生 API 费用。请勿将凭据写进仓库。

- 首次启动自动执行 `bash mg_train/setup.sh`。只想安装、不占训练卡或调用裁判时，可先单独执行此命令。安装会读取已有模型，缺少时从 Hugging Face 下载所选基座。还会准备依赖、配套数据和网页构建。需能访问 Conda、PyPI、npm、Playwright、Ubuntu 软件源和 GitHub Releases。安装中断后可重跑。
- `MG_MODEL` 默认 `gui-owl`。训练 UI-TARS 时用 `MG_MODEL=ui-tars MG_RUN_NAME=ui-tars-mobilegym-v1 bash mg_train/run.sh --max-batches 1`，后续保持相同模型和实验名。
- 默认目录名为 `gui-owl-mobilegym-s42` 或 `ui-tars-mobilegym-s42-verified`。UI-TARS 续跑原版要显式设置 `MG_REWARD_MODE=legacy`，对应 `ui-tars-mobilegym-s42`。不要跨模式复用同一队列。`MG_CONCURRENCY` 可设 1 到 64，默认 64。降低并发不会减少单批轨迹数。不要同时启动两个训练控制器。
- 新克隆不包含历史训练进度。单独使用同名目录会从 Base 开始。跨机续训需另行同步停机后的完整 `parl/run/<实验名>/`，包括数据库、采样记录、媒体和检查点，并保持基座文件和实际路径一致。

## 安装与路径

| 内容 | 默认位置 |
| --- | --- |
| GUI-Owl 8B Instruct | `/root/autodl-tmp/gui-owl/GUI-Owl-1.5-8B-Instruct/` |
| UI-TARS 7B | `/root/autodl-tmp/ui-tars/models/UI-TARS-1.5-7B/` |
| 训练和推理环境 | `parl/.venv-train/`、已有兼容环境或 `parl/.conda-serve/` |
| 浏览器、Node、字体和 Nginx | `.local/` |
| 配套资源 | `mobilegym-data/` |
| 训练输出 | `parl/run/<实验名>/` |

**模型**　可设置 `export PARL_DATA_ROOT=/data` 来替换表中的 `/root/autodl-tmp`。该根目录不存在且未指定时回退到 `parl/.local-data/`。已有权重也可在表中所示位置建立目录软链接。安装脚本会检查模型架构和 safetensors 分片。下载源为 [GUI-Owl Instruct](https://huggingface.co/mPLUG/GUI-Owl-1.5-8B-Instruct) 和 [UI-TARS](https://huggingface.co/ByteDance-Seed/UI-TARS-1.5-7B)。

**Python**　推理使用 vLLM 0.11.0 和 PyTorch 2.8.0。可通过 `SERVING_PYTHON` 指向已有且兼容的 Python 3.12 Conda 解释器。默认会识别 AutoDL 常用的 vLLM 环境或当前激活的 vLLM 环境。遇到旧环境版本不兼容时，取消 `SERVING_PYTHON` 并用 `PARL_NEW_ENV=1 bash mg_train/setup.sh` 在仓库创建独立环境。训练环境使用 veRL 0.6.1 和 PEFT 0.17.1。GUI-Owl 加载独立的 Transformers 4.57.1。已有完整训练栈时可同时指定 `PARL_TRAIN_PYTHON` 和 `VLLM_BIN` 两个可执行文件的绝对路径，需自行保证依赖匹配并已准备 GUI-Owl 的 Transformers。

**资源**　自动获取约 1.9 GB 的 [MobileGym data-v0.1.0](https://github.com/Purewhiter/mobilegym/releases/tag/data-v0.1.0)，校验后解压。已有数据可直接放在仓库根目录的 `mobilegym-data/`，或设置 `MG_DATA_ARCHIVE` 指向原始压缩包的绝对路径。可用 `MG_DATA_URL`、`MG_UBUNTU_MIRROR` 分别指定同版本数据地址和 Ubuntu 仓库根地址。浏览器库和 Nginx 仅解压到项目目录。缺少额外动态库时根据 Chromium 报错补齐。重建前端和浏览器依赖用 `bash mg_train/setup.sh --rebuild-web`。

## 检查与监控

以下命令不调用付费裁判。训练端单元测试仅使用 CPU，网页测试另启本地浏览器。

```bash
bash mg_train/run.sh --help
(cd parl && sha256sum -c experiment.sha256)
python3 -B -m parl.uitars_gigpo.fixed_plan
# 完成安装后
(cd parl && CUDA_VISIBLE_DEVICES='' .venv-train/bin/python -B -m unittest discover -s tests)
bash mg_train/web.sh
(source mg_train/env.sh && python -B -m mg_train.test_overlay)
bash mg_train/web.sh stop
```

服务只监听本机。训练使用 18200 和 18211，浏览器网页和网关使用 4180 和 4181。可通过 `MG_WEB_PORT` 和 `MG_API_PORT` 切换网页端口。切换前先停止自己的网页服务，正式采样期间不要停止网页服务。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:18211/v1/batch
tail -f parl/run/gui-owl-mobilegym-v1/logs/sample-b00001.log
tail -f parl/run/gui-owl-mobilegym-v1/logs/train-b00001.log
```

## 固定实验

[训练说明](mg_train/README.md) 包含奖励公式、重采、检查点和校验方法。仓库固定 160 个任务、12 种扰动和 240 批排程。每批一种扰动，8 个任务各 8 条独立轨迹，合计 15,360 条。原版使用 shared anchor，λ=1、ω=2、β=1.5、恢复奖励 0.75；UI-TARS 新建 verified 队列使用基于环境证据的 v2 分步优势。两者均无 KL。训练器每批保留 LoRA、优化器和统计，可另外开启按保存间隔归档和轮换。

模拟器来自 [Purewhiter/mobilegym](https://github.com/Purewhiter/mobilegym/tree/5fbd3f34be0e9780ae4b1e9d5089963ddbd05d38)，本仓库加入了 `mg_train/` 和 `parl/`。保留了[上游说明](MOBILEGYM.md)、[中文说明](README_zh.md)、[许可证](LICENSE)、[数据许可](LICENSE-DATA)、[NOTICE](NOTICE) 和[免责声明](DISCLAIMER.md)。上游的演示分支同步工作流已停用。数据仅供非商业研究使用，请同时遵守模型及其他第三方材料的使用条件。
