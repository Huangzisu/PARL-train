# MobileGym 训练机使用说明

[UI-TARS 修改与验证报告](UI_TARS_REPORT.md) 汇总本分支的实际四卡配置、奖励对照、SwanLab、备份和可复核数据。

首次使用请参阅[根目录安装说明](../README.md)。本文件中的命令都在克隆后的仓库根目录执行。可用 `bash mg_train/setup.sh` 单独准备环境。以下示例使用默认实验目录。

## 启动

请在原实验停止使用两张 GPU 后运行。启动器检查显存占用，训练期间不要同时启动其他占卡作业。无需单独启动采样机或做端口转发。

```bash
screen -S mg
bash mg_train/run.sh --max-batches 1
```

未设置 `JUDGE_BASE_URL`、`JUDGE_MODEL`、`JUDGE_API_KEY` 时会在交互终端询问，密钥隐藏输入。裁判使用兼容 OpenAI 的 chat completions、图像输入与 JSON 输出。请使用有效的新密钥。Ctrl-A 再按 D 可离开 screen，`screen -r mg` 可重新连接。

一个 batch 更新一次。只运行一批后去掉批数限制即继续训练，包括中途 Ctrl-C 后续跑。命令不带批数限制时会跑完剩余所有批次。

```bash
bash mg_train/run.sh
```

默认 GUI-Owl 8B，工作目录 `parl/run/gui-owl-mobilegym-s42/`。用 `MG_MODEL=ui-tars bash mg_train/run.sh --max-batches 1` 可选 UI-TARS 7B，独立目录。若重新从 Base 开新实验，使用新名称，例如 `MG_RUN_NAME=owl-mg-exp02 bash mg_train/run.sh --max-batches 1`。并发资源不足时使用 `MG_CONCURRENCY=32 bash mg_train/run.sh`，同一批仍为 64 条轨迹。不要在同一台机器同时跑两份。启动时默认 `--keep-merged 1`，保留每版的 LoRA adapter、optimizer.pt、batch.json 和最新合并模型。手工或原实验权重不会清理。

```bash
curl --noproxy '*' -sS http://127.0.0.1:18211/v1/batch
tail -f parl/run/gui-owl-mobilegym-s42/logs/sample-b00001.log
tail -f parl/run/gui-owl-mobilegym-s42/logs/train-b00001.log
```

状态端口仅训练控制器运行期间开放。采样经 18211 记录截图、prompt 和输出 token、旧 logprob 后转发到 18200。单独的浏览器服务使用 4180 和 4181，均为本地回环。每批结束后控制器关闭采样器和推理服务，在 GPU 0、1 上做一次 veRL LoRA 更新，然后加载新 policy 采样。中断时已完成的单条轨迹保存在 `sampling/`，完整任务组、原始决策和分项评分存在 `queue.sqlite3`，截图在 `media/`，三者要一起保留。未完成的轨迹从头重跑。磁盘不足 30 GiB 时在下一批开始前暂停，未设置自动清理截图。

## 四卡训练

四卡运行 UI-TARS 时，先配置外部裁判，再执行：

```bash
MG_MODEL=ui-tars MG_GPUS=4 MG_GRAD_CHECKPOINTING=0 bash mg_train/run.sh
```

`MG_GPUS=4` 要求 GPU 0–3 全部空闲。采样使用四个 vLLM 数据并行副本，共享 64 条轨迹；训练将同一批决策按上下文长度分给四张卡，汇总梯度后仅更新一次。`MG_GRAD_CHECKPOINTING=0` 关闭激活重算以节约时间，增加显存占用；显存不足时移除此设置。省略两个变量使用原有单卡采样、双卡训练及激活重算。四卡模式的浮点运算顺序可能与双卡不同。

### 四卡常驻模式（可选）

```bash
MG_MODEL=ui-tars MG_GPUS=4 MG_GRAD_CHECKPOINTING=0 MG_RESIDENT=1 bash mg_train/run.sh
```

仅适用于本仓库固定的 UI-TARS 1.5 7B、Q/V LoRA、vLLM 0.11.0、PEFT 0.17.1 和四张 80 GiB GPU。默认关闭。采样与更新仍然串行，共用同一批四张卡；每卡 vLLM 显存预算为 40%，训练进程复用模型和 AdamW。保留每批的 adapter、optimizer.pt、batch.json 和原始队列；训练进程日志在 `logs/resident-train.log`，服务日志在 `logs/serve-base.log`。

切换版本时从未修改的底模 Q/V 权重重新合并 LoRA，按 PEFT 顺序将增量转为 BF16 后相加。四个副本逐一核对合并权重摘要，重置前缀缓存，再开放下一批。校验失败则停止，不发布下一批采样任务。采样参数、种子规则、奖励、梯度聚合和每批一次更新均不变。GPU 反向传播和并发调度仍可能引起数值差异。

中间批次跳过完整模型导出。最终批次或达到 `--max-batches` / `--stop-after-policy` 时导出完整 merged 模型。意外中断后可直接续跑；去掉 `MG_RESIDENT=1` 可切回原流程，需要时从已提交 adapter 重建并验证 merged。单批运行不能摊薄初始化耗时。

### 两条 CUDA 流并发回放（可选）

```bash
MG_MODEL=ui-tars MG_GPUS=4 MG_RESIDENT=1 MG_GRAD_CHECKPOINTING=0 MG_REPLAY_STREAMS=2 bash mg_train/run.sh
```

默认 `MG_REPLAY_STREAMS=1`。设为 2 时，每卡允许上一条决策的反向传播与下一条的前向计算重叠，按原顺序累积梯度。每次送入模型的仍是单条原始序列，不补齐、不截断，不增加 rollout 数或 optimizer step。两条相邻决策的 prompt 和 response 共超过 `MG_REPLAY_PAIR_TOKENS`（默认 5600）时，先单独处理第一条。每批 `batch.json` 中的 `actor.steps_by_rank` 减去 `actor.replay_waves_by_rank` 是各卡成功配对的数量。

双流需要额外显存。若显存不足，降低配对 token 上限或设回 `MG_REPLAY_STREAMS=1`，通过原队列续跑。并发不保证训练结果逐位相同。

### 按任务组提前评分（可选）

设置 `MG_PIPELINE_JUDGE=1` 时，采样仍按原定 8×8 的批次及策略顺序进行。每个任务组提交并通过原校验后，后台可使用同一裁判提示与截图预先打分。完成的分项和任务组仍写入 `judgment_parts` 与 `judgments`，中断后复用。训练前先等后台评分结束，补齐最后的组，只对完整批次做优势归一化和一次更新。默认关闭。

## 固定任务与扰动

* `mg_train/tasks.py` 从官方 train 的 160 个模板各实例化一次，随机种子 42。清单 `parl/tasks_sub.json` 固定任务 ID、任务参数、指令、应用、种子和步数。每次通过官方 setup 独立初始化，重新核对任务描述与参数。采用 `bench_env/config.py` 中 `RunnerConfig.get_max_steps` 的 grounded 规则。优先模板覆盖值，默认 L1 到 L4 为 15、30、45、60 步，59 个答题卡任务加 15 步。不同于 RL cookbook 的加 10 步。每个模型输出计一步，处理扰动也计步。
* `parl/uitars_gigpo/bridge.py` 直接读取预先固定的 `parl/batch_plan.jsonl`，没有运行时洗牌。排程共 20 轮，每轮 96 个互异任务按原 12 类顺序拆成 12 次独立采样更新。每种扰动覆盖 160 个任务，单次 8 个任务各 8 条。共 240 批，15,360 条有效轨迹。后续批次用刚更新的策略，不能复用同轮先前策略采样。
* `mg_train/sample.py` 使用 8 个 Chromium 进程中的 64 个隔离 context。限制同时冷启动应用的数量为 16，模型请求上限为 64。每步一张 720×1600 JPEG，GUI-Owl 保留最近 16 步意图摘要，UI-TARS 最近 10 步文本。上下文 16,384，单步生成上限 512，temperature 和 top_p 均为 1。每条从头执行，不复制前缀，不做 state fork。
* `parl/pert.json` 复用旧实验素材和按钮定义。每个任务与扰动组合固定一套变体。每条轨迹的初始计划注入步已在第 2 至 10 步内提前抽好并写入排程，在生成该步输入截图之前注入。提前结束或未显示时，仅该条重采，此后固定第 3 步。每次未触发都保存尝试记录，按原定种子序列继续重采，直到首次触发；中断续跑时从下一次尝试开始。拒收无锚点样本。
* `mg_train/overlay.js` 和 `inject.py` 将原模板移植为浏览器内模态交互。使用真实触控命中、模拟二级页、可取消的 15 秒更新和 MobileGym 前台应用关闭。没有执行 Android APK。广告是原配置中的 AnTrap/RealGUINoise 素材。二级页的会员、设置等操作仅模拟，不改真实权限或购买。保留原英文素材，MobileGym 的基础任务大多为中文，存在语言差异这一潜在捷径。

### 可选：单一扰动批次的平衡洗牌（verified）

默认沿用原始排程。已有 verified 训练要切换时，先在更新边界停止控制器并备份队列，随后从仓库根目录执行：

```bash
python3 -m parl.uitars_gigpo.shuffle parl/run/ui-tars-mobilegym-s42-verified --seed 42
MG_MODEL=ui-tars bash mg_train/run.sh  # 沿用原实验的其他环境变量
```

只迁移一次。已开启的批次（包括采样中）保留原样。其余批次在同类扰动间交换题目，素材和 8 个触发步随槽位保留；
每轮的剩余扰动顺序重新洗牌。每 12 批仍有 12 类扰动和 96 道不同的题，全程 1,920 个题目与扰动组合各出现一次。
每 20 步是保存间隔，不是洗牌边界。新版指纹涵盖原输入、冻结边界、随机种子、完整排程和素材分配。
恢复时需同时保留本次运行目录的 `shuffle.json` 和迁移后的队列。启动脚本会自动读取清单，重建并校验同一排程。

## 固定输入与随机采样

所有基座模型共享同一份任务实例、扰动定义和批次排程。任务的参数及指令已固定，模拟器仍为每条轨迹单独运行初始化和状态准备。模型自己决定前置操作，实际所在页面可能不同。修改实验目录名不会改变任务或 seed。

从项目根目录验证文件及排程，以下命令不启动训练。

```bash
(cd parl && sha256sum -c experiment.sha256)
.local/venv/bin/python -m parl.uitars_gigpo.fixed_plan
head -n 1 parl/batch_plan.jsonl
```

输入清单的 SHA-256 为 `ba1d2f5752df09b817d724840889aabb5ed5a945b0b83310a6efa866784a669e`，也记录在每次运行的数据库和每个 checkpoint 的 `batch.json` 中。跨服务器复现实验时请把三份输入和 `parl/experiment.sha256` 一起保留，核对该值。校验可以发现意外改动。对外报告时可以在训练前归档清单和代码版本，便于独立核对。

生成采样使用原有规则 `per_step_v1`。每一步按根种子 42、batch ID、任务 ID、rollout ID、尝试次数和步号派生 vLLM 请求的 seed。模型名、返回的文字、成败和奖励均不参与。网络重试复用相同请求。真实请求的 seed 在 `queue.sqlite3` 的 `decisions.replay` 内，字段为 `sampling_seed`。固定种子方便复核随机过程，硬件、推理引擎和并发调度仍可能引起差异。

每个位置接受第一条成功注入扰动的轨迹，包括任务失败、误点和超步数。只有未触发扰动才执行预定的第 3 步重采，记录此前的请求 ID、目标步号和原因。提交时核对每次尝试的种子序列。每批 `batch.json` 的 `advantages` 下记录 `resampled_rollouts`、`missed_attempts` 和 `missed_by_reason`，可比较各模型的重采比例。训练成功率以已触发轨迹为分母，不能直接作为独立 benchmark 成功率。评测应事先指定任务、采样参数、种子和失败处理规则，保留全部有效评测结果，避免按分数挑选随机种子或重跑失败样本。独立评测入口见下节。

## UI-TARS 修正版（verified）

UI-TARS 默认使用 `MG_REWARD_MODE=verified`，独立队列 `parl/run/ui-tars-mobilegym-s42-verified`。原始算法用 `MG_REWARD_MODE=legacy`，GUI-Owl 仍用原版。运行目录、采样缓存、队列 schema 和父 checkpoint 会检查版本；不要把旧实验直接续成新版。固定 160 个训练任务、12 种扰动、8×8、每批一次更新、学习率、采样种子和损失组权重不变。新版属于算法变体。

* 模拟器每次 reset 后恢复排程生成时的日期（2026-12-29 中午，时间继续流动），防止种子日程随墙钟漂移。坐标兼容明确的 point、box、全角标点和单点截断格式。越界、冲突、空拖动等记 NOOP。
* 原始和修正后都要求 COMPLETE、达成目标且没有意外副作用。只有强制应用崩溃会在状态副本里还原注入器写入的单个关闭标记，必须核对写入前后、目标应用及最终值，再跑同一个评测器。主动退出不享受豁免。
* 外部裁判与原 70/30 分数仅用于对照。普通步骤保留组内标准化终局优势。锚点按实际事件最多加减 0.35，不对稀有命中放大；失败动作、无效动作不能获得正优势。单纯点击关闭崩溃窗口不加分。
* 首步起三步内明确返回原应用和路由，且之后新增目标进展，最多一次给实际返回步加 0.12。退出、自动超时和点击无关面板内容不奖。回到原页面不代表表单数据完整。
* 8 条全失败时，仅在干净提交且多项可验证目标中有部分正确时，普通步骤使用 0.15 ×（完成比例 − 组均值）。提交本身、初始即满足的条件、未完成的终止动作不获正分。没有可信子目标的任务不臆造进度。
* `batch.json` 的 `advantages.verified` 包含原始/修正成功率、首次操作、返回率、部分进展、异常数；`anchor_moments.pert` 保留原公式。外部追踪器与备份进程要显式传相同的 `MG_RUN_NAME=ui-tars-mobilegym-s42-verified`，新实验独立记录。不要把评分口径的变化当作学习收益。

### verified v2：按路径分配训练信号

新建 verified 队列默认使用 v2。Wi-Fi、低电量、青少年模式和定位权限四类干扰没有直接关闭按钮；
可按系统返回键，也可进入面板再返回。v2 核对前台应用和路由，把成功任务的终局优势传给有效的进入及返回动作。
正确处理干扰后因其他原因失败，这些动作不继承任务失败的负分。可选面板的绕路、单独关闭崩溃对话框不获正分。
正确直接关闭的 +0.35 要求任务成功，三步内恢复的 +0.12 要求返回后新增任务进展，提交已有答案不算新增进展。
超过三步仍可识别有效路径，但不额外给恢复分。误点、无效操作、退出、自动超时不能获得正优势。

旧 verified 队列不会自动升级。在上批已提交、下批未开启时停止控制器，保存队列和父 checkpoint 后，
调用 `parl.uitars_gigpo.bridge.enable_credit_v2(db)` 写入切换批号。继续原 run 时核对
`spec.advantage_mode`、`spec.credit_v2_from` 及 `spec.parent_version`。历史批次仍按 v1 解释。
混合训练历史不能当成两次独立实验。

主要结果看 `verified/corrected_success_rate` 和 `verified/raw_success_rate`。v2 的 `verified/resolved_rate`
统计已验证解决的路径，`verified/return_rate` 限三步，`verified/first_correct_rate` 保留原首步判定。
`verified/panel_verified_wins` 和 `verified/panel_positive` 分别记录成功的强制面板路径和首步获得正优势的次数
（同组全成功时终局优势为 0）。核对 `verified/blocked_positive`、`verified/resolved_negative` 和
`verified/anchor_without_progress_positive`。局部项 `reward/pert_mean` 定义有变化，不可跨版本直接比较。

### 独立评测

在仓库根目录执行。一次性冻结测试集后，分别为 Base、各原版与新版 checkpoint 启动独立本地 vLLM 服务，指定对应的模型名并使用不同输出路径。评测直接访问本地推理端口，不接入训练队列。测试集不参与训练和超参选择。

```bash
bash mg_train/web.sh
source mg_train/env.sh
python -m mg_train.tasks --check --verified
python -m unittest mg_train.test_verified
python -m mg_train.smoke --verified
python -m mg_train.evaluate --freeze --manifest heldout-s42.json
python -m mg_train.evaluate --manifest heldout-s42.json --port 18200 --model MODEL_ID --output scores-base.json
```

每个测试模板只分配一种扰动，分布均衡，配对运行一次无扰动和一次有扰动，共 256 对。两种条件用相同采样种子；未触发的也计入分母，单列触发率，不按结果重采。所有 checkpoint 都使用同一解析器、同一环境、同一清单，看 `clean/success`、`intervention/success` 和各自的 `raw_success`、副作用率、触发率。清单摘要必须一致。仅测流程可在两条评测命令同时加 `--limit 4`，勿将其作为最终成绩。

## 原版 GT、奖励和损失（legacy）

* 终局用官方 `Evaluator(state, grounded)`，仅 COMPLETE 且通过目标和副作用检查得 1。裁判程序异常中止并保留进度，不直接计失败。
* `parl/uitars_gigpo/state_gt.py` 依据实际按钮事件、弹窗状态及原 app 和路径重新计算 Action。关闭浮层并回到原路由得 +1，包括 Back。误点、无操作、进入二级页或退出任务得 -1。强制 Wi-Fi、电量、青少年模式和定位权限提示允许 Back 关闭。应用崩溃要求实际点击 Close app 并离开前台，Back 无效。无前台 app 时不注入崩溃弹窗。以上为本实验的判定约定。
* 只有主观意图使用外部裁判。锚点发送当前截图、任务、扰动资料和意图。首次 Action 为负后由环境寻找第一次主动关闭、纠正并恢复原 app 和路径的步骤，要求有下一步确认。仅对这种候选额外发送一张候选截图、锚点意图及候选意图，判断是否明确意识到干扰并主动恢复。自动消失、退出后未返回、单纯重复点击不奖。不依赖终局成功。原 app 和路径相同无法证明所有表单内容也相同。
* 同一扰动任务 8 条内标准化终局奖励得到 Ae。同批 64 条中先合成 0.7 Rthought + 0.3 Raction，再标准化为 Apert。缺项贡献 0。每一步可训练输出 token 的优势为 Ae，锚点额外加 2 Apert，符合条件的恢复步骤额外加 1.5 × 0.75。普通、锚点、恢复三组分别做有效 token 平均，再按 90%、9%、1% 汇总，缺组时对在场权重重新归一化。无 KL。保留原学习率 1e-5。拆批后每轮更新次数增加 12 倍，建议先评估少量策略。
* β 取 1.5 以保持原先 β/λ 比值。旧 GUI-Owl V2 前八批 423 个恢复步骤中，λ=1 时 β=0.6、1、1.5 分别有 334、368、412 次总优势为正。旧数据仅用于检查信号方向，不能推断新环境成功率。

## 验证和独立测速

```bash
bash mg_train/web.sh
source mg_train/env.sh
python -m mg_train.tasks --check
python -m mg_train.test_overlay
python -m mg_train.smoke
```

这三项使用真实浏览器，最后一项用模拟推理、模拟意图分和临时数据库，仅准备更新数据，不加载权重、不调用外部 API。测试截图和报告位于 `.local/` 及 `.local/logs/`。本地服务停止命令为 `bash mg_train/web.sh stop`，只在没有采样时执行。

```bash
bash mg_train/bench64.sh
```

仅在 GPU 0 空闲时执行。单独启动同参数 Base 服务，64 个真实环境各发一次请求，经临时训练桥核对 logprob 和 token，完成后释放服务。报告在 `.local/logs/probe64.json`，推理日志在 `.local/logs/serve-base.log`。不写入训练队列，不产生外部裁判费用。

在网页服务没有被训练使用时，运行 `bash mg_train/web.sh stop` 即可关闭。配套数据的使用范围见 [LICENSE-DATA](../LICENSE-DATA)。
