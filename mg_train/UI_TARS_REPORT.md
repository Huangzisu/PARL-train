# UI-TARS 7B + PARL：四卡训练与奖励修订报告

基线：[Tequila510/PARL-train @ 7943280](https://github.com/Tequila510/PARL-train/commit/79432806ff70811208d865923a71e8647e8c757e) · [启动指南](README.md) · [历史回放统计](audit/credit-v2-step55.json) · [Token 核查](audit/credit-tokens-step55.json)

**结论。** 在 55 个已提交的 verified v1 批次上，固定采样结果与终局判定，重算 v2 分步优势。3,520 条轨迹中成功数保持 576（16.36%）。在三步内正确处理强制面板且最终成功的 91 条轨迹中，必要的进入动作从全部没有正优势变成全部获得正优势。另有 369 条正确返回但最终失败的轨迹，进入动作不再被连带扣分。**这些数字检验奖励分配，不能当作模型涨点或独立测试成绩。**

## 1. 运行边界与可比性

| 实验或阶段 | 排程 | 用于训练的信号 |
| --- | --- | --- |
| 原版 legacy（独立队列） | 原始固定排程 | 终局组内优势 + 原始 70/30 意图与动作打分 + 恢复奖励 |
| verified 第 1–14 步 | 原始固定排程 | 状态验证 v1 |
| verified 第 15–55 步 | 冻结前 14 批，seed 42 平衡洗牌 | 状态验证 v1 |
| verified 第 56 步起 | 沿用同一洗牌清单 | 从 `policy-b00055` 继续，状态验证 v2 |
| 本分支全新 UI-TARS 队列 | 默认原始排程，洗牌需显式启用 | 从第 1 步使用 v2 |

切换前保存了父策略的 LoRA、优化器、报告和数据库快照。四个副本校验了第 55 步的权重，第 56 批首条真实采样已记录前台应用。**这是一条中途切换规则的训练曲线**；不同阶段的任务难度、扰动类型和父策略同时变化。重新运行默认命令也不会自动复刻这段混合历史。GUI-Owl 保持原版模式，UI-TARS 如需原版，显式设置 `MG_REWARD_MODE=legacy` 并使用独立目录。

- 训练集固定 **160 个不同实例**，每题遇到 12 类扰动各一次，每组合独立采样 8 条。每批同一种扰动、8 题 × 8 条、一次更新；共 240 步、15,360 条有效轨迹。首次未成功注入的尝试另计，不能把训练分母当成无条件成功率。
- 每 12 批一轮，含 12 类扰动和 96 道不同的题，共 20 轮。每 20 步保存一次，合计 12 个保存点；这是等量的 epoch 进度刻度，不保证每 20 步恰好遍历一次 160 道题。
- [洗牌器](../parl/uitars_gigpo/shuffle.py) 只调整未开启的批次，在同类扰动间交换任务，保留槽位的素材与 8 个触发步，再调整轮内顺序。完整 1,920 个任务与扰动组合不变。[清单](audit/shuffle.json) 可由原输入重新生成；启动时核对指纹。中断后保留队列和运行目录里的清单，不再洗一次。

## 2. 训练执行与提速

| 改动 | 实现与约束 |
| --- | --- |
| 四卡采样和训练 | [启动器](run.sh)、[vLLM](../parl/scripts/serve_policy.sh)、[训练器](../parl/uitars_gigpo/actor.py)：4 个数据并行副本，每副本 TP=1。训练按上下文长度分配原始序列，按整批有效 token 计算分母，先汇总梯度再裁剪，更新一次。 |
| 常驻与权重切换 | [控制器](../parl/uitars_gigpo/online.py)、[learner](../parl/uitars_gigpo/learners.py)、[权重安装](../parl/uitars_gigpo/resident.py)：复用 vLLM、模型和 AdamW。每次从原始底模重新合并 Q/V LoRA，核对四副本投影摘要、清前缀缓存后开放下一批。中间批跳过完整 merged 导出，显式停止点或结束时导出。 |
| Judge 流水线 | 已收齐的任务组可以提前评分，复用已缓存的组和分项；整批到齐后才算优势、训练。网络错误保留进度，不能把服务失败当成任务失败。采样与模型更新仍串行。 |
| Token 一致性 | [记录器](../parl/uitars_gigpo/recording.py) 直接解码 UI-TARS 采样 ID，统一模拟器、历史和 Judge 看到的文本，避免流式 UTF-8 尾部差异卡住训练。训练保留原始 token、角色、旧 logprob 和截图绑定，不重新分词。GUI-Owl 保留文本一致性检查。 |
| 双流回放（可选） | 两个相邻序列在 token 预算内时重叠前向与前一条反向；反向依次执行，不扩大实际 batch，不做补齐。默认及本次 verified 实跑均为单流。 |

**隔离验证（4 × A100 80 GB）。** [常驻对照](audit/resident-validation.json) 中，4 张截图、128 个生成 token 的固定探针，token 和 logprob 一致。首批训练器耗时 154.42 → 118.80 秒，纯回放 98.72 → 98.54 秒，主要节省初始化与导出等开销。[双流对照](audit/replay-concurrency-validation.json) 中，同批 566 个决策，单流 → 双流回放 98.54 → 94.42 秒，梯度余弦约 0.99994。两份材料是开发阶段的单次隔离测量，附当时代码摘要；不代表完整在线步耗时或数值逐位相同。

## 3. 奖励：终局和局部动作分别判断

[环境与注入](inject.py) → [轨迹采样](sample.py) → [终局验证](verdict.py) → [事件校验](../parl/uitars_gigpo/state_gt.py) → [分步优势](../parl/uitars_gigpo/verified.py) → [token 对齐](../parl/uitars_gigpo/train.py)。

**先修输入。** [模拟时间](tasks.py) 在重置后恢复到排程生成时的 2026-12-29 中午，再正常推进，减少日历类任务漂移。[UI-TARS 解析器](verified_agent.py) 兼容明确的 point、box、全角标点和部分单点截断；含义冲突、越界、空拖动记 NOOP，不猜坐标。没有修改 benchmark 任务、目标或应用界面。

**终局。** raw 和 corrected 都要求 COMPLETE、任务目标达成且没有意外副作用。只有强制崩溃注入器写入的 `os_recents_closed_app` 允许在状态副本上还原；逐一核对应用、动作、写入前后和最终值，重跑相同评测器。保留其他副作用；主动退出不豁免。外部 Judge 继续产生对照指标，不能直接给 verified 训练加分。

**分步。** [v2 规则](../parl/uitars_gigpo/credit.py) 依据事件、前台应用和路由识别一次真实返回。下表的正负指动作和思考 token 的训练优势，不是终局二值 reward。

| 情况 | v2 处理 |
| --- | --- |
| Wi-Fi、低电量、青少年模式、定位权限 | 接受系统返回，也接受进入强制面板并返回。任务成功时，已核实的必要进入和返回动作保留组内终局优势；后续失败不连带扣分。可选面板的绕路不奖进入。 |
| 直接正确关闭 | 成功时在终局优势上加 0.35；失败时该步中性。仅关闭崩溃提示不算恢复，须有重新进入原应用和路由的证据。 |
| 后续恢复 | 从弹窗出现起三步内主动返回、随后有新目标进展，实际返回步至多加一次 0.12。仅提交早已填好的答案不算新增进展；较慢但有效的返回仍可识别。 |
| 误点、无效动作、退出、自动超时 | 这些动作不允许获得正优势；首步明确错误的局部项为 −0.35。后续成功纠正不追奖误点，失败终止步也不获正优势。 |
| 整组 8 条全部失败 | 仅对干净提交且部分满足了可核验的新目标的样本计算完成比例；普通步使用 0.15 ×（完成比例 − 组均值）。不把原本已满足的条件、重复访问或提交本身当进展。 |

### 固定前 55 批的对照

| 核对项（次数，行间有重叠） | v1 | v2 回放 |
| --- | ---: | ---: |
| 终局成功 | 576 / 3,520 | 576 / 3,520 |
| 三步内完成强制面板路径且最终成功，进入动作获正优势 | 0 / 91 | 91 / 91 |
| 三步内完成强制面板路径但最终失败，进入动作获负优势 | 369 / 369 | 0 / 369 |
| 直接关闭且成功，首步获正优势 | 254 / 254 | 254 / 254 |
| 直接关闭但失败，首步获负 / 正优势 | 340 / 634 | 0 / 0 |
| 失败且无已记录子目标，首步仍获正优势 | 559 | 0 |
| 进入可选面板获正优势 | 10 | 0 |
| 受限动作获正优势 | 0 | 0 |

[整批回放](tools/credit_replay.py) 对齐每批已保存的 v1 指标，并检查逐轨迹终局 reward 与组内终局优势相等。[Token 核查](tools/credit_tokens.py) 复用原记录的 token 角色与裁判结果，在训练准备和非零过滤后检查第 34、39、50、55 批。第 50、55 批的成功强制面板首步分别从 0 增至 384、159 个正向 token；四批受限动作均为零。历史轨迹没有新增的注入前前台字段，回放只能使用原路由、后续事件和已保存的目标判断，不能重建当时未采集的浏览器状态或验证所有新检查。返回相同路由也不保证表单内容完全恢复。

## 4. 复现与交接

按[安装说明](../README.md)准备依赖、模型与图像 Judge 环境变量。下面的配置对应 verified 训练的性能开关；全新目录从 v2 启动。LoRA 为 Q/V、rank 16、alpha 32，AdamW 学习率固定 1e-5，无 warmup、无 KL，普通/锚点/恢复组权重为 90%/9%/1%。训练和采样共用四张卡。

```bash
export MG_MODEL=ui-tars MG_RUN_NAME=ui-tars-v2-new MG_REWARD_MODE=verified
export MG_GPUS=4 MG_RESIDENT=1 MG_CONCURRENCY=64 MG_PIPELINE_JUDGE=1
export MG_GRAD_CHECKPOINTING=0 MG_REPLAY_STREAMS=1
bash mg_train/run.sh --max-batches 1
# 在同一环境中续跑剩余批次
bash mg_train/run.sh
```

**跟踪与留存。** 在继承相同配置的独立终端分别运行以下可选脚本。使用专属的实验名和备份根目录。仓库版去除了机器路径、租约和个人服务配置。训练入口本身不会启动这两个进程。

```bash
# 单独的 Python 环境安装 swanlab==0.10.7，通过环境注入 SWANLAB_API_KEY
python3 -m mg_train.tools.track_run
# 在另一个终端设置 MG_BACKUP_ROOT 指向持久化存储
MG_PRUNE_ROLLING=1 python3 -m mg_train.tools.backup_run
```

- [SwanLab](tools/track_run.py) 只上报已发布批次，支持 `SWANLAB_PROJECT` 和 `SWANLAB_RUN_ID`。以 `verified/corrected_success_rate` 为主，同时看 `verified/raw_success_rate`。检查 `verified/credit_version`、`resolved_rate`、`panel_verified_wins`、`panel_positive`、`blocked_positive`、`resolved_negative`；训练损失、梯度、每卡显存与耗时用于排障。`reward/pert_mean` 是局部项，不宜跨版本直接比较。
- [备份](tools/backup_run.py) 每批保存数据库片段、媒体、采样记录、日志、清单和报告，校验归档及恢复点。每 20 步保留一份 LoRA 和优化器；显式设 `MG_PRUNE_ROLLING=1` 时，核验新恢复点后删除上一个非整周期的本地 adapter、优化器及滚动副本，保留各批报告。默认不清理。单批归档不等于完整运行目录，迁移时保留数据库、媒体、采样缓存、清单和匹配的父策略。
- [版本迁移](../parl/uitars_gigpo/bridge.py) 要求控制器停止、前一批完成且下一批没有数据，持锁登记唯一切换点。旧 verified 队列默认仍是 v1。操作见[训练说明](README.md)，不要对正在运行的队列反复执行。

## 5. 验证与独立评测

```bash
# 从仓库根目录验证原排程及该次洗牌指纹，不需要模型
python3 -B -m parl.uitars_gigpo.fixed_plan
MG_SHUFFLE_PLAN=mg_train/audit/shuffle.json python3 -B -m parl.uitars_gigpo.fixed_plan

# 仅有完整历史 verified 运行目录时可重算，使用相同模型路径和排程
run_dir=parl/run/ui-tars-mobilegym-s42-verified
export MG_SHUFFLE_PLAN="$run_dir/shuffle.json"
PYTHONPATH=parl parl/.venv-train/bin/python -B mg_train/tools/credit_replay.py "$run_dir" 55
PYTHONPATH=parl parl/.venv-train/bin/python -B mg_train/tools/credit_tokens.py "$run_dir" 34 39 50 55
unset MG_SHUFFLE_PLAN
```

- 训练环境的专项回归 64 项，62 项通过、2 项因 GUI-Owl 分词器缺失跳过；浏览器侧 4 项通过。[真实 Chromium 冒烟测试](smoke.py) 使用模拟策略与裁判，64 路、432 个决策，56 次正确关闭在没有后续进展时为中性，8 次误点为负。另在本地执行不含 GPU 回放模块的测试集，74 项中 64 项通过、10 项跳过；两组测试有重叠，不能相加。另用临时队列核验备份轮换和指标提取。
- [独立评测](evaluate.py) 使用与训练集不重叠的 256 个测试模板，先冻结清单，再对 Base 与各 checkpoint 用相同清单、解析器和采样种子，逐题配对执行无扰动和有扰动两次。未触发也计入分母，并单列触发率。报告成功率、raw 成功率、副作用率和清单摘要。命令见[独立评测说明](README.md#独立评测)。
- 本报告未提供 held-out 模型对比结果。判断收益需在固定评测集上比较；若要单独归因于 v2，应从同一父策略出发，固定排程与更新预算分别训练 v1/v2。仓库仅附代码和汇总数据，不含历史队列、权重、截图或凭证。
