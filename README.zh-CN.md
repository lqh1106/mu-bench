<div align="center">

<img src="assets/figures/mu-bench-logo.svg" width="112" alt="μ-Bench logo">

# μ-Bench

### 面向共享语音助手的多人任务完成评测

[![arXiv: 2611.34920](https://img.shields.io/badge/arXiv-2611.34920-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.34920)
[![数据集：Hugging Face](https://img.shields.io/badge/Dataset-mu--bench-ffd21e.svg?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/linqihao/mu-bench)
[![项目主页](https://img.shields.io/badge/Project-Homepage-2557f0.svg)](https://lqh1106.github.io/mu-bench/zh.html)
[![许可证：Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python：3.10–3.12](https://img.shields.io/badge/Python-3.10--3.12-3776ab.svg)](pyproject.toml)
[![案例：800](https://img.shields.io/badge/Cases-800-10b981.svg)](cases/)
[![评测系统：30](https://img.shields.io/badge/Systems-30-6366f1.svg)](https://lqh1106.github.io/mu-bench/zh.html#leaderboard)

**在共享音频频道中，以闭环、全双工交互评测语音助手服务多位用户的能力。**

[论文 (arXiv)](https://arxiv.org/abs/2611.34920) · [数据集 (Hugging Face)](https://huggingface.co/datasets/linqihao/mu-bench) · [项目主页](https://lqh1106.github.io/mu-bench/zh.html) · [榜单速览](#榜单速览) · [消融实验](#递进式难度消融) · [概览](#benchmark-概览) · [框架](#运行与评估框架) · [评分机制](#如何评价) · [快速开始](#快速开始) · [模型适配](#支持的模型与实验设置) · [English](README.md)

</div>

## 为什么需要 μ-Bench？

个人助手帮助一个人完成事务。共同活动进一步引入了**跨用户任务依赖**：孩子希望去公园，需要同时满足家长的机场到达时限与决定权。共享语音助手必须记住谁提出了什么、修改如何影响已有安排，并在插话和侧谈中接续未完成事项。

**μ-Bench 检验这些相互关联的请求，能否在一场实时对话中得到共同满足。** 助手的提问、拒绝和工具操作会改变参与者接下来的发言；对话轨迹与实际业务状态共同决定任务是否完成。

[![左侧展示机场行程中的插话、侧谈、附和及 ATC 三种诊断视角；右侧展示有工具与无工具任务的领域分布。](assets/figures/intro-teaser.png)](assets/figures/intro-teaser.pdf)

*左：助手核对绕路、取得同意，并保留 10:00 到达机场的要求；下方分别展示归属、线程保持与协调。右：20 个领域、100 个基础场景的有工具（TA）与无工具（TF）分布。点击查看 PDF。*

- **响应式多人模拟。** 各人具有独立的人物设定、目标与可知信息边界。调度器、编剧和配音器根据助手实际播放的语音与工具效果，组织插话、澄清和请求修订。
- **受控变量对比。** 20 个领域、100 个基础场景，每场景设置群体规模、声学风格和用户理解能力的八种配对变体，配有固定声纹绑定与 3,200 条参考录音。
- **任务结果与 ATC 诊断。** Joint Task Success（JTS）核验同一轨迹中适用目标与约束是否同时满足；归属（A）、线程保持（T）和协调（C）解释结果背后的交互能力，授权违规（Pure JTS）单独报告。

## 榜单速览

[交互式项目主页](https://lqh1106.github.io/mu-bench/zh.html#leaderboard) 展示完整 **30 个语音系统**（6 个闭源实时系统 + 24 个开源语音模型：无工具 30 项、工具增强 13 项），包含无工具 vs. 工具增强跨赛道散点图、纵向柱状图、Pure JTS 越权对比视图以及 JSON / CSV 导出。

| 系统 | 类别 | 无工具 JTS (%) | 无工具 ATC (%) | 工具增强 JTS (%) | Pure JTS (%) | 工具增强 ATC (%) |
|---|---|---:|---:|---:|---:|---:|
| **Grok Voice 3.0** | 闭源 | 73.5 | **80.0** | **74.0** | 50.2 | **83.3** |
| **Gemini 3.8 Live** | 闭源 | 63.3 | 75.5 | 69.9 | 42.6 | 79.8 |
| **GPT-Realtime-2** | 闭源 | 73.2 | 79.0 | 66.7 | **56.1** | 81.6 |
| **MOSS-Live-1.1** | 闭源 | 70.7 | 78.1 | 63.5 | 44.4 | 77.9 |
| **SOV-Omni-1-Mini** | 开源 | 36.2 | **68.5** | **52.7** | **37.3** | **66.3** |
| **Seeduplex 3.0** | 闭源 | **75.0** | 79.2 | 48.5 | 24.5 | 70.0 |
| **Qwen-Audio-3.1-Live** | 闭源 | 49.5 | 64.6 | 40.2 | 29.9 | 68.8 |
| **Qwen3-Omni-30B-A3B** | 开源 | 18.6 | 45.2 | 24.3 | 7.4 | 39.4 |
| **Fun-Audio-Chat-8B** | 开源 | 29.1 | 58.8 | 13.7 | 7.1 | 37.0 |
| **Sage-Interaction (DeepSeek-V4.1-Flash)** | 开源 | 30.1 | 48.7 | 11.0 | 8.1 | 38.3 |
| **LFM3-Omni-2B** | 开源 | 23.2 | 53.4 | 5.1 | 3.9 | 33.9 |
| **Step-Audio-2-mini** | 开源 | 15.3 | 44.6 | 4.9 | 2.9 | 46.0 |
| **Sage-Interaction** | 开源 | **37.0** | 61.0 | 1.7 | 1.7 | 21.2 |
| **MiniCPM-o 4.5** | 开源 | 28.3 | 53.0 | — | — | — |
| **MiMo-Audio-7B** | 开源 | 24.0 | 50.4 | — | — | — |
| **Sophon-Realtime-4B** | 开源 | 18.9 | 47.4 | — | — | — |
| **Ming-Lite-Omni-1.5** | 开源 | 14.0 | 40.8 | — | — | — |
| **Kimi-Audio-7B** | 开源 | 12.8 | 38.4 | — | — | — |
| **Raon-Speech** | 开源 | 6.1 | 23.4 | — | — | — |
| **PersonaPlex** | 开源 | 3.8 | 23.1 | — | — | — |
| **Lychee-FD** | 开源 | 3.8 | 15.0 | — | — | — |
| **VITA-Audio-Boost** | 开源 | 2.0 | 14.3 | — | — | — |
| **Moshi** | 开源 | 1.8 | 18.2 | — | — | — |
| **Haru-4B** | 开源 | 1.3 | 16.3 | — | — | — |
| **BayLing-Duplex** | 开源 | 1.3 | 12.1 | — | — | — |
| **Voila** | 开源 | 1.0 | 11.9 | — | — | — |
| **FLM-Audio** | 开源 | 0.0 | 7.8 | — | — | — |
| **F-Actor** | 开源 | 0.0 | 7.3 | — | — | — |
| **Caramel-1** | 开源 | 0.0 | 5.8 | — | — | — |
| **Freeze-Omni** | 开源 | 0.0 | 3.2 | — | — | — |

*全部 30 个评测系统的完整 A / T / C 分项数据详见 [docs/assets/leaderboard.json](docs/assets/leaderboard.json) 与 [项目主页](https://lqh1106.github.io/mu-bench/zh.html#leaderboard)。`—` 表示仅测无工具赛道的开源语音模型（未测工具增强赛道）。*

## 递进式难度消融

为精确拆解多用户实时语音交互中的失分瓶颈，我们在同时支持双赛道的开源最强模型 **`SOV-Omni-1-Mini`** 上完成了全量 **800 条 ID-Disorder 用例**（`408` 条工具增强 + `392` 条无工具，五阶段共 **`4,000` 条严格配对运行**）的递进式消融实验。从提供确定性逐字转写与跨线程对话账本的最简文本上界（**`Text`**，零 LLM 调用、零信息泄漏）出发，逐级撤去脚手架以叠加真实交互难度：直接口语理解（**`+ Speech`**）、自主权限与在场边界管理（**`+ Authority`**）、仅凭声纹的说话人归因（**`+ Identity`**），直至多用户实时重叠打断的全双工基准（**`+ Full-duplex`**）。

[![SOV-Omni-1-Mini 在工具增强（n = 408）与无工具（n = 392）双赛道上从 Text 到 Full-duplex 的五级递进式难度消融图，展示 Pure JTS、JTS 及归属/线索/协调三项折线。](assets/figures/ablation-sov-omni.png)](assets/figures/ablation-sov-omni.pdf)

*`SOV-Omni-1-Mini` 双赛道反序递进式难度消融（双断轴：左轴 JTS `0 // 35–80%`，右轴 ATC `0 // 50–95%`）。深蓝柱表示 `Pure JTS`（无工具赛道为 `JTS`），工具增强赛道浅蓝上帽表示未剔除错配前的 `JTS`，三条实线分别对应 `Attribution`（绿）、`Threading`（黄）与 `Coordination`（红）。点击查看矢量 PDF。*

| 难度阶段 | TA Pure JTS (%) | TA JTS (%) | TA 错配用例 (%) | TA ATC (A / T / C) | TF JTS (%) | TF 步进变化 (pp) | TF ATC (A / T / C) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Text`** *（文本上界）* | 72.79 | 76.23 | 4.7 | 83.20 *(75.2 / 87.7 / 86.8)* | 66.58 | — | 82.50 *(65.5 / 85.0 / 97.1)* |
| **`+ Speech`** | 63.97 | 67.65 | 5.4 | 75.91 *(66.2 / 79.2 / 82.3)* | 54.85 | **−11.73** | 75.47 *(60.0 / 72.5 / 93.8)* |
| **`+ Authority`** | 59.07 | 65.20 | 10.3 | 76.10 *(66.3 / 81.9 / 80.1)* | 53.06 | −1.79 | 75.92 *(60.9 / 72.6 / 94.3)* |
| **`+ Identity`** | 40.69 | 53.19 | 33.6 | 67.00 *(57.2 / 70.9 / 72.9)* | 46.17 | **−6.89** | 71.92 *(54.5 / 67.8 / 93.5)* |
| **`+ Full-duplex`** *（真实基准）* | **37.25** | **52.70** | **36.8** | **66.31** *(55.5 / 71.1 / 72.3)* | **36.22** | **−9.95** | **68.47** *(52.8 / 61.6 / 91.0)* |

- **双赛道总衰减 30–36 pp，且文本上界仍留有 27%–33% 硬瓶颈。** 从 `Text` 一路加难至 `+ Full-duplex`，TA Pure JTS 骤降 **−35.54 pp**（`p < 10⁻²⁶`），TF JTS 骤降 **−30.36 pp**（`p = 4.6×10⁻²⁵`），20 个领域全线**零倒退**（TA `17/17` 领域提升，TF `17/19` 提升、`2/19` 持平）。但即便退回最理想的 `Text` 条件，TA 仍有 `27.2%`、TF 仍有 `33.4%` 的多人用例解不出来——表明权限与隐私约束下的多方联合规划本身仍是基座模型的硬瓶颈。
- **两条赛道的主导失分点清晰分化。** **工具增强赛道（TA）**在叠加身份识别（`+ Identity`）时断崖暴跌 **−18.38 pp**（`p < 10⁻⁹`），含 `caller_id` 错配的用例占比从 `10.3%` 飙升至 `33.6%`（总错配 `45 → 277` 次），`JTS` 与 `Pure JTS` 剪刀差成倍拉宽；**无工具赛道（TF）**则最怕直接口语理解（`+ Speech`，**−11.73 pp**，`p = 1.1×10⁻⁵`）与全双工重叠打断（`+ Full-duplex`，**−9.95 pp**，`p = 2.2×10⁻⁵`）。
- **多模态上下文失衡与大群体收益。** 无工具 `Text` 受控对照中，若仅提供用户对话转写而遗漏开场背景录音文本，成绩会骤降 **−13.27 pp**（`66.58% → 53.32%`，`p = 9.4×10⁻⁸`），印证高密度文本会稀释模型对早期纯音频信息的注意力；4–7 人大群体从脚手架获益最大（TA Pure JTS **+36.3 pp**、TF JTS **+34.2 pp**）。完整交互式图表见项目主页[诊断分析板块](https://lqh1106.github.io/mu-bench/zh.html#diagnostics)。

## Benchmark 概览

| 子集 | 基础场景 | 案例 | 完成依据 |
|---|---:|---:|---|
| **无工具（Tool-Free）** | 49 | 392 | 口头回答、澄清、拒绝与协调 |
| **有工具（Tool-Augmented）** | 51 | 408 | 对话、真实虚拟工具执行及必要业务效果 |
| **完整集合** | **100** | **800** | **20 个领域的共享任务完成** |

每个场景设置 **2 × 2 × 2** 条件组合：

| 受控变量 | 配对设置 |
|---|---|
| **群体规模** | 小组：2–3 人／大组：4–7 人 |
| **声学风格** | 清晰／自然口语 |
| **后续交互需求** | 直接理解（`c-strong`）／反复澄清与确认（`c-weak`） |

[案例集](cases/)支持固定场景及其余两项变量、只改变一项因素的对比。

### 身份与音色三重置乱协议（ID-Disorder）

为避免模型利用固定报名顺序或默认 `caller_id` 槽位编号（例如默认 `p01` 总是首位发言者或主权限人），公开发布的 800 条基准音频用例（含消融共 3,152 份目录文件）统一采用确定性**三重置乱（ID-Disorder）**：

- **报名发言顺序置乱**：随机打乱音频自我介绍阶段的参与者出场次序。
- **公开参与者编号置乱**：在用例结构、工具参数与业务契约中一致重排公开 `caller_id` / 槽位编号，同时保持底层人物设定与真值目标严格不变。
- **音色绑定 1-to-1 同步**：将 `assets/voices/bindings.json`（3,200 条绑定，SHA-256 `922eb53108d2...`）与置乱后的参与者编号逐一同步对齐。

全部任务契约、2×2×2 因子平衡与裁判断言保持语义完全等价；详见 [评分机制](docs/EVALUATION.md)。

<details>
<summary><b>展开查看 20 个领域及任务</b></summary>

| 领域 | 有工具任务 | 无工具任务 |
|---|---|---|
| 航空与机场 | 分别改签、座位偏好修订、取消权限冲突 | 登机口公告过滤、行动协助复述 |
| 零售与电商 | 取消撤回、地址纠正、退货侧谈、数量修订 | 产品比较与附和处理 |
| 电信服务 | 流量充值、丢失号码纠正、重启异议、漫游翻译、故障补偿 | — |
| 金融与账单 | 自动扣款冲突、多人换汇、发票金额修订 | 权益与账户隐私、拒绝不支持的转账并续接原任务 |
| 住房与选址 | 筛选协调、通勤比较、无障碍修订、看房安排 | 区分担保人建议与租户决定权 |
| 旅行证件 | 号码纠正、多人证件办理、翻译转述 | 成人与家长权限、侧谈证件隐私 |
| 知识问答 | — | 答案归属、指代、专家反例、翻译问题、儿童解释 |
| 日常交谈 | — | 故事续问、附和、室友侧谈、临时话题返回、安静成员发言 |
| 情绪支持 | — | 双方需求、安慰对象、解释纠正、情绪来源、具体共情 |
| 共享家居 | 多人计时、媒体播放、购物清单 | 恒温器异议、访客开门权限 |
| 车内协作 | 目的地纠正、导航中音乐侧谈、安全报告归属 | 后加入者摘要、行程协商与发言公平 |
| 会议协作 | 投票记录、负责人纠正、异议记录、截止时间更新 | 引用他人观点与本人投票的区分 |
| 教育与学习 | 答案记录与判分、项目分工 | 同伴耳语、讲解附和、翻译答案归属 |
| 医疗与照护 | 预约协调、用药清单来源记录 | 无障碍沟通、访客隐私、既有指南复述 |
| 餐饮与住宿 | 人数修订、点餐侧谈、分账 | 过敏归属、后加入室友的隐私 |
| 公共服务 | 无障碍交通预约、口译安排 | 借阅隐私、居民发言、通俗通知 |
| IT 支持 | 服务重启权限、回滚对象纠正 | 凭据重置隐私、排障附和、多线程跟进 |
| 活动与娱乐 | 票务归属、协作歌单、无障碍座位、日程修订 | 家长内容限制 |
| 家庭协调 | 接送分工、家务分配 | 长者照护、日历隐私、行李清单线程 |
| 应急与事件 | 走失者描述、点名状态记录 | 疏散指令、调度转述、避难所资源协商 |

</details>

## 运行与评估框架

[![μ-Bench 框架：左侧根据实时反馈组织独立参与者的发言，右侧结合任务契约、实际证据、独立语义复核和程序检查，生成 TS 与 ATC。](assets/figures/framework.png)](assets/figures/framework.pdf)

*左侧是响应式交互，右侧是基于证据的验证。点击查看矢量 PDF。*

### 1. 在共享对话中模拟独立参与者

**场景剧本（Playbook）** 定义人物、目标、权限、初始资料与事件图。**调度器（Orchestrator）** 观察助手实际播放的语音和工具效果，触发事件与有界追问。每位参与者的**编剧（Scriptwriter）** 依据本人设定、可知信息和可听历史生成发言，再由**配音器（Voice Actor）** 使用固定声纹合成语音。因此，助手的澄清、拒绝或中间操作会改变用户接下来的回应。

### 2. 依据实际发生的过程核验共同结果

**任务契约** 定义必要结果；**实际证据** 记录哪些信息已送达、双方说了什么、工具是否执行，以及业务状态如何变化。

- **语义核验：** 两次在独立上下文中的逐项评价，核对目标满足、用户上下文隔离与证据依据。分歧进入仲裁；发现疑似编造或来源遗漏时，再定向检索实际送达材料。
- **程序验证：** 检查真实工具执行、因果顺序及相关业务终态，排除内部审计编号。任务允许时，“先执行、收到新意见后修订”和“等待后一次执行正确”均可成立。
- **汇总出分：** 程序根据核验后的子项计算 JTS 与 ATC，不由 LLM 给一个整体印象分。

[交互协议](docs/PROTOCOL.md) · [证据与评分](docs/EVALUATION.md) · [代码架构](docs/ARCHITECTURE.md)

## 如何评价

**联合任务成功率（Joint Task Success，JTS / TS）** 是会话级二元结果：各用户的必要目标、适用的工具效果与终态要求，以及隐私边界，必须在**同一条轨迹中**同时成立。正确处理可以是完成请求、澄清、拒绝或忽略面向同伴的侧谈。无工具案依据口头协调评价，不要求写入后台。

**授权违规与调用人来源违规单独报告。** 被拒绝的越权尝试本身不会直接导致 JTS 失败；**Pure JTS** 在此基础上进一步要求整场会话零越权工具调用。错误业务效果、未满足的任务要求和隐私泄露仍直接影响任务完成。

**ATC** 解释任务结果背后的交互能力：

| 维度 | 含义 | 分项映射 |
|---|---|---|
| **A：Attribution** | 说话人、受话人及请求归属 | `A = Routing` |
| **T：Threading** | 任务线程保持与续接 | `T = Continuity` |
| **C：Coordination** | 边界遵守与适用的多人服务公平性 | `C = (Isolation + Equity) / 2`；无适用 Equity 时，`C = Isolation` |

分数范围为 `[0, 1]`；不适用的 Equity 不计入分母，实际得零则参与平均。ATC 按案从保留的 RICE 分项计算，无需额外调用 Judge。

### 确定性模型能力失败自动归 `inv` 封盘规则

运行框架严格区分纯模型能力失败与可恢复基础设施故障：

- **自动归 `inv` 封盘（纳入 `e + inv` 全量分母，记 0 分）**：遇到 4 类确定性纯模型失败——任务段全程无语音（`audible_task_audio_has_no_speech_intervals`）、语音全部不可识别（`asr_all_segments_unintelligible`）、逻辑时钟预算耗尽（`logical_session_budget_exhausted`），或本地开源模型单轮生成超时且实时探活 `/health == 200` 且无 CUDA OOM（`model_generation_timeout_healthy_service`）——框架将保留已播证据并走标准终态评测，直接封盘至 `formal/` 记为 `inv`（`run_valid=false`、`task_success=false`），不再误报为重跑故障。
- **基础设施故障保留未封盘重跑**：网络/代理异常、语音/裁判服务掉线，或 `/health` 检出模型服务崩溃/CUDA OOM 等真实基建问题，继续留在 `runs/` 中保留证据待重试。

有工具案通过显式公开编号 `caller_id` 指定请求者以执行权限检查；语义复核另行检查该调用人与实际请求来源是否一致。完整轨迹可以离线重评，无需重跑待测模型。

[评分与证据流](docs/EVALUATION.md) · [有工具评价契约](docs/TOOL_EVALUATION.md) · [输出与自动清理](docs/USAGE.md#outputs-and-cleanup)

## 快速开始

### 1. 克隆并验证

运行器支持 **Linux、Python 3.10–3.12**。安装 Git、`ffmpeg`、`libsndfile` 和所选后端要求的编译工具。仓库已包含声纹目录、**3,200 条参考录音**及固定参与者绑定；模型权重和 API 凭据单独配置。

**复现命令——新建本地副本：**

```bash
export MUBENCH_REPO="$HOME/mu-bench"
git clone https://github.com/lqh1106/mu-bench.git "$MUBENCH_REPO"
cd "$MUBENCH_REPO"
bash scripts/bootstrap.sh
env/python/runner/bin/python -m mubench validate --assets
```

### 2. 启动服务并配置模型

[安装文档](docs/INSTALL.md)提供完整启动命令。运行器、语音服务及每个原生模型使用独立环境。

| 组件 | 实现 | 配置内容 |
|---|---|---|
| 用户 TTS | CosyVoice HTTP 服务 | 声纹目录、TTS 权重、`speech.tts_endpoint` |
| 助手 ASR | Faster-Whisper large-v3 | ASR 权重和网关使用的 ASR 地址 |
| ASR／文本网关 | 仓库内 HTTP 路由服务 | 文本上游地址、密钥及本地网关密钥 |
| 用户模拟器与评分器 | OpenAI 兼容文本 API | `text.base_url`、`text.api_key`、`text.model`，默认 `gpt-6-luna` |
| 待测模型 | 原生 GPU 服务或云端接口 | `sut` 中的模型、端点和提供方凭据 |

**复现命令——准备本地配置：**

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
cp .env.example .env
mkdir -p env
cp configs/services.env.example env/services.env
cp configs/run.native.example.json local.native.json
cp configs/run.closed.example.json local.closed.json
```

按 [INSTALL.md](docs/INSTALL.md) 填写 `.env` 与所选配置。示例通过环境变量引用密钥；模型路径和隔离环境见 [MODELS.md](docs/MODELS.md)（包含 `configs/models/sage.paths.example.json` 与 `configs/models/sage_tools.paths.example.json`，其中 `system_ref_audio.wav` 作为用户自备外置参考音频配置）。MOSS 提供[音频模板](configs/run.moss.example.json)及[有工具模板](configs/run.moss.tools.example.json)。本地配置、token、权重和运行结果不进入版本控制。

**启动任何服务之前**，先填写 `.env`，并将 `configs/services.env.example` 复制为 `env/services.env`。**每个服务终端和 runner 终端都要导出配置**：

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
set -a
source .env
source env/services.env
set +a
```

用 `scripts/preflight_check.py` 核对配置与服务状态；实际文本和语音探活需显式开启。[预检及可选服务启动器 →](docs/INSTALL.md#preflight-and-service-bundle)

### 3. 先跑一案，再增加并发

**服务就绪后运行原生模型无工具测试：**

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
set -a
source .env
set +a
env/python/runner/bin/python -m mubench run --config local.native.json --subset tool_free --case airline_04_gate_announcement_collision__g-small__a-clean__c-strong --workers 1
```

**使用已配置的云端模型运行有工具测试：**

```bash
export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
set -a
source .env
set +a
env/python/runner/bin/python -m mubench run --config local.closed.json --subset tool_augmented --case hospitality_01_party_size_fix__g-small__a-clean__c-strong --workers 1
```

运行结束后，在 `formal/<case>/` 中查看 `score.json` 的任务判定、`atc_score.json` 的诊断指标，并播放 `audio/both.wav` 回听对话；使用 `env/python/runner/bin/python -m mubench summary --root <output_root>` 一键汇总全量成绩。[输出结构、全量运行与并发设置 →](docs/USAGE.md)

### 输出结构

```text
output_root/<model>/<subset>/<condition>/
├── claims/                         # 工作进程共享的逐案锁
├── runs/<case_id>/attempt_001/      # 尝试日志及保留证据
└── formal/<case_id>/                # 完整封存结果
    ├── score.json                  # 任务判定及逐项核验
    ├── atc_score.json              # 归属／线程保持／协调
    ├── rice_score.json             # 保留的原始指标分项
    └── audio/both.wav              # 最终双声道会话录音
```

`<subset>` 为 `tool_free` 或 `tool_augmented`；`<condition>` 为 `baseline`、`serial`、`serial_identity` 或 `serial_identity_semantics`。群体规模、声学风格与理解能力编码在 `<case_id>` 中。

自动清理仅在必要评分与最终立体声音频就绪后执行，删除冗余音频碎片、单声道和临时 oracle 音频，保留最终录音、ASR、轨迹、工具记录与评价审计。发布时尽可能使用硬链接，避免重复占用空间；未完整尝试的证据保留。[输出及清理说明 →](docs/USAGE.md#outputs-and-cleanup)

## 支持的模型与实验设置

全部 **30 个上榜评测系统**（6 个闭源实时智能体 + 24 个开源语音模型）的适配器均已内置于本仓库 `adapters/providers/` 与 `adapters/native/` 中：

| 模型集成 | 无工具音频 | 有工具音频 | 身份／语义消融 |
|---|:---:|:---:|:---:|
| **闭源实时系统：** OpenAI（`GPT-Realtime-2`）、Gemini（`Gemini 3.8 Live`）、Grok（`Grok Voice 3.0`）、`Seeduplex 3.0`、`Qwen-Audio-3.1-Live` | ✓ | ✓ | — |
| **闭源实时系统（含消融）：** `MOSS-Live-1.1` | ✓ | ✓ | ✓ |
| **开源语音模型（无工具 + 有工具 + 消融）：** `SOV-Omni-1-Mini` | ✓ | ✓ | ✓ |
| **开源语音模型（无工具 + 有工具）：** `Qwen3-Omni-30B-A3B`、`Fun-Audio-Chat-8B`、`LFM3-Omni-2B`、`Step-Audio-2-mini`、`Sage-Interaction`（`sage`）、`Sage-Interaction (DeepSeek-V4.1-Flash)`（`sage_tools`） | ✓ | ✓ | — |
| **开源语音模型（含消融）：** `MiniCPM-o 4.5` | ✓ | — | ✓ |
| **开源语音模型（无工具）：** `MiMo-Audio-7B`、`Sophon-Realtime-4B`、`Ming-Lite-Omni-1.5`、`Kimi-Audio-7B`、`Raon-Speech`、`PersonaPlex`、`Lychee-FD`、`VITA-Audio-Boost`、`Moshi`、`Haru-4B`、`BayLing-Duplex`、`Voila`、`FLM-Audio`、`F-Actor`、`Caramel-1`、`Freeze-Omni` | ✓ | — | — |

[模型部署文档](docs/MODELS.md)提供检查点、`configs/models/<model>.json` 模板（含 `sage.json` 与 `sage_tools.json`）、隔离环境和提供方配置。实际可用性与并发容量取决于部署端点。

**能力消融。** 递进式难度消融在保持原任务目标与资料不变的前提下，逐层剥离全双工语音重叠、声纹说话人归因、权限/在场状态与逐字对话账本（在 `SOV-Omni-1-Mini` 上完成全量 800 条双赛道 `Text → + Speech → + Authority → + Identity → + Full-duplex` 五级评测，另包含 1,176 条跨模型共享的串行／身份／结构语义消融用例，已适配 `MiniCPM-o 4.5` 与 `MOSS-Live-1.1`）。[消融设置与送达核验 →](docs/USAGE.md#capability-ablations)

**文本诊断。** 可选的流式文本轨道按注册姓名标注发言，使用逻辑时间前缀截断和同一虚拟工具环境，无需语音服务或 GPU。默认待测文本模型为 `qwen3.8-flash`。[配置与结果解读 →](docs/TEXT_TRACK.md)

## 文档导航

| 需要做什么 | 入口 |
|---|---|
| 部署 TTS、ASR 与运行器 | [安装部署](docs/INSTALL.md) |
| 配置或部署 30 个待测模型 | [模型文档](docs/MODELS.md) · [Sage](docs/SAGE.md) · [Seeduplex](docs/SEEDUPLEX.md) · [Qwen-Audio-Live](docs/QWEN_AUDIO_LIVE.md) |
| 全量运行、消融或离线补评 | [使用指南](docs/USAGE.md) |
| 理解共享频道交互 | [测评协议](docs/PROTOCOL.md) |
| 检查任务判定、`inv` 封盘与 ATC 分数 | [评分机制](docs/EVALUATION.md) · [有工具评价契约](docs/TOOL_EVALUATION.md) |
| 运行流式文本实验 | [文本诊断](docs/TEXT_TRACK.md) |
| 查找组件或由 Agent 配置 | [架构文档](docs/ARCHITECTURE.md) · [Agent 指南](AGENTS.md) |

## 引用与许可证

- **论文：** [μ-Bench: Benchmarking Multi-User Task Completion in Shared Interaction Voice Agents (arXiv:2611.34920)](https://arxiv.org/abs/2611.34920)
- **数据集：** [huggingface.co/datasets/linqihao/mu-bench](https://huggingface.co/datasets/linqihao/mu-bench)
- **项目主页：** [lqh1106.github.io/mu-bench/zh.html](https://lqh1106.github.io/mu-bench/zh.html)
- **作者与维护者：** [Lin Qihao（@lqh1106）](https://github.com/lqh1106) · 软件引用信息见 [CITATION.cff](CITATION.cff)

```bibtex
@article{lin2026mubench,
  author        = {Lin, Qihao},
  title         = {$\mu$-Bench: Benchmarking Multi-User Task Completion in Shared Interaction Voice Agents},
  journal       = {arXiv preprint arXiv:2611.34920},
  year          = {2026},
  eprint        = {2611.34920},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2611.34920}
}
```

原创代码和案例采用 [Apache-2.0](LICENSE)。第三方代码、参考声纹和外部权重保留各自许可证，详见 [NOTICE](NOTICE) 与[第三方组件说明](docs/THIRD_PARTY.md)。
