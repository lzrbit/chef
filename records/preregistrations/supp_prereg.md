# 补充实验预注册草稿：S1 新任务上的配方迁移、S2 任务序列（2026-11-28 起草，2026-11-30 01:50 定稿）

依据 `docs/supp_plan.md`（用户 11-28："按推荐来"）。本稿写的时候，jl2 第 1 轮还在跑，没有人看过任何 jl2 探针结果、封存组结果，也没有看过新任务的任何训练结果。**定稿时间**：jl2 的 b1–b3 写好 `final_choices.json` 之后、jl2 揭盲之前。第 1.3 节的配方要用到 b1–b3 的选择，这些选择只来自开发集。

## 1. S1 新任务上的配方迁移

### 1.1 任务（按第三轮写定的排名取，不看新结果）

| 任务 | 来源 | 状态 |
|---|---|---|
| libero_spatial_swap_7 | 第三轮 0-3 第 1 名，复核通过，第三轮已采集 | 数据已有 |
| libero_goal_swap_4 | 0-3 第 2 名，复核通过 | 要采集 |
| libero_object_swap_2 | 0-3 第 4 名 | 要采集，并按 0-3 的同一复核规则复核 |

第 3 名 spatial_swap/9 不取：8 个布局上程序的触发都在第 0 步，测不出局部修复（第三轮设计第 1 节）。object_swap/2 复核不过时，按名次取下一个，并写明。

### 1.1a 核实（11-28）

- 第三轮 `round3/config.json` 里的 spatial_swap_7 是 Q-C 任务：两个程序都作主程序，执行收益是 retarget3 0.90、guided3 0.97；保持层 (a) spatial:7，(b) spatial:2、3，(c) goal:8，(d) goal:7。
- **它没有 replay_suites，所以第三轮没有给它建 rep20 回放数据集**。迁移配方如果用 rep20 或 mixF，就要先按第三轮规则给它补建回放池和数据集，只用 CPU。
- 主程序：Q-C 任务两个程序都是主程序。S1 事先定为**用执行收益较高的那个**（spatial_swap_7 上是 guided3），和保留任务的规则一致。
- goal_swap/4、object_swap/2 只有第 0 阶段的初筛和复核数据：8 个和 24 个布局。正式采集要用 `round3.py --root <S1 目录>`，配一份新的 config.json；保持层按第三轮第 2 节的规则选。
- 第三轮流程是从冻结副本跑的，S1 要在现行代码里重跑同一套脚本，并核对采集代码和冻结副本一致（`FROZEN_PILOT_R3.sha256`）。
- **11-29 写定的采集配置**（`$DATA_ROOT/outputs/pilot/supp_s1/config.json`，没有看过任何新任务结果）：保持层和回放池照搬第三轮的同类任务，再按目标谓词核对。
  - goal_swap_4（put the bowl on top of the cabinet），照 goal_swap_1：
    - 保持层：(a) goal:4；(b) goal:8、goal:1（同场景的另外两个碗任务）；(c) spatial:0；(d) libero_10:5。
    - 回放池：libero_object 全部。libero_10:2、8 照例排除。
  - object_swap_2（salad dressing 放进篮子），照 object_swap_0：
    - 保持层：(a) object:2；(b) object:1、3；(c) goal:8；(d) goal:7。
    - 回放池：libero_10，去掉 0、1、2、7、8（篮子和灶台的目标）。
  - 两个任务都不建 scripted 臂，S1 的臂用不到它。主程序由 `round3.py primary` 按执行收益选。
  - spatial_swap_7 用第三轮已有的数据。它的 rep20 在 `supp_s1/datasets/libero_spatial_swap_7/guided3_rep`，回放池同 spatial_swap_0。
  - 封存测试组 itest4（种子 1700–1749）、itest5（1750–1799），三个任务都生成，由 `scripts/supp/s1_layouts.sh` 完成。object_swap_2 缺的第三轮布局组也由这个脚本补齐。
  - 11-29 13:52 布局都已生成并通过 verify。采集代码和冻结副本核对过：采集用到的脚本完全相同，库代码只有新增的内容。

### 1.2 数据和布局

- 修复数据、保持层 (a)–(d)、回放池排除规则，都和第三轮同一套（`docs/pilot_round3_design.md` 第 2–4 节）。主程序按第三轮的执行收益规则选。
- 每个任务新生成两个封存测试组，种子段和 jl2 的 itest2/itest3 不重叠（例如 1700–1799），用 `scripts/cl/make_itest.sh`。

### 1.3 臂（每臂种子 2000、3000）

| 臂 | 定义 |
|---|---|
| v044 | 基座 |
| j_none | 和 jl2 相同 |
| j_data | 和 jl2 相同 |
| best_fixed | 按 jl2 的固定规则，在新任务上跑 4 个固定方法的探针（种子 1000，开发集），从中选出的那个 |
| transfer | 迁移配方（下面写定） |

**迁移配方**（定稿时写成具体数值）：对 jl2 的 3 个原任务、b1–b3 的规则 v2 选择，每个旋钮取 9 个值（3 个任务 × 3 次运行）的众数；连续旋钮取中位数，并按 `jl_schema` 的精度取整。这些旋钮包括数据（p / rep20 / mixF）、λ、τ0、alpha、学习率、steps_mult。新任务上按 steps_mult 和自己的帧数算步数（同 `jl_server.steps_of`）。新任务上不跑 agent，也不在新任务上调参。

**定稿（11-30 01:50，jl2 b1–b3 写完 final_choices 后、最终批次刚开始、未揭盲）**：9 个规则 v2 选择（`loop_b{1,2,3}/final_choices.json` 的 rule）：

| 旋钮 | 9 个值 | 取法 | 迁移配方 |
|---|---|---|---|
| 数据 | rep20 ×5，p ×4 | 众数 | rep20 |
| λ | 0 ×4，0.1 ×2，1 ×3 | 中位数 | 0.1 |
| τ0 | 全部 null | 众数 | null |
| alpha | 0.2，0.25，0.3，0.5，0.6，0.6，1，1，1 | 中位数 | 0.6 |
| 学习率 | 1e-4 ×6，3e-4 ×3 | 中位数 | 1e-4 |
| steps_mult | 1 ×6，2.5 ×3 | 中位数 | 1 |

即 transfer = `{"data": "rep20", "lam": 0.1, "tau0": null, "alpha": 0.6, "lr": 0.0001, "steps_mult": 1.0}`（rep20 + kl 0.1 · lr 1e-4 × 1 steps · alpha 0.6）。这个组合在 9 个选择里没有原样出现过，是按上面的规则逐旋钮合成的；照规则执行，不再改。

### 1.4 判读

- **主比较**：transfer − j_none，按布局配对、3 个新任务平均。学习和保持的下界都 > 0 记"迁移成立"。
- **次要比较**：transfer − best_fixed，用 jl2 H1 的判读（学习下界 > −10 且保持下界 > 0），以及 transfer − j_data。
- 截止时间（11-30 定稿）：S1、S2 在 jl2 最终批次（87 个作业，按每小时 3–4.5 个约 20–30 小时）跑完后才上卡。截止写定为 2026-12-03 18:00（同 jl2）；到时没跑完的部分如实标为未完成、不做判读，是否延期由用户决定。

## 2. S2 任务序列

### 2.1 设置

- **顺序 A**：spatial_swap_0 → goal_swap_1 → object_swap_0。**顺序 B**：object_swap_0 → spatial_swap_0 → goal_swap_1。两个顺序都是事先写定的，不看任何结果。
- 每个阶段训练一个 LoRA，学完后把它合并进权重，作为下一阶段的基座；下一阶段的新 LoRA 从零开始。
- 防遗忘项的参照：KL 的参照策略和 RETAIN 的缩放，都相对**上一阶段合并后的模型**。这是标准持续学习设置下"旧策略"的意思。v044 只作为第 0 阶段的模型。
- 每个阶段结束后，评测所有已学任务（封存测试组，同 jl2 的 itest2/itest3）和保持层 (b)(c)。

### 2.2 臂（每臂种子 2000、3000）

| 臂 | 每个阶段用的配置 |
|---|---|
| seq_none | j_none |
| seq_rep | j_none 加 rep20 自回放；回放池按第三轮规则排除评测任务 |
| seq_full | 该任务在 jl2 上的完整配置（修改记录 2、4：b1–b3 的多数选择） |

**seq_full 定稿（11-30，取自 `jl2_full/ablation.json` 的 full，规则是 b1–b3 的众数、没有多数时取 b1，由 `jl_server.modal_choice` 在看结果前写定）**：

| 任务 | 配置 | 选它的运行 |
|---|---|---|
| spatial_swap_0 | rep20 + kl 0.1 · lr 3e-4 × 2.5 steps | b1、b3 |
| goal_swap_1 | rep20 · lr 1e-4 × 1 steps · alpha 0.6 | b1、b3 |
| object_swap_0 | p + kl 1 · lr 1e-4 × 1 steps · alpha 0.3 | b1（三次只差 alpha 0.3/0.25/0.2，没有多数） |

### 2.3 指标和判读

- **指标**：最后阶段所有已学任务的平均成功率（ACC）；BWT，即每个任务"学完时"和"最后"的成功率之差，在前两个任务上平均；保持层 (b)(c) 相对 v044 的变化。
- **主比较**：seq_full − seq_none 的 ACC 和保持，两个顺序合并。两项下界都 > 0 记"成立"。BWT 只作描述。

### 2.4 要写的代码（定稿前完成并测试）

**11-28 进展**：
- `scripts/learners/merge_adapter.py`：CPU 测试通过。
- `scripts/supp/seq_job.sh`：一个阶段的流程是 训练 →（alpha < 1 时）缩放 → 评测 → 合并；一个阶段完成后，删掉它用过的上一阶段合并模型。
- `scripts/supp/s2_jobs.py`：生成作业。每个阶段都评测 3 个任务的正式计划的并集（17 组、800 回合），所以每个任务在每个阶段之后都有测量。BWT 和前向迁移都能算，回合和 jl2 相同。另加一次 v044 评测。
- safe_queue 能认出 seq_job 的完成标记，下一阶段在上一阶段完成之前不会被派到卡上。有测试。
- 干跑：none 和 rep 两个臂各 12 个阶段作业；full 臂要等 jl2 写好 ablation.json。
- **评测比原估计重**：每个阶段 800 回合。S2 合计估计约 40 GPU 小时，原估计约 30。
- **还没做**：在 GPU 上核对"合并模型"和"v044 + 适配器"在同样输入上的动作是否一致；S2 的分析脚本（ACC、BWT、保持）。都放在 S2 开跑前。

原计划的条目：

- `scripts/agent/train_cfg.sh` 支持从合并后的权重开始训练；新增一个合并 LoRA 的脚本，用 LeRobot / PEFT 的 merge。
- `cl.combo` 的 KL 参照和 RETAIN 缩放都要可以指定参照模型。
- 一个序列驱动：每个阶段训练 → 合并 → 评测，作业走 safe_queue。
- 测试：合并前后在固定输入上的输出一致；KL 参照确实是上一阶段的模型。

## 3. 共同规则

- 封存组照 jl2 处理：评测写进 sealed 目录，最终批次全部结束后才放 UNBLIND。
- 失败和例外照 jl2 第 4 节处理。
- 算力：S1 约 45 GPU 小时，S2 约 30 GPU 小时（`docs/supp_plan.md` 第 2 节）。

## 4. 修改记录

1. **12-01 17:30（S1 的任何正式结果都没读过；`s1_full` 没有 UNBLIND，best_fixed 还没挑）**：1.4 的次要比较 transfer − j_data，判读写明为和 H1 相同（学习下界 > −10 个点，且保持下界 > 0）。原文的 H1 判读只写在 best_fixed 后面，j_data 没写判读。分析脚本 `scripts/supp/analyze_s1.py` 按 1.4 写定，测试 `tests/test_analyze_s1.py` 5 项通过：
   - 主比较 transfer − j_none：每个任务按布局配对，再取 3 个任务的平均；学习、保持下界都 > 0 记"迁移成立"。
   - 水平相对 v044；某个任务上 best_fixed 就是 j_none 或 j_data 时，直接沿用那条臂。
   - 截止 12-03 18:00 之后才出现的 done 标记不算；不完整的臂标"缺正式结果"，不判读。
2. **12-02 13:06，FM 探针的实现修正，判读规则不变**。当时 S1 的正式结果和探针结果都没有读过，`s1_full` 没有 UNBLIND，best_fixed 还没挑。
   - **问题**：原来把 FM 探针直接跑在 `s1probe` 上。冻结的 `retention_fm_loss.py` 要求 config.json 里保持任务（a–d 层）的并集，正好是探针集的 12 个任务，也就是第三轮的那 12 个。
     - S1 的并集多了 libero_object 2（object_swap_2 的 (a) 层），少了 libero_object 0。
     - 因此探针 3 次都在启动时就退出了（12:57–12:58）。
   - **处理**：新建只读视图 `outputs/pilot/s1fm_view/s1probe`。
     - config.json 照抄 s1probe，只把 object_swap_2 的 (a) 层换成 libero_object 0。
     - done/、train/ 链接到 s1probe 的同名目录；`s1probe_fm` 链接到原来的 `s1probe_fm`，所以结果仍写在 `s1_jobs.py pick` 读取的位置。
     - 视图目录里的 README 写明了这些改动。
   - **为什么不影响结果**：
     - best_fixed 的挑选（jl2 的固定规则）只用 (b)(c) 层的 FM dL。这两层按 `s1probe/config.json` 原样取，任务都在探针集里。
     - 探针按任务分批计算损失，(b)(c) 层的数值和 (a) 层填什么无关。
     - 探针代码、探针集和 v044 参照都没有改。
   - **启动前的核对**：在 CPU 上核对过，并集等于探针集，12 个适配器都找到了，3 个任务的 (b)(c) 层都在视图的行里。
