# PCP Decode Load Balance：设计原理与探索过程

本文记录新 LB（load balance）策略的设计动机、算法原理、关键取舍，以及从最初版本到最新 main 六场景验证的完整探索过程。实验口径与最终结果见 `REPORT_PCP_LB_MAIN_20261205_CN.md`。

---

## 1. 问题：PCP 分片 decode 的拖尾 rank

MRV2 的 PCP（prefill-context parallel）在 decode 阶段把请求按 owner rank 分片：每个 rank 只对本 rank 的请求做 attention，KV 与 hidden 通过集合通信汇集。默认 `round_robin` 按 decode 请求的序号轮转分配 owner：

```
owner(req_i) = i % pcp_size
```

当负载由少数超长上下文请求主导时，这个规则会把所有长请求放到同一个 rank。以本项目的 `single_hot_221K` 为例（PCP=8、batch=64、8 条 226K 长请求位于索引 0,8,16,…）：

- RR 下 8 条长请求的序号都是 `i % 8 == 0`，全部落在 **rank 0**；
- rank 0 每步要扫描 8 条长上下文，其余 7 个 rank 只有 512-token 短请求；
- 整个 decode 步的完成时间由最慢的 rank 0 决定，形成 **straggler**。

profile 显示，RR 下热 rank 与冷 rank 的差异几乎全部来自 indexer 的上下文扫描（c-scan）：hot 组约 1.60 ms/step，冷组约 0.84 ms/step；MoE、通信等路径基本均匀。因此 LB 的目标不是“让每 rank token 数相等”，而是**把长上下文扫描从单个 rank 上搬走**。

## 2. 设计目标与约束

设计必须同时满足：

1. **零额外集合通信 / 零 device 同步**：计划只能使用 scheduler 已经给出的 CPU 元数据，不能为了均衡引入新的 collective 或等待。
2. **确定性**：每个 PCP rank 独立推导出相同 owner，不能依赖跨 rank 广播。
3. **正确性优先**：任何容量不足、计划失效或元数据不一致都必须安全回退或直接报错，不能静默改变语义。
4. **不劣化平坦负载**：热点负载要收益，平坦负载必须打平；不能出现“全体付税、峰值没削掉”的布局。
5. **兼容 graph / PP / 投机**：FULL graph 的行桶、PP 各 stage 的独立推导、MTP verify 的 q>1 都要正确处理。

## 3. 核心设计

### 3.1 代价代理：`q · c`

对每条 decode 请求，每步有 `q` 个 scheduled query token，每条 query 要扫描该请求已计算的 `c` 个 KV 位置：

```
work(req) = q × c
```

选择这个线性代理的原因：

- 稀疏 attention 在 top-k 选择之后，单条 query 的扫描成本与上下文长度近似线性；
- indexer 的 c-scan 是 decode 的主要不对称来源，`c` 直接刻画它；
- 当 q 均匀（普通 decode q=1，GLM MTP verify q=k+1 恒定）时，公共 q 因子在排序和护栏比值中抵消，退化为纯 `c` 布局；
- 当 q 混合（draft trimming、收尾请求）时，`q·c` 仍然反映真实工作量，避免“代理看起来平衡、实际不平衡”。

早期曾实现 dense 代理 `q*c + q*(q+1)/2`，用于近似 causal attention 的三角项。后续实验表明：

- 均匀 q 下它与 linear 产生完全相同的布局；
- 500 次混批扫描中，linear guard 放行了 372 个“代理 1.01 / 真实 1.29”的坏布局，`q·c` guard 只放行 221 个；
- dense 形式没有带来额外收益，最终被删除（净减约 34 行），只保留 linear。

### 3.2 贪心放置：行数优先，扫描量破平

按 `work` 从大到小处理每条 decode 请求，把它放到满足容量约束、且排序键最小的 rank：

```
key(rank) = (该 rank 已有 decode 行数, 该 rank 已有 work 和)
```

字典序的含义：

- **行数优先**：让各 rank 的 decode 行数尽量相等，FULL graph 的 bucket 形状才能跨 rank 对齐；
- **work 和破平**：行数相同时选择当前扫描量最小的 rank，把长请求搬离热点。

请求按稳定顺序遍历，rank 平局按 rank 编号决定，因此所有 PCP rank 不需要通信就能推导出相同 owner。

### 3.3 容量约束

候选 rank 必须同时满足：

- **请求行容量**：`prefill_rows + decode_rows < local_request_capacity`，其中容量由本地 input buffer 与 block table 行数决定；
- **token 预算**：`prefill_tokens + decode_tokens + q <= token_capacity`，其中

```
token_capacity = min(ceil(factor × total_scheduled_tokens / pcp_size), local_token_buffer)
```

`factor` 默认 1.5，是相对全局每 rank 平均值的软预算；物理 buffer 与 graph 容量始终是硬约束。

- 一条请求不会被拆分到多个 owner；
- prefill 分片保留上游原有的切分方式，只占用容量，不参与负载目标；
- 任何一条请求找不到可行 rank，或 prefill 已经超预算，立即整体回退 `round_robin`。

### 3.4 压平护栏（flatten guard）

仅靠贪心不够。总扫描工作量与放置方式无关，**任何“压平”都会抬高每 rank 的平均值**。如果重排后峰值仍然远高于平均值，说明峰值并没有真正被削掉，只是让所有 rank 分担了一部分，结果是全体变慢。

因此保留 LB 布局需要同时满足：

```
max(new_work) < max(round_robin_work)          # 峰值必须严格下降
max(new_work) <= (1 + τ) × mean(new_work)      # 新峰值必须接近均值
```

其中 `τ = pcp_decode_balance_flatten_guard_tau`，默认 **0.10**。

实测符号与护栏设计自洽：

- `hot_quarter_245K` 重排后 max/mean ≈ 1.02，收益 +4.00%；
- `single_hot_254K` 重排后 max/mean ≈ 3.9，峰值无法削掉，LB 会亏 −2.96%；护栏拒绝后打平；
- `single_hot_442K` max/mean ≈ 7.94，护栏回退 RR，避免 legacy LB 的 −1.60% 劣化。

早期版本曾用“总和不变”的均值护栏，该判据恒为假，永远不会触发；这是探索过程中被纠正的一个设计错误。

### 3.5 计划快照与 dispatch 一致性

计划必须同时决定“怎么分”和“graph 要开多大”，两者不一致会导致 graph 元数据与实际行数错位。

`PCPDecodePartitionPlan` 是一次 step 的冻结快照，包含：

- `req_ids`、`num_scheduled_tokens`、`is_prefilling_np`、`cost_context_lens`；
- `owner_ranks`；
- 每 rank 的 token 数、decode 请求数、prefill 段数、本地行数；
- `max_num_tokens`、`max_num_local_rows`。

使用方式：

1. `model_runner` 在 dispatch 之前，从 scheduler 的 cached/new 请求元数据构造 `cost_context_lens`，调用 `prepare_decode_partition`；不读 device tensor、不等待 event、不增加 collective。
2. `get_num_tokens_for_dispatch` 与 `get_num_reqs_for_dispatch` 直接返回计划的两个最大值，供 graph/DP dispatch 选择桶。
3. `partition_batch` 校验请求顺序、scheduled tokens、有效 phase mask 与计划一致后，才把 `owner_ranks` 交给 `_iter_rank_chunks`。
4. `validate_decode_dispatch` 检查最终 descriptor 的 token/行容量；任何不一致都会清除计划并抛错，而不是静默改布局。

**有效 phase mask**：上游可能把单 token 的 prompt 尾部重新归类为 decode（`_dispatch_prefill_runs_as_decode_np`）。计划构造、dispatch 校验与实际分片必须使用同一个有效 mask，否则会出现“计划用 prefill 视角、执行用 decode 视角”的错位。

### 3.6 PP + 投机

- 每个 PP stage 独立从共享的 scheduler 计数推导计划；确定性算法保证各 stage owner 一致。
- 如果某个 stage 在 PP>1 + 投机 + 存在 decode 请求时丢失计划，会 **fail-loud** 抛错，而不是静默回退 RR，避免跨 stage 行序错位。
- 固定 query 的投机 verify（如 MTP q=4）可以直接使用 LB；自适应投机（adaptive verification）步骤跳过规划，保持原有路径。
- 投机场景下 scheduler 计数可能是乐观估计，只用于 placement 代价；执行长度修正、位置、采样与 draft 恢复路径不变。

### 3.7 配置项

当前支持三个键（写在 `--additional-config`）：

```json
{
  "pcp_decode_balance_policy": "load_balance",
  "pcp_decode_balance_token_factor": 1.5,
  "pcp_decode_balance_flatten_guard_tau": 0.10
}
```

- `pcp_decode_balance_policy`：`round_robin`（默认）/ `load_balance`；
- `pcp_decode_balance_token_factor`：≥1.0 的有限数，候选 rank 的 token 预算系数；
- `pcp_decode_balance_flatten_guard_tau`：≥0 的有限数，压平护栏阈值。

代码位置（均在 vllm-ascend）：

| 位置 | 作用 |
|---|---|
| `vllm_ascend/worker/v2/pcp_manager.py::_balance_decode_owners` | 代价代理、贪心放置、容量约束、压平护栏 |
| `vllm_ascend/worker/v2/pcp_manager.py::prepare_decode_partition` | 生成冻结计划 |
| `vllm_ascend/worker/v2/pcp_manager.py::_iter_rank_chunks` | 入口 gate 与按 owner 分片 |
| `vllm_ascend/worker/v2/pcp_manager.py::get_num_tokens_for_dispatch` / `get_num_reqs_for_dispatch` / `validate_decode_dispatch` | graph/DP dispatch 与一致性校验 |
| `vllm_ascend/worker/v2/model_runner.py` | 从 scheduler 元数据构造 cost 并触发规划 |
| `vllm_ascend/ascend_config.py` | 配置项与默认值 |
| `vllm_ascend/patch/worker/patch_model_runner.py` | MRV2 接线 |
| `tests/ut/worker/test_pcp_decode_balance.py` | 31 项单测：布局、护栏、容量、graph、PP+投机、失败路径 |

## 4. 探索过程

### 阶段 A：问题定位与 legacy LB（§15–§19）

早期 LB 直接用代价启发式做放置，未加压平护栏：

- `single_hot_221K` 复现 **+9.08%**；
- 但 `PCP16 single_hot_254K` bf16 **−2.96%**、int8 **−5.21%**，`single_hot_442K` **−1.60%**，`quarter_221K int8` 仅 +1.47%。

profile 定罪（§19）：RR 的不对称几乎全部来自 indexer 的 c 线性扫描；把扫描压平后峰值虽降，但全体 rank 都要多付扫描成本。dtype 压缩会线性缩小可削峰值，因此 int8 indexer 下劣化更明显。结论：**需要“只削峰、不摊平无效峰值”的护栏**。

### 阶段 B：新 LB 定型与七场景记分卡（§20–§23）

新设计引入：

- 线性代理 `work = c`（当时尚未加 q）；
- 行数优先、扫描和破平的贪心；
- 压平护栏 `max ≤ 1.10 × mean`，且峰值必须严格下降。

结果（历史记分卡，中位数口径）：

| 场景 | legacy LB | 新 LB |
|---|---:|---:|
| single_hot 221K | +9.08% | **+8.35%** |
| hot_quarter 245K | +4.00% | **+4.00%** |
| hot_quarter 221K int8 | +1.47% | **+1.35%** |
| PCP16 single_hot 254K bf16 | −2.96% | **−0.02%（打平）** |
| PCP16 single_hot 254K int8 idx | −5.21% | **+0.02%（打平）** |
| single_hot 442K int8 | −1.60% | **−0.25%（打平）** |

结论：赢家保留，输家全部回到打平，没有新增劣化。此时确定“线性代理 + 行优先贪心 + 压平护栏”的核心结构。

### 阶段 C：投机（MTP）适配（§24–§27、q·c 升级）

- 移除“PP>1 + 投机强制 RR”的保守闸门，加入 PP+投机下计划丢失的 fail-loud。
- PP=1 / PP=2 的 smoke 验证两 stage owner 一致、输出 token 集一致、I1 未触发。
- 首次 MTP 实验的“+0.58% / +0.47%”是几何假象：MTP verify 把稳态批压到 4-hot/batch-32，护栏全程拒绝，LB 实际没有搬 owner，测到的是 RR vs RR 噪声。该结论已更正。
- 改用 `single_hot_127K`、8-hot/batch-64 的 MTP3 几何后，LB 真实生效：双机合并 **+0.05%**，与 RR 打平。机制是 MTP verify `q≡4` 抬高了每请求每步成本，摊薄了热点不均衡的相对差，不是代理失真。
- 为覆盖混批 q，把代理从 `c` 升级为 `q·c`（31 项单测全绿）。127K MTP 复跑双机 **+0.88%**，与 +0.05% 的差异在节点噪声包络内，判定无回归。
- 尝试用 ngram 投机制造真实混批 q：ngram 提议依赖上下文重复模式，而实验数据是随机 token，命中率≈0，q 退化回 1；构造重复 n-gram 数据又会把投机接受率与生成内容耦合，破坏 ABBA 单变量原则。该路径放弃。

### 阶段 D：rebase 后的“收益消失”与大规模归因（§29–§40）

把 LB 链 rebase 到最新 main 后，§21 几何只测到 **−0.20%**，与 rebase 前的 +8.35% 矛盾。随后进行了多轮归因：

- profile（§30）：RR 下 c 差仍有 55×，但 indexer 单次成本只差 **258 µs**，相对 63.7 ms 的步长上限约 **0.4% TPOT**，似乎说明“上游把 c-scan 瓶颈吃掉了”。
- PR 消融、算子迁移、28 个框架 PR 叠加梯、vllm 侧提交梯、检查点二分（§31–§40）：算子无罪、框架 PR 全存活、vllm 侧提交全存活；过渡段检查点在 0.34 配对下出现确定性 livelock，无法测；最终当时的结论是“两库配对演化导致收益消失，且不存在单个凶手 commit”。

**这段结论后来被证明是假阴性。** 根因见阶段 E。

### 阶段 E：根因纠正——LB 在 DCP=1 下空转（§44）

rebase 后的 `_iter_rank_chunks` 入口条件被写成：

```python
if self.dcp_world_size <= 1:
    yield from super()._iter_rank_chunks(...)
    return
```

而本实验拓扑是 **DCP=1**。于是：

- 计划照常生成（trace 里 owner 已经均分、`has_plan=True`）；
- 但入口立即回退到上游 RR；
- 本地分区与计划不一致（`local_matches_assignment=False`），实际执行的仍是 RR。

因此阶段 D 的 profile 测到的是“RR vs RR”，258 µs 的结论与“收益消失”的归因都被污染；§41/§43 等“打平”结论作废。

修复为与生效版本一致的 gate：

```python
if not self.is_decode_sharded:
    yield from super()._iter_rank_chunks(...)
    return
```

同配对重跑：RR 869.05 vs LB 938.70 → **+8.01%**，与远程分支 +7.76%、旧基座 +8.87% 一致。

另外两个集成修复：

1. 计划构造使用有效 phase mask（`apply_prefill_as_decode_mask(..., _dispatch_prefill_runs_as_decode_np)`），修复 one-token prompt 尾部重分类导致的 `PCP partition metadata changed`；
2. dispatch 元数据校验也使用同一个有效 mask，修复随后的 `PCP dispatch metadata changed`。

方法论教训：**判断 LB 是否生效，不能只看计划是否生成，必须验证“本地分区与计划一致”**（trace 的 `local_matches_assignment` 或每 rank 实际分区）。计划均衡 ≠ 分区生效。

### 阶段 F：最新 main 六场景复验（§45）

最终配对：

- vllm-ascend 最新 main `cae9b2175` + 8 个 LB commit + 3 个集成修复（分支 `pcp_decode_load_balance_latest_fix`，代码头 `05a6a594c`）；
- vllm Main2Main 钉 `65ada0c40`；
- CANN 9.3 nightly，`VLLM_VERSION=0.34.1`；
- 双节点 ABBA，每臂 3 波，每策略 12 波。

六场景均值结果：

| 场景 | RR（tok/s） | LB（tok/s） | Δ（95% CI） |
|---|---:|---:|---:|
| single_hot 221K | 868.34 | 934.27 | **+7.59%** [+7.32, +7.88] |
| hot_quarter 245K | 931.15 | 962.39 | **+3.35%** [+3.22, +3.49] |
| hot_quarter 221K int8 | 495.59 | 502.63 | **+1.42%** [+1.18, +1.65] |
| single_hot 254K bf16-idx | 929.64 | 929.61 | **0.00%** [−0.29, +0.28] |
| single_hot 254K int8-idx | 930.30 | 937.70 | **+0.80%** [+0.12, +1.52] |
| single_hot 442K | 265.17 | 266.61 | **+0.54%** [−0.18, +1.31] |

所有波次零抢占、前缀缓存校验通过、稳态窗口有效。结论：**最新 main 下 LB 收益完整保留；此前的“收益归零”是集成 bug 造成的假阴性，不是上游演化吃掉了收益。**

## 5. 相关实验一览

| 实验线 | 结论 | 状态 |
|---|---|---|
| legacy LB（无护栏） | 热点场景 +9%，但 PCP16 254K / 442K 明显劣化 | 已被新 LB 取代 |
| 新 LB 七场景（§20–§23） | 赢家保留、输家打平，无新增劣化 | 有效 |
| MTP PP1/PP2 + 闸门移除（§24–§25） | 4-hot 几何下护栏拒绝，LB 未搬 owner | 结论作废（噪声） |
| MTP3 127K 8-hot（§27） | 与 RR 打平 +0.05% | 有效 |
| q·c 代理升级 | 31 单测全绿，127K 复跑 +0.88%，无回归 | 有效 |
| ngram 混批 q | 数据集无重复模式，q 退化回 1；会引入非对称噪声 | 放弃 |
| rebase 归因梯（§29–§40） | 当时判定“配对演化吃掉收益”、无单 commit 凶手 | 结论作废（LB 空转） |
| 远程分支复测（§42） | +7.76% 存活 | 有效（支持性证据） |
| DCP=1 gate 修复（§44） | +8.01%，与历史收益一致 | **定谳** |
| 最新 main 六场景（§45） | +7.59 / +3.35 / +1.42 / 0.00 / +0.80 / +0.54% | **最终结果** |

## 6. 适用边界与未覆盖路径

- **自适应投机**：使用 adaptive verification 的 step 跳过规划，仍走上游布局；LB 只覆盖固定 query 的 verify。
- **混批 q 的端到端验证**：`q·c` 有单测与扫描证据，但 ngram 等真实混批 q 路径未做端到端性能实验。
- **PP + 投机**：采用 fail-loud 而不是跨 stage hash 广播；计划丢失会直接报错。
- **DSpark/DFlash + PP**：未验证；本工作只覆盖 MTP。
- **A3 之外的硬件**：实验基于 16 卡 A3；其它平台的算子成本结构可能不同。
- **绝对 TPS**：与镜像/钉版配对强相关，只比较同一配对内的 Δ，不跨环境比较绝对值。
- **护栏阈值**：`τ=0.10` 是实测选择，不是理论最优；更换模型/负载应重新验证。

## 7. 如何验证 LB 真的生效

1. 启动参数里 `pcp_decode_balance_policy=load_balance`；
2. trace / 日志中 `has_plan=True`；
3. **本地分区与计划一致**（`local_matches_assignment=True`，或逐 rank 检查实际 owner）；
4. 每波 `preemptions=0`、`prefix_cache_verified=true`、缓存命中率符合数据集 manifest；
5. 只有以上都成立，TPS 差异才能归因于 LB。