# 基于最新 vLLM-Ascend main 的 PCP Decode 负载均衡——实验报告

**日期**：2026-12-05  
**状态**：六个受控场景、双节点 ABBA，全部波次有效

## 摘要（TL;DR）

将 PCP decode 负载均衡策略（线性 q·c 代理 + 压平护栏）rebase 到最新的 vLLM-Ascend `main`，并在 16 卡 A3 节点上针对六种受控 decode 负载进行评估。该策略在所有“热点集中”负载下保留收益，在“平坦”负载下保持中性：

| 场景 | RR（tok/s） | LB（tok/s） | Δ |
|---|---:|---:|---:|
| single_hot 221K | 868 | 934 | **+7.59%** |
| hot_quarter 245K | 931 | 962 | **+3.35%** |
| hot_quarter 221K int8 | 496 | 503 | **+1.42%** |
| single_hot 254K bf16-idx | 930 | 930 | **0.00%** |
| single_hot 254K int8-idx | 930 | 938 | **+0.80%** |
| single_hot 442K | 265 | 267 | **+0.54%** |

![性能对比](figures/fig_performance.svg)

*图 1. (a) 各策略的稳态 decode 吞吐（12 波均值 ± 95% 置信区间）。(b) LB 相对 RR 的提升及 bootstrap 95% 置信区间；虚线表示打平线。*

## 0. 交付物结构

本目录自包含，可在其它机器上按文档复现，不依赖原实验环境：

```
lb_main_20261205/
├── README_CN.md                        # 交付包入口
├── REPORT_PCP_LB_MAIN_20261205_CN.md   # 本文件（中文）
├── REPORT_PCP_LB_MAIN_20261205.md      # 英文版
├── DESIGN_AND_EXPLORATION_CN.md        # 设计原理与探索过程（中文）
├── DESIGN_AND_EXPLORATION.md           # 设计原理与探索过程（英文）
├── results.json                        # 波级统计（节点已匿名化）
├── figures/fig_performance.svg         # 图 1
├── dataset/                            # 数据集构造（代码 + 说明 + 指纹 + 校验）
│   ├── DATASET_README_CN.md
│   ├── DATASET_MANIFEST.json
│   ├── verify_dataset.py
│   ├── cases.py
│   ├── prepare_data.py
│   ├── prefix_cache.py
│   └── run_serving.py
└── bench/                              # 服务/客户端/编排脚本与配置
    ├── README_BENCH_CN.md
    ├── run_arm.sh
    ├── run_abba.sh
    ├── launch_server.py
    ├── preflight.py
    ├── run_serving.py
    ├── server_config_*.json
    ├── code_requirements.json
    └── PINS.txt
```

策略的设计原理、关键取舍与完整探索过程见 `DESIGN_AND_EXPLORATION_CN.md`（英文版 `DESIGN_AND_EXPLORATION.md`）。

## 1. 被测改动

- vLLM-Ascend 分支 `pcp_decode_load_balance_latest_fix`（在 `main` 之上 11 个 commit）：8 个负载均衡 commit + 3 个集成修复。
- 基线：`cae9b2175`（实验时的 vLLM-Ascend `main`）。
- vLLM：`65ada0c40`——该 vLLM-Ascend main 的 `.github/vllm-main-verified.commit`（Main2Main 配对）。
- 头 commit：`05a6a594c`。

三个修复在当前 `main` 上是必需的（它们不改变策略本身）：
1. `_iter_rank_chunks` 入口闸门：`dcp_world_size <= 1` → `not is_decode_sharded`——否则在 DCP=1 下计划会被绕过。
2. 计划构造使用有效阶段掩码（`apply_prefill_as_decode_mask(..., _dispatch_prefill_runs_as_decode_np)`），与上游对单 token prompt 尾部的重分类保持一致。
3. dispatch 元数据校验比对同一个有效掩码。

## 2. 环境

| 项 | 值 |
|---|---|
| 硬件 | 每节点 16× Ascend 910A3（TP×PCP = 16 ranks） |
| 镜像 | `antsys/vllm:nightly-main-a3-openeuler-20261203142956_aarch64`（CANN 9.3.0） |
| torch / torch_npu | 2.10.0+cpu / 2.10.0.post7 |
| vLLM | 65ada0c40（Main2Main 钉版） |
| vLLM-Ascend | `pcp_decode_load_balance_latest_fix` @ 05a6a594c（base cae9b2175） |
| `VLLM_VERSION` | 0.34.1（原生车道；该钉版下不能设为 0.34.0） |
| 前缀缓存 | 开启；block size 128 |
| Graph 模式 | `FULL_DECODE_ONLY` |
| HCCL_BUFFSIZE / _EP | 256 MiB（PCP8）或 512 MiB（PCP16） |

## 3. 实验协议

- **拓扑**：每个场景在两台独立的 16 卡节点上运行。两台节点同时运行同一实验臂；两个副本合并统计（与历史 §20–§23 双节点协议一致）。
- **ABBA 顺序**：`rr_a → lb_a → lb_b → rr_b`；每臂 3 个测量波；每种策略共 12 波。
- **服务端**：每臂启动全新进程（`serve.sh <policy> perf`），通过 `/v1/models` 轮询就绪，臂之间停服务，以消除 graph capture 与分配器残留。
- **有效性门槛**（全部波次通过）：`preemptions == 0`、`prefix_cache_verified == true`、缓存命中率符合预期的 0.986–0.988、稳态窗口有效。

## 4. 数据集构造

数据集由 `cases.py` 定义、`prepare_data.py`（通过运行中服务的 tokenizer）物化。`batch = pcp × requests_per_rank`。构造要点：

- **token 来源**：先向运行中的服务 `POST /tokenize` 一段固定文本，得到该 checkpoint tokenizer 下的合法 token ID 池；
- **随机性**：固定种子 `20261014`；每条请求前 `min(64, length)` 个 token 从池中随机抽取，剩余长度用随机旋转后的 token 池循环填充；首 32 token 必须互不相同（防止首个 block 碰撞）；
- **共享长前缀**：所有长请求（同场景内长度相同）共享第一条约 99% 的公共前缀，按 128 block 向下对齐；实际对齐命中率 0.9828–0.9883；
- 每条短请求固定 512 token。

完整的构造算法、逐场景生成命令、数据集 JSON 结构、全部 sha256 指纹与校验方法见 `dataset/DATASET_README_CN.md`、`dataset/DATASET_MANIFEST.json` 与 `dataset/verify_dataset.py`。

Case 规则：

- `single_hot_{X}`：长请求位于索引 `i % pcp == 0` → 每个 PCP ordinal 各一条长请求。RR 下所有长请求都落在 PCP rank 0；这正是均衡能带来收益的负载。
- `hot_quarter_{X}`：长请求位于索引 `i % pcp < pcp/4` → 长请求集中碰撞在四分之一的 rank 上。

| 场景 | 拓扑 | Batch | 长请求长度 | 长请求数 | 短请求数 | out / warmup / window | KV / indexer | 服务端配置 | 数据集 |
|---|---|---:|---:|---:|---:|---|---|---|---|
| single_hot 221K | TP2×PCP8 | 64 | 226,304 | 8 | 56 | 384 / 64 / 240 | bf16 KV / bf16 idx | `256k_kv97_out384.json` | `data/sh221k` |
| hot_quarter 245K | TP1×PCP16 | 64 | 250,880 | 16 | 48 | 640 / 64 / 384 | int8 KV / bf16 idx | `pcp16_320k_idxbf16.json` | `data/hq245k` |
| hot_quarter 221K int8 | TP2×PCP8 | 32 | 226,304 | 8 | 24 | 640 / 64 / 384 | int8 KV / int8 idx | `221k_int8.json` | `data/hq221k_i8` |
| single_hot 254K bf16-idx | TP1×PCP16 | 64 | 260,096 | 4 | 60 | 640 / 64 / 384 | int8 KV / bf16 idx | `pcp16_320k_idxbf16.json` | `data/sh254k_bf16` |
| single_hot 254K int8-idx | TP1×PCP16 | 64 | 260,096 | 4 | 60 | 640 / 64 / 384 | int8 KV / int8 idx | `pcp16_320k_idxfp8.json` | `data/sh254k_i8idx` |
| single_hot 442K | TP2×PCP8 | 16 | 452,608 | 2 | 14 | 640 / 64 / 384 | int8 KV / int8 idx | `kv97_long452608_c8.json` | `data/sh442k` |

两个 254K 场景的 case、pcp、requests_per_rank 相同，因此数据文件完全相同（仅服务端 KV/indexer 精度不同）。

## 5. 指标定义

- 客户端：`run_serving.py`，`--output-tokens 384`（PCP8 221K）或 `640`（其余）；warmup 64；稳态窗口 240/384。
- `steady_output_tps = 公共稳态窗口内产出 token 总数 / 窗口时长`；窗口从“所有请求完成 prefill 且各自产出 `warmup_tokens+1` 个 token”之后开始，再统计每条请求 `window_tokens` 个 token。
- 每策略统计量：12 波均值；须线：95% 置信区间（`t` 分布，df=11）。
- Δ：`mean(LB)/mean(RR) − 1`；置信区间：对波级样本做百分位 bootstrap（20,000 次重采样，seed 20261205）。

## 6. 结果

| 场景 | RR 均值 ± 95% CI | LB 均值 ± 95% CI | Δ（95% CI） |
|---|---:|---:|---:|
| single_hot 221K | 868.34 ± 2.28 | 934.27 ± 1.44 | **+7.59%** [+7.32, +7.88] |
| hot_quarter 245K | 931.15 ± 0.79 | 962.39 ± 1.22 | **+3.35%** [+3.22, +3.49] |
| hot_quarter 221K int8 | 495.59 ± 1.13 | 502.63 ± 0.68 | **+1.42%** [+1.18, +1.65] |
| single_hot 254K bf16-idx | 929.64 ± 2.38 | 929.61 ± 2.09 | **0.00%** [-0.29, +0.28] |
| single_hot 254K int8-idx | 930.30 ± 3.71 | 937.70 ± 6.62 | **+0.80%** [+0.12, +1.52] |
| single_hot 442K | 265.17 ± 1.48 | 266.61 ± 1.80 | **+0.54%** [-0.18, +1.31] |

与早期测量对比（同一策略，早期钉版/协议）：

| 场景 | 本工作（均值 Δ） | 历史新 LB 记分卡 |
|---|---:|---:|
| single_hot 221K | +7.59% | +8.35% |
| hot_quarter 245K | +3.35% | +4.00% |
| hot_quarter 221K int8 | +1.42% | +1.35% |
| single_hot 254K bf16-idx | 0.00% | −0.02% |
| single_hot 254K int8-idx | +0.80% | +0.02% |
| single_hot 442K | +0.54% | −0.25% |

排序与量级一致；剩余差异可归因于镜像/钉版代际（CANN 9.3 nightly、vLLM main2main 65ada0c40）以及统计口径（均值 vs 历史中位数）。

逐节点一致性：

| 场景 | 节点 A Δ | 节点 B Δ |
|---|---:|---:|
| single_hot 221K | +7.36% | +7.83% |
| hot_quarter 245K | +3.25% | +3.46% |
| hot_quarter 221K int8 | +1.56% | +1.28% |
| single_hot 254K bf16-idx | -0.09% | +0.09% |
| single_hot 254K int8-idx | +0.95% | +0.64% |
| single_hot 442K | +1.20% | -0.11% |

**解读.** 热点集中型负载取得收益（均值 +7.59% / +3.35% / +1.42%；中位数口径约 +7.58% / +3.30% / +1.58%），原因是 LB 把长上下文拖尾从单个 PCP rank 上移走。平坦负载保持打平（均值 0.00% / +0.80% / +0.54%；中位数口径约 +0.09% / +0.62% / +0.02%），说明压平护栏阻止了早前平坦 case 中测到的“摊平税”。没有任何场景出现回退。

## 7. 复现步骤

脚本、服务配置与钉版指纹见本交付目录 `bench/`（用法详见 `bench/README_BENCH_CN.md`）；数据集构造见 `dataset/`。

```bash
# 变量：指向本机源码、交付目录与运行根目录
export VLLM_DIR="$HOME/src/vllm"
export VLLM_ASCEND_DIR="$HOME/src/vllm-ascend"
export DELIVERABLE="$HOME/lb_deliverable/lb_main_20261205"
export BENCH="$DELIVERABLE/bench"
export RUNROOT="$HOME/lb_run"

# 1) 两仓钉版并安装
git -C "$VLLM_DIR" checkout 65ada0c40
git -C "$VLLM_ASCEND_DIR" checkout 05a6a594c      # 或 fetch 交付的 pcp_decode_load_balance_latest_fix 分支后 checkout
pip install -e "$VLLM_DIR" --no-build-isolation
pip install -e "$VLLM_ASCEND_DIR" --no-deps --no-build-isolation

# 2) 按 dataset/DATASET_README_CN.md 生成数据集到 $RUNROOT/data/<场景键>，
#    再用 manifest 校验重建结果
python "$DELIVERABLE/dataset/verify_dataset.py" \
  "$RUNROOT/data" "$DELIVERABLE/dataset/DATASET_MANIFEST.json"

# 3) 把 bench/server_config_*.json 中的 model_path 改成本机 checkpoint 路径
# 4) 双节点 ABBA（两台节点共享 BENCH/RUNROOT，配置免密 ssh）
export NODES="node-a node-b"
bash "$BENCH/run_abba.sh" sh221k
```

场景键：`sh221k`、`hq245k`、`hq221k_i8`、`sh254k_bf16`、`sh254k_i8idx`、`sh442k`。单臂调试可用：

```bash
BENCH="$BENCH" RUNROOT="$RUNROOT" bash "$BENCH/run_arm.sh" sh221k rr_a round_robin
```

## 8. 说明与局限

- 绝对 TPS 与当前镜像/钉版绑定；跨环境应比较 Δ，而非绝对数值。
- 每个场景只在固定 batch 下使用一种受控上下文分布；这是策略 A/B 对比，不是负载扫描。
- 实验期间发生过两次节点级引擎重启（`EngineDeadError: cancelled`）；受影响的臂已重跑到每种策略 12 波全部有效。表中不包含任何无效波。
- 该钉版要求 `VLLM_VERSION=0.34.1`：vLLM-Ascend 中的版本闸门与 0.34.0 比较，强制设为 0.34.0 会在 post-0.34 API 上误选 legacy 车道。


## 附录 A. 被测 commit 栈（`pcp_decode_load_balance_latest_fix`）

```
05a6a594c fix: compare dispatch metadata against the effective phase mask
01a610b9b fix: build decode plan with the effective prefill-as-decode mask
0b6f84bcb fix: decode-balance owners bypassed at DCP=1 (restore not is_decode_sharded gate)
48f406e77 Fix duplicated get_num_tokens_for_dispatch shadowing after rebase merge
d8c761f21 Fix Literal import and planned-owner guard merge after rebase onto main
7c896ce20 Weight the decode balance proxy by scheduled queries
c5de40952 Use attention_work in baseline accumulation after dense proxy removal
62db39ee6 Drop the dense decode-balance cost proxy
747513578 Enable decode load balance under PP + speculation
c539199d3 Linear indexer proxy and flatten guard for decode load balance
e99c9bc0e Add decode owner load-balance policy for sharded decode
```

基线：vLLM-Ascend `main` @ `cae9b2175`；vLLM @ `65ada0c40`。

涉及的生产文件：`vllm_ascend/ascend_config.py`、`vllm_ascend/worker/v2/pcp_manager.py`、
`vllm_ascend/worker/v2/model_runner.py`、`vllm_ascend/patch/worker/patch_model_runner.py`，
以及文档与单测（`tests/ut/worker/test_pcp_decode_balance.py`、`test_pcp_manager_v2.py`、
`test_model_runner_v2.py`）。

## 附录 B. 原始产物

- 波级统计：`results.json`（与本文件同目录）。
- 各臂日志：`$RUNROOT/ablation_ladder/seven/<场景键>/<臂名>_<节点标签>/`。
- 钉版 bench 配置与驱动：本交付目录 `bench/`。