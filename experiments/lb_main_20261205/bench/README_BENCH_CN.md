# 实验脚本使用说明（复现用）

本目录是六个场景全部使用的服务端/客户端脚本、服务配置与钉版指纹，路径全部通过环境变量传入，可直接搬到其它机器使用。

## 1. 文件清单

| 文件 | 作用 |
|---|---|
| `launch_server.py` | 生成 `vllm serve` 参数与环境变量，写入 `launch.json` 证据后 `exec` 服务 |
| `preflight.py` | 校验配置、checkpoint 结构、两仓 commit 与生产文件 sha256 |
| `serve.sh` | `launch_server.py` 的薄封装（`serve.sh POLICY perf ...`） |
| `stop_arm.sh` | 停止单臂服务并等待显存释放 |
| `run_arm.sh` | 单臂全流程：起服务 → 等就绪 → 跑客户端 → 停服务 → 写 `RC`/`DONE` |
| `run_abba.sh` | 双节点 ABBA 编排：`rr_a → lb_a → lb_b → rr_b` |
| `run_serving.py` | 客户端：缓存预热、稳态窗口测量、输出 TPS/TPOT 与有效性字段 |
| `cases.py` / `prepare_data.py` / `prefix_cache.py` | 数据集构造（详见 `../dataset/DATASET_README_CN.md`） |
| `server_config_*.json` | 五个服务配置（六个场景中两个 254K 场景共用服务配置） |
| `code_requirements.json` | 钉版指纹：两仓 commit + 四个生产文件 sha256 |
| `PINS.txt` | 人读版钉版摘要 |

## 2. 前置条件

1. 两个独立的 16 卡 A3 节点（每场景双节点复刻）。
2. 可运行该 checkpoint 的软件栈（本报告环境：CANN 9.3 nightly、torch 2.10.0+cpu、torch_npu 2.10.0.post7）。
3. vLLM `65ada0c40`，vLLM-Ascend `b389a6a2b`（分支 `pcp_decode_load_balance_latest_fix`，基于 `cae9b2175`）。若使用其它 commit，必须同步修改 `code_requirements.json` 并把四个生产文件的 sha256 重钉，否则 `preflight.py` 会拒绝启动。
4. 环境变量 `VLLM_VERSION=0.34.1`（`run_arm.sh` 已设置）。该钉版下**不能**设为 0.34.0，否则版本闸门会误入 legacy 车道。
5. 数据集已按 `../dataset/DATASET_README_CN.md` 放到 `$RUNROOT/data/<场景键>/<case名>.json`。
6. 修改 `server_config_*.json` 中的 `model_path`（占位符 `<MODEL_DIR>/glm-5.2-w4a8`）为本机 checkpoint 路径；也可在调用 `preflight.py` 时用 `--model-path` 覆盖。

安装（示例，按实际目录调整）：

```bash
pip install -e "$VLLM_DIR" --no-build-isolation
pip install -e "$VLLM_ASCEND_DIR" --no-deps --no-build-isolation
```

> `preflight.py` 要求两仓 HEAD 与 `code_requirements.json` 完全一致，并校验四个生产文件的 sha256。换机器后先跑一次 `preflight.py` 确认；若有意使用不同代码，请显式更新指纹并记录。

## 3. 运行

### 3.1 单臂

```bash
export BENCH="$PWD"                 # 本目录
export RUNROOT="$HOME/lb_run"       # 数据集与输出根目录
bash run_arm.sh sh221k rr_a round_robin
```

产物：

```
$RUNROOT/ablation_ladder/seven/<场景键>/<臂名>_<节点标签>/
├── launch.json      # 服务参数、commit、指纹、环境变量
├── server.log
├── client.log       # 每波一行 JSON 测量记录
├── results/         # 客户端汇总
├── RC               # 客户端退出码，0 为成功
└── DONE
```

### 3.2 双节点 ABBA

两台节点需共享 `BENCH` 与 `RUNROOT`（或路径一致），并配置免密 ssh：

```bash
export NODES="node-a node-b"
export BENCH="$PWD"
export RUNROOT="$HOME/lb_run"
bash run_abba.sh sh221k
```

编排顺序为 `rr_a → lb_a → lb_b → rr_b`，每臂两台节点同时启动、各自写 `<臂名>_<节点>` 目录，全部完成后进入下一臂。每个节点每臂 3 波，因此每个策略共 12 波（2 节点 × 2 臂 × 3 波）。

## 4. 场景表

| 场景键 | 服务配置 | 拓扑 | batch | 输出/预热/窗口 token | HCCL MiB |
|---|---|---|---:|---|---:|
| `sh221k` | `server_config_256k_kv97_out384.json` | TP2×PCP8 | 64 | 384 / 64 / 240 | 256 |
| `hq245k` | `server_config_pcp16_320k_idxbf16.json` | TP1×PCP16 | 64 | 640 / 64 / 384 | 512 |
| `hq221k_i8` | `server_config_221k_int8.json` | TP2×PCP8 | 32 | 640 / 64 / 384 | 256 |
| `sh254k_bf16` | `server_config_pcp16_320k_idxbf16.json` | TP1×PCP16 | 64 | 640 / 64 / 384 | 512 |
| `sh254k_i8idx` | `server_config_pcp16_320k_idxfp8.json` | TP1×PCP16 | 64 | 640 / 64 / 384 | 512 |
| `sh442k` | `server_config_kv97_long452608_c8.json` | TP2×PCP8 | 16 | 640 / 64 / 384 | 256 |

## 5. 有效性判定

每波测量记录（`client.log` 中 `"phase": "measure"` 的 JSON 行）必须同时满足：

| 字段 | 要求 |
|---|---|
| `preemptions` | `0` |
| `prefix_cache_verified` | `true` |
| `cache_hit_ratio_actual` | 与数据集 manifest 的对齐命中率一致（本实验 0.9828–0.9883） |
| `valid_window` | `true`，且无 `window_error` |
| `policy_label` | 与服务端 `launch.json` 的 `config.additional_config.pcp_decode_balance_policy` 一致 |

任一波不满足则该波作废，必须整臂重跑；两臂不得混用不同几何的数据。

## 6. 指标

- `steady_output_tps = 公共稳态窗口内产出 token 总数 / 窗口时长`。
- 稳态窗口起点：所有请求完成 prefill 且各自累计输出 ≥ `warmup_tokens + 1` 的最晚时刻；终点：所有请求在该起点基础上再各输出 `window_tokens` 的最晚时刻。
- 每策略统计量：全部有效波次的均值；95% 置信区间用 `t` 分布（df = 波数 − 1）。
- Δ = `mean(LB) / mean(RR) − 1`；置信区间：波级样本 percentile bootstrap（20,000 次重采样）。
- 判读：`> +3%` 收益存活；`−1% ~ +1%` 打平；`< −1%` 劣化。

## 7. 已知坑

1. 起服务前清理残留 `VLLM::` 进程与旧驱动，16 卡被占会导致 preflight 失败。
2. `HCCL_BUFFSIZE` 单位是 **MiB**：PCP8 场景 256，PCP16 场景 512。
3. 禁止设置 `max_split_size_mb` / `garbage_collection_threshold`，与镜像默认的 `expandable_segments:True` 不兼容，会导致初始化段错误。
4. 停服务后等待显存释放（`stop_arm.sh` 已内置等待）。
5. 客户端每波使用新 cache salt，两臂的缓存预热协议必须一致；不要手工复用上一波的缓存统计。
6. 引擎偶发 `EngineDeadError: cancelled`（节点级瞬时故障）：确认 `RC` 非 0 后整臂重跑，不要只补跑部分波次。