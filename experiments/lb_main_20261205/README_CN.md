# PCP Decode 负载均衡 · 最新 vLLM-Ascend main 复现包

本目录是自包含的复现交付物，可整体拷贝到其它机器使用，不依赖原实验环境，文档中不含原实验的绝对路径。

## 从哪里开始

1. **实验结果**：`REPORT_PCP_LB_MAIN_20261205_CN.md`（英文版：`REPORT_PCP_LB_MAIN_20261205.md`）
   - 六场景双节点 ABBA 结果：single_hot 221K **+7.59%**、hot_quarter 245K **+3.35%**、hot_quarter 221K int8 **+1.42%**、single_hot 254K int8-idx **+0.80%**、single_hot 442K **+0.54%**、single_hot 254K bf16-idx **0.00%**。
   - 图：`figures/fig_performance.svg`；波级统计：`results.json`（节点已匿名化）。
2. **数据集构造**：`dataset/DATASET_README_CN.md`
   - 完整构造算法、逐场景生成命令、JSON 结构、全部 sha256 指纹；
   - `dataset/DATASET_MANIFEST.json` 为机器可读指纹；
   - `dataset/verify_dataset.py` 校验重建的数据集是否与 manifest 完全一致。
3. **实验脚本**：`bench/README_BENCH_CN.md`
   - 服务端/客户端/编排脚本、五个服务配置、钉版指纹；
   - `run_arm.sh` 单臂运行，`run_abba.sh` 双节点 ABBA 编排。
4. **设计原理与探索过程**：`DESIGN_AND_EXPLORATION_CN.md`（英文版：`DESIGN_AND_EXPLORATION.md`）
   - 线性 `q·c` 代理、行优先贪心、容量约束、压平护栏的设计动机与取舍；
   - 从 legacy LB、七场景、MTP、q·c 升级、rebase 归因到 DCP=1 空转根因纠正的完整过程；
   - 相关实验汇总、适用边界与“如何验证 LB 真的生效”。

## 最短复现路径

```bash
export DELIVERABLE="$HOME/lb_deliverable/lb_main_20261205"
export BENCH="$DELIVERABLE/bench"
export RUNROOT="$HOME/lb_run"

# 1) 按 dataset/DATASET_README_CN.md 生成数据集到 $RUNROOT/data/<场景键>
# 2) 校验数据集
python "$DELIVERABLE/dataset/verify_dataset.py" \
  "$RUNROOT/data" "$DELIVERABLE/dataset/DATASET_MANIFEST.json"

# 3) 修改 $BENCH/server_config_*.json 的 model_path
# 4) 双节点 ABBA（两台节点共享 $BENCH/$RUNROOT，配置免密 ssh）
export NODES="node-a node-b"
bash "$BENCH/run_abba.sh" sh221k
```

## 目录结构

```
lb_main_20261205/
├── README_CN.md                        # 本文件
├── REPORT_PCP_LB_MAIN_20261205_CN.md   # 中文实验报告
├── REPORT_PCP_LB_MAIN_20261205.md      # 英文实验报告
├── DESIGN_AND_EXPLORATION_CN.md        # 设计原理与探索过程（中文）
├── DESIGN_AND_EXPLORATION.md           # 设计原理与探索过程（英文）
├── results.json                        # 波级统计
├── figures/fig_performance.svg         # 性能对比图
├── dataset/                            # 数据集构造与校验
└── bench/                              # 服务/客户端/编排脚本与配置
```

## 关键约束

- 服务端钉版：vLLM `65ada0c40`、vLLM-Ascend `05a6a594c`（`pcp_decode_load_balance_latest_fix`，基于 `cae9b2175`）；`VLLM_VERSION=0.34.1`。
- 数据集由同一 checkpoint 的 tokenizer 与固定种子 `20261014` 生成；换 tokenizer 会导致 `prompt_sha256` 不匹配、绝对 TPS 不可比。
- 比较时只看同一配对内的 Δ，不跨环境比较绝对 TPS。