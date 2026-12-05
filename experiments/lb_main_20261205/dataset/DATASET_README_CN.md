# 数据集构造说明（复现用）

本目录包含六个受控场景的数据集构造代码、生成方法、校验脚本与逐文件指纹。目标是：在**没有原实验环境**的机器上，只要有一份同版本 checkpoint 的推理服务（用于 tokenizer），就能按本文重建完全一致的数据集并核对 hash。

## 1. 文件清单

| 文件 | 作用 |
|---|---|
| `cases.py` | case 几何：每个 case 的 `pcp`、`requests_per_rank`、每条请求的 prompt 长度 |
| `prepare_data.py` | 数据集物化：调用 tokenizer 生成 token ID、写入 JSON、计算 `prompt_sha256` 与 `cache_plan` |
| `run_serving.py` | 收敛了 `make_prompts()`（prompt token 构造）与客户端测量逻辑；`prepare_data.py` 直接复用它 |
| `prefix_cache.py` | 前缀缓存规划：`aligned_prefix_tokens()`、共享长前缀处理、对齐后的命中率 |
| `DATASET_MANIFEST.json` | 六个数据集的文件大小、文件 sha256、`prompt_sha256`、长度直方图、缓存计划 |
| `verify_dataset.py` | 按 manifest 校验任意一份重建数据集 |

## 2. 六个场景的数据集

所有数据集统一参数：模型名 `glm52`、随机种子 `20261014`、目标前缀缓存命中率 `0.99`、缓存 block `128`、共享长前缀开启。

| 场景键 | case 名 | pcp | requests_per_rank | batch | 长请求长度 | 长请求数 | 短请求数 |
|---|---|---:|---:|---:|---:|---:|---:|
| `sh221k` | `single_hot_221k` | 8 | 8 | 64 | 226,304 | 8 | 56 |
| `hq245k` | `hot_quarter_245k` | 16 | 4 | 64 | 250,880 | 16 | 48 |
| `hq221k_i8` | `hot_quarter_221k` | 8 | 4 | 32 | 226,304 | 8 | 24 |
| `sh254k_bf16` | `single_hot_254k` | 16 | 4 | 64 | 260,096 | 4 | 60 |
| `sh254k_i8idx` | `single_hot_254k` | 16 | 4 | 64 | 260,096 | 4 | 60 |
| `sh442k` | `single_hot_442k` | 8 | 2 | 16 | 452,608 | 2 | 14 |

- `single_hot_{X}`：长请求位于索引 `i % pcp == 0`，即每个 PCP ordinal 恰好一条长请求。RR 策略下全部长请求落到 PCP rank 0，这是负载均衡能够获益的负载。
- `hot_quarter_{X}`：长请求位于索引 `i % pcp < pcp/4`，长请求碰撞在四分之一 rank 上。
- 所有短请求固定 512 token。
- `sh254k_bf16` 与 `sh254k_i8idx` 的 case/拓扑完全相同，因此复用同一份数据文件（两者仅服务端 KV/indexer dtype 不同）。

## 3. 构造算法（精确行为）

### 3.1 请求长度

由 `cases.py::make_cases()` 生成：`batch = pcp × requests_per_rank`；长请求的索引位置按上面的规则确定，其余为 512。数据集 JSON 中 `prompt_lengths` 即该 case 的长度列表。

### 3.2 token ID 构造（`run_serving.py::make_prompts()`）

1. 构造一段固定的英文文本，通过运行中服务的 `POST /tokenize` 得到一组“已知合法”的 token ID 池 `pool`（`add_special_tokens=false`）。
2. 用 `random.Random(20261014)` 初始化 RNG，按 `prompt_lengths` 顺序逐条生成：
   - 取前 `min(64, length)` 个 token：`prefix = [rng.choice(pool) for _ in range(min(64, length))]`；
   - 取一个随机旋转偏移 `offset = rng.randrange(len(pool))`，把 `pool` 旋转后循环填充剩余长度。
3. 校验所有请求的前 32 个 token 互不相同（避免第一 block 碰撞导致缓存边界失效）；碰撞则报错，必须换种子。
4. 若开启共享长前缀（本实验全部开启）：
   - 找出所有最长请求（在本实验中即全部长请求）；
   - 计算对齐后的共享前缀长度 `count = aligned_prefix_tokens(length, 0.99, 128)`；
   - 以第一条长请求的前 `count` 个 token 为基准，覆盖所有长请求的前 `count` 个 token。

因此数据集具有以下关键性质：
- 长请求之间共享 99% 的**同一 token 前缀**（按 128 block 对齐后实际约 0.98–0.99，见 manifest）；
- 长、短请求之间、以及不同短请求之间的首个 block 都不同，前缀缓存不会跨请求串味；
- 所有 token ID 均来自该 checkpoint 的 tokenizer，保证输入合法。

### 3.3 缓存计划（`prefix_cache.py`）

- `aligned_prefix_tokens(length, ratio, block) = floor(length × ratio / block) × block`（ratio 用精确分数解析，避免浮点误差）。
- 每条请求的缓存前缀长度写入 `cache_plan.prefix_tokens_per_request`。
- `aligned_hit_ratio = Σ prefix_tokens / Σ prompt_tokens`；本实验各数据集为 0.9828–0.9883（客户端请求的是 0.99，差异来自 128 block 向下对齐）。
- 测量时每波使用新的 `cache_salt`，先用“前缀 + 1 个不同 token”的 prime 请求预热缓存，再跑共享同一前缀、但后缀不同的测量批次；因此两臂的缓存命中几何完全一致。

## 4. 生成步骤

### 4.1 前置条件

1. 一台可运行该 checkpoint 的推理服务（任意策略均可，仅用于 tokenizer；不需要 LB）。
2. `prepare_data.py` 依赖同目录下的 `cases.py`、`prefix_cache.py`、`run_serving.py`，四个文件必须放在同一目录。
3. 服务已就绪，`/v1/models` 返回模型名 `glm52`。

> 数据集内容由该 checkpoint 的 tokenizer 和种子共同决定。若换用不同 tokenizer/模型版本，生成的 token 序列会不同，`prompt_sha256` 将无法匹配，绝对 TPS 也不能与本报告直接比较。

### 4.2 逐场景生成

在本目录（`dataset/`，四个脚本同目录）执行，`$RUNROOT/data/<场景键>` 为输出目录（不存在时创建）：

```bash
export RUNROOT="$HOME/lb_run"
```

```bash
# sh221k
python prepare_data.py --base-url http://127.0.0.1:50001 --model glm52 \
  --pcp 8 --requests-per-rank 8 --seed 20261014 \
  --prefix-cache-hit-ratio 0.99 --prefix-cache-block-size 128 --shared-long-prefix \
  --case single_hot_221k --out "$RUNROOT/data/sh221k"

# hq245k
python prepare_data.py --base-url http://127.0.0.1:50001 --model glm52 \
  --pcp 16 --requests-per-rank 4 --seed 20261014 \
  --prefix-cache-hit-ratio 0.99 --prefix-cache-block-size 128 --shared-long-prefix \
  --case hot_quarter_245k --out "$RUNROOT/data/hq245k"

# hq221k_i8
python prepare_data.py --base-url http://127.0.0.1:50001 --model glm52 \
  --pcp 8 --requests-per-rank 4 --seed 20261014 \
  --prefix-cache-hit-ratio 0.99 --prefix-cache-block-size 128 --shared-long-prefix \
  --case hot_quarter_221k --out "$RUNROOT/data/hq221k_i8"

# sh254k_bf16
python prepare_data.py --base-url http://127.0.0.1:50001 --model glm52 \
  --pcp 16 --requests-per-rank 4 --seed 20261014 \
  --prefix-cache-hit-ratio 0.99 --prefix-cache-block-size 128 --shared-long-prefix \
  --case single_hot_254k --out "$RUNROOT/data/sh254k_bf16"

# sh254k_i8idx（与 sh254k_bf16 数据相同，可直接复用同一文件/目录）
python prepare_data.py --base-url http://127.0.0.1:50001 --model glm52 \
  --pcp 16 --requests-per-rank 4 --seed 20261014 \
  --prefix-cache-hit-ratio 0.99 --prefix-cache-block-size 128 --shared-long-prefix \
  --case single_hot_254k --out "$RUNROOT/data/sh254k_i8idx"

# sh442k
python prepare_data.py --base-url http://127.0.0.1:50001 --model glm52 \
  --pcp 8 --requests-per-rank 2 --seed 20261014 \
  --prefix-cache-hit-ratio 0.99 --prefix-cache-block-size 128 --shared-long-prefix \
  --case single_hot_442k --out "$RUNROOT/data/sh442k"
```

生成脚本对已存在的输出目录会拒绝覆盖（`Preserve existing dataset`），重跑前需显式删除或换目录。

### 4.3 校验

```bash
python verify_dataset.py "$RUNROOT/data" DATASET_MANIFEST.json
```

逐项校验文件 sha256、`prompt_sha256`、请求数、长度直方图、缓存命中率与共享前缀索引。全部通过输出 `OK`；任一不一致会打印具体字段。

## 5. 指纹清单

| 场景键 | 文件名 | 大小（字节） | 文件 sha256 | prompt_sha256 | 对齐命中率 |
|---|---|---:|---|---|---:|
| sh221k | `single_hot_221k.json` | 10,872,277 | `bb6f9bb934021df608a4b65cec141ceabbe4849707f97fe322945a435f3205ef` | `a74ad62b4c40226f26b0b9f7d2ff22e68af51d4e2ed40dcbdf79b2165faef69b` | 0.9861 |
| hq245k | `hot_quarter_245k.json` | 23,872,681 | `918a222138fe38ab54cf0bce7d79e24d65523715ddb0864638fab9116d0fa3ca` | `97a6dfcb8551e12cfb0109a4b4dd996ad54ce659ceda3114ab1d9ec6c2760821` | 0.9883 |
| hq221k_i8 | `hot_quarter_221k.json` | 10,774,801 | `3172cb3c2997fdc5f280a47ac5a45acffaf04a29cc3078001dcb68fd5a5b19bc` | `6e7c22da9c6f30b312782705d9d052165df6d80eb1da4de3eb9730a9207bce3e` | 0.9882 |
| sh254k_bf16 | `single_hot_254k.json` | 6,332,939 | `404673a27e8ff76a3af7c673bab0fcc81f662dd9a152e9c6be8471f37947a210` | `3c175d675f8e7800cc75eab03f66f63122e79cf9639e8faf86f53063d7e48be2` | 0.9828 |
| sh254k_i8idx | `single_hot_254k.json` | 6,332,939 | `404673a27e8ff76a3af7c673bab0fcc81f662dd9a152e9c6be8471f37947a210` | `3c175d675f8e7800cc75eab03f66f63122e79cf9639e8faf86f53063d7e48be2` | 0.9828 |
| sh442k | `single_hot_442k.json` | 5,393,699 | `6a4be6b75b14ca83b0a670c41c5351cb0b25c6e789915f2c0059ddd4a784dfd3` | `0033afcb7ec0d58338893b9be4604586f87006bd86e00e5d4bcbbce2f581e433` | 0.9879 |

长度直方图、`expected_cached_tokens` / `expected_query_tokens`、`shared_long_indices` 等字段以 `DATASET_MANIFEST.json` 为准。

## 6. 数据集 JSON 结构

```json
{
  "name": "single_hot_221k",
  "pcp": 8,
  "prompt_lengths": [226304, 512, ...],
  "purpose": "all long requests on one RR PCP rank",
  "model": "glm52",
  "seed": 20261014,
  "shared_long_prefix": true,
  "prompts": [[...token ids...], ...],
  "prompt_sha256": "sha256(json.dumps(prompts))",
  "cache_plan": {
    "mode": "primed_prefix_shared_long",
    "target_ratio": 0.99,
    "block_size": 128,
    "prompt_lengths": [...],
    "prefix_tokens_per_request": [...],
    "aligned_hit_ratio": 0.9861,
    "shared_long_indices": [0, 8, 16, 24, 32, 40, 48, 56],
    "expected_cached_tokens": 1813504,
    "expected_query_tokens": 1839104
  }
}
```

客户端启动时会调用 `load_dataset()` 校验：模型名、种子、`pcp`、长度列表、`prompt_sha256`、共享前缀开关；任何一项不符立即拒绝运行。因此复现时必须使用与 manifest 完全一致的数据或重新生成为一致内容。

## 7. 常见问题

1. **没有现成服务怎么生成？** 先用同一 checkpoint 启动任意一个最小推理服务（tokenizer 可用即可），再执行 4.2。数据集一旦生成即可离线复用，不依赖该服务。
2. **为什么实际命中率不是 0.99？** 缓存按 128 token block 对齐，`floor` 向下取整；short 请求的 512 token 只能取到 384，拉低整体比例。这是协议的一部分，两臂一致即可。
3. **可以直接拷贝生成好的 JSON 吗？** 可以，但必须与 manifest 的 sha256 完全一致；否则说明 tokenizer/种子/参数不同，结果不可比。
4. **两个 254K 场景的数据为什么相同？** case 名称、pcp、requests_per_rank 完全一致，只有服务端 KV/indexer dtype 不同；复用同一份数据是正确的。