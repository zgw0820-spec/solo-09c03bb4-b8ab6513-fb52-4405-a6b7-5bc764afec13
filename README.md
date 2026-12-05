# 图像质检模型 · 激活重算内存试跑（FastAPI + NumPy CPU）

在**不缩小图像质检模型训练批大小**的前提下，用“掩码常驻 + 反向重算激活”
压缩激活内存峰值，并提供 FastAPI CPU 试跑接口：传入**随机种子**与
**激活字节上限**，对内置的两批图像质检特征（先 16 条小批、后 64 条大批，
均为整批全批量训练，每批一次更新）跑一个带 Dropout 的 5 隐层分类器；
同时用同一种子跑一条“保留全部激活”的参考路，逐步核对损失与参数。

- 自测：`python scripts/selfcheck.py` → **69 passed, 0 failed**
- 示例请求（全部激活放不下、但重算能跑完）：`examples/train_fits.json`
  （`seed=20261205, activation_byte_limit=150000`）
- 实测峰值：参考路 **211,968 B（207.00 KiB）** → 受限重算路
  **138,240 B（135.00 KiB）**，大批峰值下降 **73,728 B（34.78%）**
- 两路每步损失差、参数最大绝对差均为 **0.0**（sha256 完全一致），
  10 个 Dropout 掩码指纹全部一致；各层重算次数每批 `[5,4,3,2,1]`，
  两批合计 `[10,8,6,4,2]`。

---

## 1. 快速开始

### 方式 A：Docker Compose（交付的标准启动方式）

```bash
docker compose up --build
# 服务监听 http://localhost:8000
curl - http://localhost:8000/healthz
```

然后执行“放不下全部激活仍能跑完”的那条请求：

```bash
curl -sS -X POST http://localhost:8000/api/train-recompute \
  -H 'Content-Type: application/json' \
  --data @examples/train_fits.json | python3 -m json.tool
```

或直接跑封装脚本（含成功 / 单层失败 / 极小上限三条请求的摘要输出）：

```bash
bash scripts/demo_curl.sh
```

交互式文档：<http://localhost:8000/docs>；固定配置与示例上限：
`GET /api/config`。

### 方式 B：本地 Python 3.11（本环境就是这样实测的）

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
# 另开终端
python scripts/selfcheck.py     # 69 项检查，含 TestClient 接口测试
```

> 本沙箱内没有 docker 二进制、没有 root、且 user namespace 被禁
> （`unshare -U` → Operation not permitted），因此**未能在本机实际执行
> `docker compose up`**；但 Dockerfile / compose 语法已校验，且容器内
> 所用的同一 Python 版本、同一依赖锁定版本与同一 uvicorn 启动命令均已
> 在本机 venv 中完整实测（真实 HTTP + curl + TestClient）。详见第 6 节。

---

## 2. 实现内容

### 2.1 目录结构

```
app/
  config.py     # 模型结构、两批批大小、Dropout/学习率、示例上限、字节常量
  data.py       # 内置 24 维图像质检特征（固定种子生成）+ 固定教师标签
  memory.py     # ByteLedger 字节账本、上限异常、单层最小需求公式
  model.py      # 纯 NumPy MLP：He 初始化、融合 ReLU+反置Dropout、softmax/CE、反传、SGD、校验和
  engine.py     # 双路编排：reference_step / capped_step / run_experiment / memory_plan
  schemas.py    # Pydantic 请求模型与校验
  main.py       # FastAPI 路由：/healthz、/api/config、POST /api/train-recompute
scripts/
  selfcheck.py  # 交付前自测（多种子等价性、失败契约、边界、HTTP），69 项
  demo_curl.sh  # 三条示例请求的 curl 演示
examples/
  train_fits.json        # ★ 交付要求的请求：cap=150000，全激活放不下但重算跑完
  train_layer_oom.json   # cap=40000：小批完成，大批第 4 层失败并返回小批更新
  train_tiny.json        # cap=2048：小批第 1 层即失败，已完成更新数为 0
docs/measured/           # 三次真实 HTTP 调用保存的完整响应（实测证据）
Dockerfile
docker-compose.yml
requirements.txt         # 与实测环境一致的版本锁定
.dockerignore
```

### 2.2 模型与“图像质检”内置特征

- 输入 **24 维**图像质检手工特征（亮度均值/波动、RMS 对比度、拉普拉斯
  清晰度、噪声估计、过/欠曝占比、白平衡增益、边缘密度、纹理能量/对比度、
  缺陷斑点数、缺陷面积比、划痕长度、污点计数、光照均匀度、对焦评分、
  JPEG 块效应、有效分辨率等，见 `app/data.py:FEATURE_NAMES`）。
- 分类器：`24 → 32 → 48 → 64 → 96 → 128 → 4`，5 个隐藏层，每层
  ReLU 后接反置 Dropout（`keep_prob=0.8`），输出 4 类
  （合格 / 轻微缺陷 / 严重缺陷 / 拒收），softmax + 交叉熵，vanilla SGD
  （`lr=0.05`，全批量，每批一步更新）。
- 两批内置样本固定为 **16（small）与 64（large）**，由独立的固定数据
  种子 `DATA_SEED=20261205` 生成、固定教师矩阵产生标签；**请求种子不影响
  数据**，只驱动训练 RNG。批大小全程保持不变——内存压力靠重算解决，
  不靠缩小批大小。
- 说明：仓库初始提交 `41d3f63` 的树是空树（tree `4b825dc6…`，无任何
  模型代码），因此不存在可直接沿用的“图像质检模型”；以上是按任务描述
  内置的代表性模型。替换真实模型时只需改 `app/config.py` 与
  `app/data.py`（引擎与接口无需改动）。

### 2.3 两条路径与“同种子 + 原随机序列”的严格对账

`run_experiment(seed, cap)` 内部建立两个**互相独立**的
`np.random.default_rng(seed)`：

1. 权重初始化按层序抽取 He 正态（偏置为 0，不耗 RNG）；
2. 每批按 **批次小→大、层 1→L** 的顺序，用同一种
   `rng.random((B,H)) < keep_prob` 抽取 bool 掩码；
3. 受限路反向重放**只复用前向常驻的掩码，绝不重新抽随机数**，因此
   下一批继续使用原随机序列；
4. 两路调用同一套算子（`forward_hidden` / `hidden_backward` /
   `output_gradients` / `sgd_update`），运算顺序一致。

为避免额外临时数组，前向把 ReLU 与反置 Dropout 融合进同一个 float64
缓冲原地完成：`F = relu(Z) * M / keep`。反传用等价式
`dZ = dF · M / keep · (F > 0)`（被丢弃位经 `M=0` 置零，符号掩码在
保留位与 ReLU 导数一致），所以每层只需一个激活矩阵 + 一个掩码即可完成
全部梯度。

对账输出包括：每步 loss、grad norm、参数范数、参数 sha256、逐张量
最大绝对差，以及每个批次每层掩码的 sha256。实测 4 个种子
（0/1/42/20261205）下两路 **loss 差与参数差恒为 0.0、校验和全部相同**
（比“允许舍入误差”更强；自测断言阈值分别为 1e-12 / 1e-10）。

### 2.4 内存记账口径与重算调度

账本 `app/memory.py:ByteLedger` 按 acquire/release 事件实时汇总驻留字节，
并记录峰值。**计入上限的类别**：

- `activation`：隐藏层 float64 激活缓冲（每元素 8 B），包括反向重放
  重建的缓冲——“重算也计入”；
- `mask`：Dropout bool 掩码（每元素 1 B），整步常驻。

**不计入上限但单独跟踪峰值**：内置输入 `X (B×24)`、输出 logits/probs
`(B×4)`、反传梯度与 `width×width` 参数梯度、模型参数本身（模型状态，
不是激活驻留）。该口径在响应 `accounting` 字段中向调用方明示。

受限路调度（纯重算、不保留任何跨层激活检查点；掩码全保留）：

- 前向：每层算出融合激活 `F_l` 并入账；下一层算完后立即释放上一层
  激活；前向结束后释放 `F_L`（输出梯度已用它算完）。
- 反向：按 `l = L…1` 逐层处理；处理第 `l` 层时从 `X` 出发，用常驻
  掩码重放第 `1…l` 层前向链（链上中间缓冲及时释放），得到本层输入
  `F_{l-1}` 与目标激活 `F_l`，算完该层权重梯度后立即释放重放缓冲。
- 每次重放执行某层前向，就给该层重算计数 +1。第 k 层在目标层
  `l = k…L` 的重放中被执行 `L-k+1` 次，故每批计数为
  `[5,4,3,2,1]`，两批合计 `[10,8,6,4,2]`。

**单层门控**：批次开始前逐层检查
`layer_required_bytes(l,B) = B·H_l·8 + B·H_l·1`（该层一个激活 +
一个掩码的最小驻留）；第一个 `req > cap` 的层即失败层，抛出
`LayerFitError`。运行期账本还有第二道强制：任何入帐使 counted 总量
超过 cap 即抛 `CapViolation`（带当前批次/层上下文）。

各层字节明细（`B=64` 大批，响应 `memory_plan` 中逐批逐层给出）：

| 层 | 宽度 H | 激活 B·H·8 | 掩码 B·H | 单层最小需求 |
|---:|---:|---:|---:|---:|
| 1 | 32  | 16,384 | 2,048 | 18,432 |
| 2 | 48  | 24,576 | 3,072 | 27,648 |
| 3 | 64  | 32,768 | 4,096 | 36,864 |
| 4 | 96  | 49,152 | 6,144 | **55,296** |
| 5 | 128 | 65,536 | 8,192 | 73,728 |

- 参考路大批峰值 = Σ激活 188,416 + Σ掩码 23,552 = **211,968 B**；
- 受限路大批峰值（账本实测=解析值）= 全掩码 23,552 + 最大相邻激活对
  `F4+F5 = 49,152+65,536 = 114,688` = **138,240 B**；
- 小批（B=16）对应：参考 **52,992 B**，受限 **34,560 B**。

### 2.5 失败契约：报失败层 + 返回此前完成的更新

每个批次是原子提交的：只有整批前向→重算反传→梯度齐全后才执行 SGD；
某批失败时该批更新**不应用**，编排器捕获异常后返回：

- `status: "failed_layer"`；
- `failure.failed_layer / batch_index / batch_name / required_bytes /
  limit_bytes / phase / message`；
- `failure.completed_updates`：此前已提交批次的完整逐步记录
  （loss、梯度范数、参数范数、校验和、峰值、重算计数）；
- `failure.parameters_after_last_completed_update`：最后一个已完成
  批次之后的完整参数嵌套数组（含 sha256 指纹），即“此前完成的更新”；
- 参考路不受上限约束，始终跑完全部两批，其结果在 `paths.reference`
  中照常返回；`step_diffs` 只覆盖受限路已完成的步骤。

三条已验证的上限场景：

| 请求 | cap (B) | 结果 |
|---|---:|---|
| `examples/train_fits.json` | 150,000 | 两批均完成；受限峰值 138,240 ≤ cap；参考峰值 211,968 > cap（全部激活放不下但重算跑完） |
| `examples/train_layer_oom.json` | 40,000 | 小批完成（峰值 34,560）；大批预检在**第 4 层**失败（需求 55,296 > 40,000）；返回 1 个已完成更新，参数指纹 `c5d8a841…27042`（与参考路小批后一致） |
| `examples/train_tiny.json` | 2,048 | 小批**第 1 层**即失败（需求 4,608 > 2,048）；完成更新数 0；返回同种子初始参数指纹 `7ce25a1b…ab20c69` |

### 2.6 API 一览

`POST /api/train-recompute` 请求体：

```json
{
  "seed": 20261205,
  "activation_byte_limit": 150000,
  "keep_prob": 0.8,
  "learning_rate": 0.05,
  "include_parameters": false
}
```

- `seed`：非负整数，必填；`activation_byte_limit`：正整数字节，必填；
  其余可选（Pydantic 校验，非法值返回 422，已自测）。
- 成功响应主要字段：
  - `status`：`completed` / `failed_layer`（HTTP 恒为 200，失败是业务
    契约；参数非法才 422）；
  - `step_diffs[]`：每步两路 `loss_abs_diff`、`max_param_abs_diff`、
    `max_param_relative_diff`、`param_checksum_match`、梯度范数差、
    两路该步激活峰值、该步各层重算次数；
  - `peak_comparison`：两路全局激活峰值、`saving_bytes/ratio`、
    `capped_peak_within_limit`、`reference_peak_exceeds_limit`、
    分批峰值 `peaks_by_batch`；
  - `paths.reference.steps[]` / `paths.capped.steps[]`：逐步明细；
  - `paths.capped.recompute_counts_per_batch` 与
    `recompute_counts_total_per_layer`：各层重算次数；
  - `mask_consistency`：每个批次每层掩码的双路 sha256 与 `all_masks_match`；
  - `memory_plan`：每批每层字节明细与门控结果；
  - `failure`：失败层与此前更新（见 2.5），成功时为 `null`。

---

## 3. 实测结果（本机 Python 3.11.2 + NumPy 2.4.6 + FastAPI 0.165.1）

### 3.1 自测套件

`python scripts/selfcheck.py` 输出：**`结果: 69 passed, 0 failed`**
（完整逐行记录见 `scripts/selfcheck_last_output.txt`）。覆盖：

- 4 个种子（0/1/42/20261205）双路等价：损失差 < 1e-12、参数差
  < 1e-10（实测均为 0）、参数 sha256 每步相同、10 个掩码指纹全一致；
- 成功上限下峰值约束、参考路超上限、节省比例、重算计数
  `[5,4,3,2,1]`/合计 `[10,8,6,4,2]`；
- 40000 / 2048 两个失败场景的失败批次、失败层、需求字节、已完成更新数、
  返回参数指纹与参考路一致性；
- 边界 cap=138240（恰等于峰值，`>` 才报错）可跑完且逐位一致；
- FastAPI TestClient：`/healthz`、`/api/config`、三个示例 JSON 全部
  HTTP 200 且业务状态正确、非法 seed/cap 返回 422、
  `include_parameters=true` 参数形状正确。

### 3.2 关键实测数字（seed=20261205，cap=150000）

| 指标 | 参考路（保留全部激活） | 受限重算路 |
|---|---:|---:|
| 小批(B=16)激活+掩码峰值 | 52,992 B | 34,560 B |
| 大批(B=64)激活+掩码峰值 | **211,968 B (207.00 KiB)** | **138,240 B (135.00 KiB)** |
| 相对参考路大批峰值 | — | **−73,728 B，−34.78%** |
| 是否满足 cap=150,000 B | 否（超 61,968 B） | 是（余量 11,760 B） |
| step0 小批 loss | 2.099009153498 | 2.099009153498（差 0） |
| step1 大批 loss | 2.150749990119 | 2.150749990119（差 0） |
| 两步参数最大绝对差 | — | **0.0（sha256 相同）** |
| 各层重算总次数（两批） | 0 | `[10,8,6,4,2]` |
| 双路+对账墙钟 | 约 14 ms（单次 HTTP curl 约 24 ms） | — |

参数范数变化（参考路，证明更新真实发生）：小批前 27.620948 → 后
27.612837（该步 grad norm 8.7641）；大批后 27.599116（grad norm
4.6669）。四个种子的损失均为有限正值（例如 seed=0 两步
2.2774 → 2.1800，seed=42 为 1.6981 / 1.8909——两批是不同样本，
损失不要求逐批下降，本试跑验证的是内存机制与双路一致性）。

真实 uvicorn（与容器相同的 `uvicorn app.main:app --host 0.0.0.0
--port 8000`）下三次 curl 的完整响应保存在
`docs/measured/response_fits.json`（11 KB）、
`response_layer_oom.json`（516 KB，含失败时完整参数）、
`response_tiny.json`（506 KB）；`scripts/demo_curl.sh` 的摘要输出与
第 1 节一致。

---

## 4. 交付前核对

- 代码全部通过 `python -m compileall app scripts`；自测 69/69 通过；
  真实 HTTP 三种场景 + OpenAPI schema（4 条路径、请求 5 字段）均验证。
- `docker-compose.yml` 与三个示例 JSON 已用 YAML/JSON 解析校验；
  `requirements.txt` 四个依赖均为本次实测安装的精确版本。
- 工作区新增文件（初始提交为空树，故均为未跟踪新文件）：
  `app/`（7 个模块）、`scripts/`（2 个脚本 + 自测输出）、
  `examples/`（3 个请求）、`docs/measured/`（3 份真实响应）、
  `Dockerfile`、`docker-compose.yml`、`requirements.txt`、
  `.dockerignore`、`README.md`。
- 未执行 git commit（按约定仅在用户明确要求时提交）；如需我可以
  按规范创建提交。

---

## 5. 未完成项 / 限制（如实说明）

1. **未能在本沙箱实际运行 Docker Compose**：环境无 `docker`/
   `docker compose`/`podman` 等任何容器运行时，无 sudo/root，且
   unprivileged user namespace 被禁（`unshare -U` Operation not
   permitted），rootless Docker 也无法启动。已用同版本 Python 3.11、
   同锁定依赖、同 uvicorn 命令完成等价实测；在有 Docker 的机器上
   `docker compose up --build` 应可直接起服务（Dockerfile 基于
   `python:3.11-slim`，含 healthcheck 与非 root 用户）。
2. **没有真实图像/真实质检模型**：初始 git 归档为空树，任务又明确
   要求“用 NumPy 做 CPU 试跑”，故内置了 24 维质检特征与代表性
   5 隐层 MLP；数据是固定公式合成的，不构成质检精度结论。接口与
   记账机制与具体模型解耦，接入真实特征/权重只需替换
   `app/data.py`、`app/config.py`。
3. **训练规模按试跑约定固定**：两批各一次全批量更新（2 个 step），
   未做 epoch 循环、mini-batch 切分、动量/Adam、学习率调度；
   批大小 [16,64] 固定且不因上限改变（这正是题目要求）。
4. **内存口径是激活/掩码口径**：上限只约束隐藏激活缓冲与 Dropout
   掩码（含重算副本）；输入 X、输出张量、梯度工作区与参数本身
   单独统计但不计入 cap。这是经典激活检查点问题的标准口径，响应
   `accounting` 中已披露；若评审希望把梯度/参数也纳入同一上限，
   可在 `ByteLedger` 上扩展类别即可，调度与失败契约不变。
5. **字节数为算法驻留模型的精确记账**（按 `ndarray.nbytes` 与
   acquire/release 生命周期），不是进程 RSS / 分配器峰值；CPU
   试跑体量下二者差异可忽略，且所有峰值数字由账本事件实测而非
   仅公式估算（账本峰值与解析值逐字节相等）。
6. 失败响应默认携带完整参数嵌套数组（约 0.5 MB JSON），这是为了
   满足“返回此前完成的更新”；成功响应默认不带参数（11 KB），
   需要时传 `"include_parameters": true`。
