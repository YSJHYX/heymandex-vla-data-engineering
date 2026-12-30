# HeymanDex VLA Data Engineering

RM65-B 机械臂 + SG100 灵巧手 VLA 数据的数据工程仓：把数采得到的 RAW episode 清洗、质检、导出为 LeRobot v2.1 数据集，本地验证通过后按需发布到 Hugging Face。带本机操作台（Web UI）和命令行 `vla-data`。

本文件是本仓唯一的说明文档；操作台的“使用帮助”页（`/help`）读取的就是它（`src/vla_data/ui/server.py`）。

**本仓不负责 π0.5 训练、模型推理和真机部署。** OpenPI 只是下游消费者；normalization、17→32 padding、训练、checkpoint、推理都不属于这里的生产流程。

## 目录

1. [项目用途与边界](#1-项目用途与边界) · 2. [处理链路 D1–D6](#2-处理链路-d1d6) · 3. [运行环境与安装](#3-运行环境与安装) · 4. [工作目录与配置](#4-工作目录与配置) · 5. [数采人员操作与新电脑部署说明（操作台）](#5-数采人员操作与新电脑部署说明操作台) · 6. [命令行参考](#6-命令行参考) · 7. [数据契约](#7-数据契约) · 8. [标准数据与真机 DAgger 数据](#8-标准数据与真机-dagger-数据) · 9. [可选标注路径 D4 / D5](#9-可选标注路径-d4--d5) · 10. [本地验证与 HF 发布](#10-本地验证与-hf-发布) · 11. [跨仓接口](#11-跨仓接口) · 12. [常见问题](#12-常见问题) · 13. [每日标准 SOP](#13-每日标准-sop) · 14. [离线验证](#14-离线验证)

## 1. 项目用途与边界

主线到 Hugging Face 仓库（private 或 public）的固定 revision 回读验证为止：

```text
RAW（数采交付，保持不变）
 → D2 物理 / 因果清洗
 → D3 质量过滤
 → 最大连续 clean 区间
 → LeRobot v2.1 导出
 → 本地独立验证
 → HF 累计发布（按需，人工确认后才执行）
 → 固定 Commit SHA 的远端验收
```

- 操作台是现有 CLI 的界面封装，不重写 D2、D3、导出器或发布器；UI 与 CLI 调用同一套 Python 流程，产物目录与报告相同。
- UI 不提供修改 RAW、task、provenance、HF 删除/覆盖、训练或机器人控制的功能；页面请求只允许固定的流水线动作，服务端校验路径与参数，全局一次只执行一个任务。
- 不在数据处理过程中安装依赖；`lerobot_python` / `hf_python` / `avp_python` 都是**已有**的环境，本仓不会去创建或修改它们。

## 2. 处理链路 D1–D6

按当前代码整理。D4、D5 是可选路径，不在 RAW → HF 主线上。

| 阶段 | 名称 | 本仓的实现 | 入口 | 必需 |
|---|---|---|---|---|
| D1 | 数采（RAW 录制） | 不在本仓：由 AVP-SG100 数采台与 OpenPI 的 G7 接管录制写出 RAW v4 | 见 `AVP-SG100`、`biyivla-pi05-openpi` 两仓的 README | — |
| D2 | 物理 / 因果清洗 | `src/vla_data/cleaning/`（`build_curated_v1.py`、`causal_sync.py`），批处理 `src/vla_data/batch/runner.py` 的 `build_curated_dataset` | UI“数据清洗”、CLI `build-curated` / `validate-curated` | 必需 |
| D3 | 质量过滤 | `src/vla_data/quality/`（`evaluator.py`、`report.py`），批处理 `quality_dataset` | UI“数据清洗”（D2 之后自动跑）、CLI `quality` | 必需 |
| D4 | 语义标注 | `src/vla_data/annotation/`（两遍式分层标注，GLM 供应商） | CLI `annotate`、`probe-provider` | 可选 |
| D5 | 标注核验 | `src/vla_data/verification/`、`src/vla_data/manifest/` | CLI `verify-annotations`、`review-annotation`、`build-manifest`；`export-lerobot --manifest-root` | 可选（旧路径） |
| D6 | 导出与回读验证 | `src/vla_data/export/`（`plan.py`、`runner.py`、`_worker.py`、`validator.py`） | UI“LeRobot 导出”“本地验证”、CLI `export-lerobot` / `validate-lerobot` | 必需 |
| 发布 | HF 累计发布与远端验收 | `src/vla_data/publish/`（`publisher.py`、`merge.py`、`remote.py`） | UI“HF 上传检查”“HF 正式上传”，CLI `publish-hf` | 按需 |

各阶段写出的文件：

| 阶段 | 产物 |
|---|---|
| D2 | `curated/episode_XXXXXX/`（`trajectory.npz`、媒体、`metadata.json`、`cleaning_report.json`）与 `curated/dataset_build_summary.json` |
| D3 | 每个 episode 的 `quality_report.json` 与 `quality_mask.npy` |
| D6 | 导出根目录的 `export_summary.json`、`export_provenance.jsonl`、`export_validation.json`，以及 `train/`（有验证集时还有 `val/`）下的 `data/*.parquet`、`videos/*.mp4`、`meta/`（含 `source_provenance.jsonl`） |
| 发布 | `$VLA_HF_BASELINE_CACHE_ROOT/<owner>__<repo>/publications/<SHA>/publication.json`（默认根目录 `~/.cache/vla_hf_baseline_cache`） |

## 3. 运行环境与安装

本节是全仓唯一的变量定义区；后面的命令都用这些变量。

### 3.1 需要哪些环境

| 用途 | 环境配置文件 | Python | 说明 |
|---|---|---|---|
| 本仓（操作台与 CLI） | `pyproject.toml` + `uv.lock` | 3.12（`>=3.12,<3.13`） | 只声明 NumPy、Pillow；开发组含 pytest、ruff |
| `lerobot_python`：导出、验证、发布用的 LeRobot 环境 | 上游 OpenPI 仓的 `pyproject.toml` + `uv.lock`（`YSJHYX/biyivla-pi05-openpi`） | 3.11 | 必须是已审计的 LeRobot v2.1 写入环境（`CODEBASE_VERSION == "v2.1"`，当前为 lerobot 提交 `0cf8648`），并能导入 `huggingface_hub`；本机用 OpenPI 的 `.venv` |
| `hf_python`：HF 登录检查 | `requirements/hf.txt`（本仓） | 3.11 或 3.12 | 只需要 `huggingface_hub` 的 Python 接口（操作台经工作脚本调用，不依赖命令行）；可以直接与 `lerobot_python` 用同一个环境 |
| `avp_python` + `avp_root`：真机 DAgger 批次的 curator | AVP-SG100 仓的 `requirements.txt` | 3.14（数采电脑实测） | 能导入 `sg100_teleop` 的 AVP-SG100 环境；只有处理真机 DAgger 批次才需要 |

### 3.2 本仓环境

已验证机器：Ubuntu 24.04、Python 3.12.3、uv 0.11.26（实测值，不要求补丁版本完全相同）。需要 Git、uv 和能打开本机网页的浏览器。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # 安装 uv（先看清脚本内容再执行）；已装则只看版本
uv --version
git clone https://github.com/YSJHYX/heymandex-vla-data-engineering.git
cd heymandex-vla-data-engineering
export UV_CACHE_DIR=/data/uv-cache                      # 缓存放数据盘，不放系统盘
uv sync --frozen                                        # 按 uv.lock 建立 .venv，装入项目与开发依赖
.venv/bin/python -c "import vla_data; print(vla_data.__file__)"
.venv/bin/vla-data --help
```

`uv sync --frozen` 只针对本仓；日常使用已有的 `.venv`，不需要反复安装，也不要在处理数据时执行。

### 3.3 `lerobot_python` 与 `hf_python`

- `lerobot_python`：本机使用 OpenPI 仓按其锁文件建立的环境（`git clone https://github.com/YSJHYX/biyivla-pi05-openpi.git` 后按该仓 README 第 1 节“运行环境与安装”的 1.2 模型环境执行 `uv sync`）。LeRobot 的版本以该仓锁文件里的提交为准，不要另装最新版 `lerobot`。
- `hf_python`：最简单的做法是与 `lerobot_python` 指向同一个解释器。需要单独的 HF 环境时：

```bash
uv venv "$HOME/.venvs/vla-hf" --python 3.12
uv pip install --python "$HOME/.venvs/vla-hf/bin/python" -r requirements/hf.txt
"$HOME/.venvs/vla-hf/bin/hf" --version
```

### 3.4 Hugging Face 账号

HF 数据集仓库必须预先存在（**Dataset** 类型，不是 Model 或 Space），由当前账号可读可写；Private 与 Public 都支持完整上传流程。

登录命令随所用环境里 `huggingface_hub` 的版本而不同：0.34 及以后是 `hf`，更早的版本是 `huggingface-cli`（OpenPI 环境按其锁文件装的是 0.32.3，用 `"$OPENPI/.venv/bin/huggingface-cli"`；按 `requirements/hf.txt` 单独建的环境用 `hf`）。与运行操作台相同的系统账号下执行；token 只在终端粘贴，不写进任何文件：

```bash
hf auth login        # 旧版本：huggingface-cli login
hf auth whoami       # 旧版本：huggingface-cli whoami；应显示实际登录的用户或组织，例如 PPPPPilot
```

token 不要发给别人、不要写进 README、`config/ui.toml`、代码、聊天或截图。泄露时在 HF 设置中撤销并通知管理员。操作台没有 token 输入框。

## 4. 工作目录与配置

### 4.1 目录

```text
~/heymandex-vla-data-engineering/   项目代码与 .venv
/data/vla_runs/                     各次数采批次与处理产物
/data/uv-cache/                     uv 下载 / 构建缓存
```

`/data/vla_runs/<批次名>/raw` 是原始输入，`work` 是系统生成的结果。代码、缓存和 RAW 不要混在一个目录。开始前用 `df -h /data` 确认已挂载且空间足够；没有写权限时由管理员建立目录并把这两个具体目录的权限交给运行操作台的账号：

```bash
mkdir -p /data/vla_runs /data/uv-cache
```

### 4.2 批次与路径

一次完整数采对应一个批次目录。RAW 是 `.npz` 文件加同名 `_media` 图像目录：

```text
/data/vla_runs/<批次名>/
└── raw/
    ├── episode_000000.npz
    ├── episode_000000_media/        # head / right_wrist 图像
    ├── episode_000001.npz
    └── episode_000001_media/
```

操作台里选的是批次名（如 `20260917_ball`），不是 `raw` 或单个 episode。各目录由系统推导：

```text
RAW_ROOT      /data/vla_runs/<批次名>/raw
WORK_ROOT     /data/vla_runs/<批次名>/work
CURATED_ROOT  /data/vla_runs/<批次名>/work/curated
QUALITY_ROOT  /data/vla_runs/<批次名>/work/quality
EXPORT_ROOT   /data/vla_runs/<批次名>/work/lerobot
```

确认数采程序已结束、文件已完整交付后再处理；不要手动改名、补造或移动 RAW 里的文件。

### 4.3 变量

```bash
cd ~/heymandex-vla-data-engineering
export UV_CACHE_DIR=/data/uv-cache
RAW_ROOT=/data/vla_runs/<批次名>/raw
WORK_ROOT=/data/vla_runs/<批次名>/work
CURATED_ROOT="$WORK_ROOT/curated"
QUALITY_ROOT="$WORK_ROOT/quality"
EXPORT_ROOT="$WORK_ROOT/lerobot"
DATASET_NAME=rm65_sg100_mainline
HF_REPO=<组织>/<数据集>
LEROBOT_PYTHON=<OpenPI 仓>/.venv/bin/python
HF_PYTHON="$LEROBOT_PYTHON"
```

### 4.4 `config/ui.toml`

路径配置由数据工程人员核对本机后填写，里面不放 token。键的定义在 `src/vla_data/ui/config.py`：

| 键 | 必填 | 含义 |
|---|---|---|
| `allowed_data_roots` | 是 | 操作台可见的批次根目录；所有 run、工作与导出路径都必须在其内 |
| `allowed_raw_roots` | 是 | 允许的 RAW 根目录 |
| `state_dir` | 是 | 操作台状态目录（`jobs.sqlite3` 与 `logs/<任务号>.log`），须在某个数据根内；不写 RAW |
| `default_hf_repo`、`default_hf_target` | 是 | 默认 HF Dataset Repo ID 与默认目标；`default_hf_target` 必须是下面某个 `id` |
| `uv_cache_dir` | 是 | 任务子进程的 `UV_CACHE_DIR` |
| `lerobot_python` | 是 | LeRobot 解释器（见 3.3） |
| `hf_python` | 否 | HF 解释器；不填则用 `lerobot_python` |
| `host`、`port` | 否 | 监听地址与端口，默认 `127.0.0.1`、`8765`；只能监听本机 loopback |
| `[run_overrides.<批次名>]` | 否 | 按批次覆盖 `raw_root`、`export_root`、`episode_ids`、`read_only` |
| `avp_python`、`avp_root` | 否 | 真机 DAgger 批次用的 AVP curator 解释器与能导入 `sg100_teleop` 的仓库根；两项都有效时数据源处才出现“本批次是真机 DAgger 数据”勾选框 |
| `[[hf_targets]]` | 至少一项 | HF 目标：`id`、`label`、`dataset_name`、`repo_id`、`kind`（`standard` 或 `dagger`，默认 `standard`）；`id` 与 `repo_id` 不可重复 |

仓库里的 `config/ui.toml` 是示例；其中解释器路径按本机替换。HF 目标下拉框只列出与本批导出类型一致的仓库。

## 5. 数采人员操作与新电脑部署说明（操作台）

### 5.1 启动

新电脑按第 3、4 节装好环境、配好 `config/ui.toml` 并完成 `hf auth login` 后，在仓库根目录用已有的 `.venv` 启动：

```bash
cd ~/heymandex-vla-data-engineering
PYTHONPATH="$PWD/src" .venv/bin/python -m vla_data.ui --config config/ui.toml --port 8765
```

浏览器打开 `http://127.0.0.1:8765`（只能在该电脑本机打开）。停止服务用启动终端的 `Ctrl-C`；处理中不要强制断电。浏览器关闭或刷新不会停止后台任务，重新打开后到“处理记录”查看状态与日志。页面左侧“使用帮助”可离线打开本说明。帮助页读取的就是仓库根目录的 `README.md`，按纯文本显示；它在源码检出或可编辑安装（`uv sync`）下可用，装成 wheel 的环境里没有这个文件，页面会提示“本地使用说明不存在，请联系数据工程人员”。

### 5.2 页面与操作顺序

页面六个步骤卡片：01 数据源、02 数据清洗、03 LeRobot 导出、04 本地验证、05 HF 上传检查、06 正式上传。

1. **数据源**：在“选择数采批次（Run）”里选完整批次名，核对“RAW 输入”路径、原始 Episode 数量、Task 预览（每条轨迹的原始语言指令）以及头部、腕部相机 Episode 计数。数量为 0、Task 为空或缺一路相机时停止并报告。
2. **是否真机 DAgger 数据**：只有确认本批是“推理过程中由 G7 手套接管手部、系统自动归档”的批次时才勾选“本批次是真机 DAgger 数据”，普通数采批次一律不勾。勾选状态随批次保存；清洗完成后仍然可以改，但改了之后要按新声明重新清洗，导出、验证和 HF 操作才会恢复可用。
3. **数据清洗**：点“开始数据清洗”，后台依次运行 D2 与 D3，不修改 RAW。绿色“通过”表示完成；黄色“有警告”可以继续但必须看原因；红色“失败/拒绝”表示该 Episode 不能进入后续步骤。重新运行已有清洗结果需要二次确认。
4. **Episode 检查结果**：表格逐条显示物理检查、质量检查、有效帧数和结果。点“查看原因”看中文摘要（例如“缺少腕部相机数据”“没有可用于训练的有效数据区间”“状态和动作的时间顺序异常”），排错时再展开“高级信息”。
5. **LeRobot 导出**：确认后点“生成 LeRobot 数据集”。只导出连续的有效区间。高级选项一般保持默认：验证集比例 `0`、划分随机种子 `17`；小批次不保证产生 `val/`。
6. **本地验证**：点“验证 LeRobot 数据集”，必须看到“本地数据验证通过”才能进入 HF 页。
7. **HF 上传检查**：在 Hugging Face 页确认登录账户、目标仓库与可见性，点“检查 HF 上传计划”。这是只读的 Dry Run，不上传；核对“远端已有 Episode”“本批输入 Episode”“重复 Episode”“新增 Episode”“上传后 Episode 总量”。
8. **HF 正式发布**：只有确认确有新增、目标仓库与预期一致、本地验证通过时，才点“上传到 Hugging Face”，并在弹窗里再次核对后勾选确认。

### 5.3 D2 诊断

点 Episode 行里的“查看 D2 诊断”才会按需读取这一条，不会在打开批次时批量分析。诊断页区分两类信息：

- **D2 rejection evidence**：来自 `cleaning_report.json` 或只读执行的原始 D2 逻辑，含 candidate、accepted、原始 rejection code 与代表性 rejected rows。
- **RAW-derived diagnosis**：由 RAW 的时间戳、有效位、帧号、动作和反馈信号推导的健康状态（如 `HEAD CAMERA FROZEN`），用于定位采集端故障，不是新的 D2 拒绝原因。

“Rejection Groups (may overlap)”的 ACTION、FEEDBACK、CAUSALITY、CAMERA 计数可能重叠，不能相加。需要远程排查时点“复制 Diagnostic Report”。

### 5.4 “数据处理任务”与“处理记录”

它不是机器人的 Task 指令，而是后台工作记录：任务编号、阶段、状态、起止时间、耗时和日志。“等待中”表示排队，“处理中”表示在跑，“已完成（有警告）”需要看原因。

### 5.5 同时导出 frame JSON（可选）

导出卡片里勾选“同时导出 frame JSON”（默认关闭）后，系统先完成并验证 LeRobot，再把逐帧的八字段 `frames.jsonl` 与头部、腕部 PNG 保存到本批次的 `work/frame-json/<任务编号>/`。它只留在运行操作台的机器本地，**不上传 HF**，也不新增依赖。字段：

| 字段 | 内容 |
|---|---|
| `t` | 标准表格里的时间戳，episode 内从 0 开始，单位秒 |
| `image_top` / `image_hand` | 相对 `frames.jsonl` 的 PNG 路径；图片由导出的 MP4 解码，腕部方向与视频一致 |
| `joint_pos` | `observation.state`，原始 17 维实测值 |
| `action` | `action`，原始 17 维实际生效命令 |
| `depth_top` / `depth_hand` | 当前数据合同不含深度，固定写 `null` |
| `success` | 整数；每个导出 episode 的最后一帧为 `1`，其余为 `0`。这是按边界生成的约定标记，不是采集时标注的任务成败 |

JSON 导出失败时已完成的 LeRobot 结果仍保留，未完成的 JSON 临时目录会清理；处理问题后可以重新导出。命令行对应 `export-lerobot --frame-json-root <新目录>`：输出目录必须尚不存在，且与输入目录互不重叠。

## 6. 命令行参考

CLI 是工程师可审计、可脚本化的底层接口，程序名 `vla-data`（`uv sync` 后为 `.venv/bin/vla-data`，等价于 `uv run --no-sync vla-data`）。退出码：`0` 没有 episode 失败；`1` 有 episode 失败；`2` 全局错误（流程被阻断）；`3` 已上传但远端验收未完成。

`--help` 列出全部子命令，`vla-data <子命令> --help` 列出该子命令的全部参数。

```bash
.venv/bin/vla-data --help
.venv/bin/vla-data export-lerobot --help
.venv/bin/vla-data publish-hf --help
```

主线各步共用的参数：`--input-root`、`--output-root`（都必填）、`--episode <episode_XXXXXX>`（只处理一条）、`--workers N`（默认 1）、`--force`、`--dry-run`、`--verbose`。

### 6.1 主线

```bash
# D2：RAW → Curated v1
.venv/bin/vla-data build-curated --input-root "$RAW_ROOT" --output-root "$CURATED_ROOT" --workers 4
# D2 的独立只读校验
.venv/bin/vla-data validate-curated --input-root "$CURATED_ROOT" --episode episode_000000
# D3：质量检查
.venv/bin/vla-data quality --input-root "$CURATED_ROOT" --output-root "$QUALITY_ROOT" --workers 4
# D6：导出 LeRobot v2.1
.venv/bin/vla-data export-lerobot --curated-root "$CURATED_ROOT" --quality-root "$QUALITY_ROOT" \
  --output-root "$EXPORT_ROOT" --dataset-name "$DATASET_NAME" \
  --validation-fraction 0.1 --split-seed 17 --lerobot-python "$LEROBOT_PYTHON"
# D6：独立验证已有的导出
.venv/bin/vla-data validate-lerobot --output-root "$EXPORT_ROOT" --lerobot-python "$LEROBOT_PYTHON"
```

- `build-curated` 另有 `--expert-exclude EPISODE_ID`（可重复）把某条明确排除出专家训练。
- `run` 把若干阶段串起来：`--input-root`、`--work-root`、`--stages curated,validate,quality`（默认）加共用参数。
- `export-lerobot` 另有 `--frame-json-root <目录>`（见 5.5）、`--force`、`--dry-run`。默认 `--dataset-name vla-local`、`--validation-fraction 0`、`--split-seed 0`；按来源 episode 划分，同一来源的派生 episode 不会跨 `train`/`val`。
- `validate-lerobot` 从 `export_summary.json` 重建计划，逐行核对来源记录，再用 `lerobot_python` 做官方回读。

### 6.2 HF 发布

```bash
# 只读：读取远端当前状态并计算上传计划
.venv/bin/vla-data publish-hf --dataset-root "$EXPORT_ROOT/train" --repo-id "$HF_REPO" \
  --hf-python "$HF_PYTHON" --lerobot-python "$LEROBOT_PYTHON" --dry-run
# 正式发布：先验证本地导出，再合并、重建、验证、上传、按固定 Commit SHA 验收
.venv/bin/vla-data publish-hf --dataset-root "$EXPORT_ROOT/train" --repo-id "$HF_REPO" \
  --hf-python "$HF_PYTHON" --lerobot-python "$LEROBOT_PYTHON"
```

- `publish-hf` 另有 `--verification-mode listing|full|auto`（默认 `listing`）、`--revision <SHA>`（只验收该提交）、`--cache-dir`、`--retry-verification <SHA>`（只重试已记录提交的验收，不上传）、`--force`。`--force` 是保守的重试开关，不会复制 episode，也不会删除不认识的远端文件；不要用它绕过失败。
- 发布时一次只指定一个 split 根目录（`train/` 或 `val/`）；要发布 `val/` 就用另一个 HF 仓库。

### 6.3 真机 DAgger 批次

```bash
# D2：手部接管的 RAW 交给保留专家掩码的 AVP curator（在 avp_python 里运行）
.venv/bin/vla-data build-curated --input-root "$RAW_ROOT" --output-root "$CURATED_ROOT" \
  --dagger --avp-python <AVP 环境的 python> --avp-root <AVP-SG100 仓库根>
# D6：带 --dagger；现场确认过结束方式的接管用 --confirm-finish 逐条点名（可重复）
.venv/bin/vla-data export-lerobot --curated-root "$CURATED_ROOT" --quality-root "$QUALITY_ROOT" \
  --output-root "$EXPORT_ROOT" --dataset-name rm65_sg100_dagger \
  --validation-fraction 0.1 --split-seed 17 --lerobot-python "$LEROBOT_PYTHON" \
  --dagger --confirm-finish episode_000003 --confirm-finish episode_000007
```

不带 `--dagger` 时，手部接管的 RAW 在 D2 被拒绝；带 `--dagger` 时批次里混入的普通 RAW 被拒绝。两类数据不要混在一个批次里。

## 7. 数据契约

### 7.1 LeRobot 特征

| LeRobot feature | 类型与来源 |
|---|---|
| `observation.state` | `float32[17]`：`arm_qpos_rad[6]` + `hand_feedback_sdk_rad[11]`，均为测量反馈 |
| `action` | `float32[17]`：`arm_qcmd_sent_rad[6]` + `hand_qcmd_effective_canonical_rad[11]`，均为实际发送/生效命令 |
| `observation.images.head` | RGB 视频，来自 RAW 相机角色 `head` |
| `observation.images.wrist` | RGB 视频，来自 RAW 相机角色 `right_wrist` |
| `task` | 采集时的原始 `language_instruction` |

- 17 维的顺序固定为 RM65 六个关节在前、SG100 十一个关节在后（`rm65_joint1..6`，`thumb_j1..3`、`index_j1..3`、`middle_j1..2`、`little_j1..3`），手部为 SG100 SDK-user 弧度。真机 DAgger 导出的来源记录会写下 `joint_order` 与 `published_hand_domain`，训练前用它核对本批与基础示教一致。
- RAW、D2 与本地导出中的语言逐字保持：不 lowercase、不 trim、不改写，也不经过 D4/D5。HF 累计发布只有一个明确例外：完全匹配的 `Place the motor into the fixture` 发布为 `Place the motor into the fixture.`。
- 导出时腕部相机的帧被旋转 180°（头部 0°）。下游推理端在策略输入处再转 180°，于是推理看到的腕部画面与 HF 数据一致。

### 7.2 Episode 与边界

一个 LeRobot episode 是**一条连续的 clean 物理轨迹**。D2 的边界或 D3 的 `False` 都会切断轨迹：`[0,100)` 干净、`[100,120)` 无效、`[120,300)` 干净，导出两个 episode `[0,100)` 和 `[120,300)`，绝不拼成 `[0,300)`。同一个 task 可以对应多个独立 episode；task 不是 episode 的身份。

### 7.3 RAW v4 与来源记录

- 输入是 `raw/episode_XXXXXX.npz` 加同名的 `episode_XXXXXX_media/`；元数据 `schema_version >= 4`、`robot_qcmd_hand_domain = sdk_user_rad` 为 RAW v4。
- 来源追踪包含 `source_episode_id`、`source_start_index`、`source_end_index`（右端不含）和 task 的 UTF-8 SHA-256。
- 媒体目录的 `metadata.json` 可带 `episode_tags`：`failure_recovery`（失败后恢复的数据）、`dagger`（真机 DAgger 数据）；两者可同时存在，缺标签的旧数据不会被推断为纠错数据。`episode_source` 为 `clean_demo`、`reconstructed_recovery` 或 `online_takeover`。标签经 Curated metadata 与导出 provenance 传递，上传前写入 `meta/episodes.jsonl`（含中文 `episode_tag_labels`）与 `meta/source_provenance.jsonl`。

### 7.4 LeRobot v2.1 目录

```text
lerobot/
├── export_summary.json
├── export_provenance.jsonl
├── export_validation.json
├── train/
│   ├── data/          # Parquet
│   ├── videos/        # MP4
│   └── meta/          # task、episode、统计与 source_provenance.jsonl 等
└── val/               # 只在 val 有 episode 时存在
```

正式输出就是 LeRobot v2.1 的 Parquet + MP4 + metadata；没有 HDF5 导出器或转换器，下游训练直接读 LeRobot 数据结构。

## 8. 标准数据与真机 DAgger 数据

两类数据是两种数据集，**各自独立导出**，互不混在一个批次里。

| | 标准数据 | 真机 DAgger 数据 |
|---|---|---|
| 来源 | AVP 遥操数采（`episode_source = clean_demo`） | 推理中 G7 手套接管 SG100 手、RM65 仍执行策略（`hand_only_v1`，`episode_source = online_takeover`，`input_source = glove`，`episode_tags` 含 `dagger`） |
| D2 清洗 | 本仓 `cleaning/` | 经 `avp_python` / `avp_root` 调用 AVP-SG100 的掩码保留 curator `sg100_teleop.data_collection.build_curated_episode` |
| 长度门槛 | D3 要求清洗后不少于 300 帧（30 FPS 下 10 秒），否则 `EPISODE_TOO_SHORT` | 手部接管不设这条门槛；其余质量检查照常 |
| 导出特征 | `observation.state[17]`、`action[17]`、两路 RGB | 另带 `expert_action_mask`（`bool[17]`）：逐帧标记由人驱动的手部关节；机械臂六维永远为否 |
| 声明 | — | 数据源处勾选“本批次是真机 DAgger 数据”（或 CLI `--dagger`） |
| HF 目标 | `kind = "standard"` 的目标 | 只能是 `kind = "dagger"` 的目标（当前 `PPPPPilot/BiyiDAgger`，独立私有仓库） |

### 8.1 接管的结束方式与导出资格（来源契约 v5）

接管的 RAW 与来源记录如实写下这次接管是怎样结束的（`src/vla_data/contracts/source_contract.py`，与 AVP-SG100、OpenPI 三仓同一份文本）：

| `finish_basis` | 含义 | `finish_physical_confirmation` | `finish_confirmed_by` | 导出 |
|---|---|---|---|---|
| `measured_posture` | 实测手部姿态确认手已在 Mode 2 | `true` | `measurement` | 照常导出 |
| `session_confirmation_and_backend_acknowledgement` | 本部署没有可用的姿态测量，以“会话确认 + backend 对本次 Mode 2 请求的回执”结束 | `null` | `operator`（现场确认后） | 默认不导出，原因 `FINISH_NOT_CONFIRMED_BY_MEASUREMENT`；现场人员逐条确认后导出 |
| `manual_recording_end` | 采集端在自动条件满足前手动结束 | — | — | 不属于 v5 的实测或回执样本，不能导出 |

采集端目前没有可用的实测手部姿态（SG100 反馈映射未验收），所以现在真机录到的接管按 Mode 2 自动完成的都是第二行：本地完整保存、可以追溯；导出时默认不导出。**这不是采集出错，不需要重采。**

- **现场确认**：在导出卡片“接管的结束方式 · 现场人员人工确认”里逐个勾选要确认的接管，再点“生成 LeRobot 数据集”。勾选即表示确认这次接管的结束方式；来源记录写明“由现场人员确认”，任务记录里记下谁、何时、确认了哪些。不勾选的照旧排除。只放开 `FINISH_NOT_CONFIRMED_BY_MEASUREMENT` 这一条，其它排除原因不变。
- **采集端手动结束与导出确认不同**：有效纠正后点“手动结束 DAgger 录制”可以正常完成本地录制；若当时尚未满足自动结束条件，记为 `manual_recording_end`，不能用导出页的现场确认替代。
- 记录与 RAW 对不上的接管被拒绝：`CURATED_FINISH_DISAGREES_WITH_RAW`、`CURATED_FINISH_DISAGREES_WITH_REPORT`、`RAW_CHANGED_AFTER_CLEANING`。不要手工修改 RAW、curated metadata 或清洗报告去绕过。
- 测试替身数据带合成标记，导出与发布都会拒绝，不会混进真机数据集。

## 9. 可选标注路径 D4 / D5

用于研究或诊断，不是 RAW → HF 主线的要求。只有走旧的语义清单路径时才用到 `export-lerobot --manifest-root`。

```bash
# D4：两遍式分层语义标注（默认供应商 standard-glm，需要 GLM_API_KEY 或 ZHIPU_API_KEY）
.venv/bin/vla-data annotate --curated-root "$CURATED_ROOT" --quality-root "$QUALITY_ROOT" \
  --output-root "$WORK_ROOT/annotation" --episode episode_000000 \
  --provider standard-glm --prompt-version v3.3
# D4 供应商的零推理诊断（MCP 握手与工具发现；需要 Z_AI_API_KEY）
.venv/bin/vla-data probe-provider --provider coding-plan-vision-mcp
# D5：按置信度门槛核验标注
.venv/bin/vla-data verify-annotations --annotation-root "$WORK_ROOT/annotation" \
  --quality-root "$QUALITY_ROOT" --output-root "$WORK_ROOT/verification" --confidence-threshold 0.8
# D5 人工复核单条（保留 D4 标注）
.venv/bin/vla-data review-annotation --verification-root "$WORK_ROOT/verification" \
  --episode episode_000000 --status HUMAN_VERIFIED
# 旧路径：由已批准的标注与核验结果生成训练清单
.venv/bin/vla-data build-manifest --curated-root "$CURATED_ROOT" --quality-root "$QUALITY_ROOT" \
  --annotation-root "$WORK_ROOT/annotation" --verification-root "$WORK_ROOT/verification" \
  --output-root "$WORK_ROOT/manifest"
```

`annotate` 另有 `--concurrency`、`--max-temporal-points`、`--prompt-version v1|v2|v3|v3.1|v3.2|v3.3`、`--baseline-annotation-root`、`--force`、`--dry-run`、`--verbose`；`review-annotation` 另有 `--instruction`、`--reviewer`、`--semantic-segment-id`、`--start-curated-index`、`--end-curated-index`，`--status` 取 `HUMAN_VERIFIED`、`HUMAN_CORRECTED` 或 `REJECTED`；`verify-annotations` 另有 `--policy-version`（默认 `confidence_gate_v1`）；`build-manifest` 另有 `--seed`、`--validation-fraction`、`--episode`、`--force`、`--dry-run`。

只读的质检视频回放：`vla-data render-rgb-review --curated-root … --quality-root … --output-root … --episode episode_000000 --selection valid|invalid|all`。

## 10. 本地验证与 HF 发布

- **本地验证**核对 17 维状态、17 维动作、头部与腕部视频、Task、Episode 边界、来源记录，以及官方 LeRobot API 回读；真机 DAgger 数据还逐帧核对专家掩码与清洗结果一致。任何失败都要停止，HF 阶段被阻断。
- **Dry Run** 只读取当前远端状态并计算计划，不上传。
- **正式发布**依次做：读取当前 HF 数据集 → 按来源去重 → 合并新 episode → 本地重建完整 LeRobot v2.1 → 验证 → 上传 → 按固定 Commit SHA 重新下载 → 再次回读验证。Chunk、Parquet、MP4 的内部排布由程序负责，不需要手动处理。
- **成功标准**：非空 Commit SHA、正确的 Episode 总量与帧数、远端验证 PASS（对应同一个 Commit SHA）、官方 LeRobot 回读 PASS、文件比对无差异。只看到“任务结束”或一条成功提示不算；记录 Commit SHA 与批次名。

累计发布语义：

- 追加单位是 **logical episode**，不是 chunk。`chunk-000` 只是 LeRobot 的存储细节，两个独立导出都可能含它，不要用今天的 `chunk-000` 覆盖昨天的文件，也不需要手工改名。Day 1 有 100 条、Day 2 新增 50 后 latest 有 150 条，旧 episode 不被覆盖。
- 重复上传同一批：`DUPLICATES=N`、`TO_APPEND=0`、`NO_NEW_EPISODES`，不产生新提交。部分重叠（远端 10 条、本批 4 条其中 2 条已有）结果是 2 duplicates、2 append、12 total。已在远端的来源自动去重；本批内部重复同一来源则拒绝。
- 电机任务的句号规范化只发生在隔离的累计发布输出，不改 RAW、Curated 或本地导出；`source_original_task_sha256` 与 `source_run_key` 始终依据采集原文。
- 远端完成一致性删除后，已发布但现在缺失的来源不会因旧本地批次重传而补回。

验收方式与重试：

- 默认 `--verification-mode listing` 不下载视频或 Parquet，只读取固定提交的 HF 文件列表、LFS 哈希及少量元数据，核对文件大小、SHA-256、episode 与帧数。`full` 主动启用全量下载与官方 LeRobot 回读，下载上限默认 43200 秒（`VLA_HF_DOWNLOAD_TIMEOUT_SECONDS` 可调）。
- 上传成功后立即记录 commit 与验收状态；中断或校验失败不算验收成功，CLI 返回码为 `3`，操作台显示“已上传 · 验收待完成”，可点“重试验收”或用 `--retry-verification <SHA>` 只复核该提交（不上传、不移动标签）。

初始有效的累计 baseline 是 `PPPPPilot/VLADexData@2347702eed03bb3b4a54c1f4598c47c98e804e45`（4 episodes、1055 frames、task `grab the ball`）。正常发布始终校验**现有有效的 HEAD**，这个 SHA 只是历史起点，不是写死的常量。

## 11. 跨仓接口

| 仓库 | 与本仓的关系 |
|---|---|
| `AVP-SG100`（分支 `Biyi`） | 产出标准数采的 RAW v4；其 `sg100_teleop/data_collection/build_curated_episode.py` 是真机 DAgger 批次的 curator（经 `avp_python`、`avp_root` 调用）；`source_contract.py` 三仓各存一份、逐字相同 |
| `biyivla-pi05-openpi`（`main`） | G7 接管录制写出 RAW v4 `hand_only_v1`；训练侧读取本仓发布到 HF 的 LeRobot 数据集（`PPPPPilot/BiyiVLA`）与真机 DAgger 数据集（`PPPPPilot/BiyiDAgger`），并按同一份来源契约核对；其 `.venv` 在本机兼作 `lerobot_python` |
| Hugging Face | 发布目标：`kind = "standard"` 与 `kind = "dagger"` 两类私有或公开的 Dataset 仓库 |

离线检查手部接管数据：`PYTHONPATH=src .venv/bin/python -m vla_data.export.hand_only_offline`（`src/vla_data/export/hand_only_offline.py`）。它只接受显式合成、`hardware_execution=false`、`training_ready=false` 的 `hand_only_v1`，产物是一个官方 LeRobot v2.1 读写的小数据集（`dataset/`，含 `observation.state`、`recorded_action` 与两路 RGB）、逐步的 `expert_labels.npz`（`expert_action_mask`、`hand_mode_generation` 与来源索引）、固定 `simulation=true`、`training_ready=false`、`publication_allowed=false` 的 `offline_manifest.json`，以及 `readback.json` 回读证据。标准的 `export-lerobot` 与官方写入器拒绝把手部接管数据写成普通 action 标签。

## 12. 常见问题

| 情况 | 原因 | 处理 |
|---|---|---|
| HF 未登录或认证不可用 | 运行账号未 `hf auth login`，或凭据不适用于配置的解释器 | 用同一系统账号运行 `hf auth whoami`；仍失败联系管理员 |
| 仓库状态未确认或上传被拒绝 | HF 连接、认证或写权限不可用 | 刷新仓库状态并确认权限；Private/Public 均可上传，不必改可见性 |
| 找不到批次或 RAW 路径错误 | 批次目录不在 `allowed_data_roots` 内、没有 `raw/`，或权限不足 | 核对批次目录与交付路径，不改文件内容 |
| 原始 Episode 为 0 | 没有符合命名的 `.npz`，或录制未交付完成 | 暂停，核对数采交付；不要造空 episode |
| 缺少头部或腕部相机 | 图像目录或相机采集不完整 | 记下 Episode 编号，联系工程人员；不要复制其他帧充数 |
| D3 `EPISODE_TOO_SHORT` | 清洗后少于 300 帧 | 该条已拒绝，需补采；真机 DAgger 的手部接管不设这条门槛 |
| D2“手部接管数据要按真机 DAgger 批次处理” | 手部接管的 RAW 放进了未勾选的普通批次 | 确认确为真机 DAgger 采集后，在数据源处勾选并重新清洗 |
| D2“真机 DAgger 批次只接受手部接管的 Episode” | 勾选的批次里混有普通数采 RAW | 按数据的真实来源拆分批次，不要改 RAW |
| “未配置 AVP curator” | 没有配置 `avp_python` / `avp_root` | 请数据工程人员配置后再处理 |
| “真机 DAgger 数据只能上传到真机 DAgger 数据的 HF 数据集目标”（或相反） | HF 页选的仓库类型与本批导出不一致 | 重新选择 HF 数据集目标 |
| 导出排除 `FINISH_NOT_CONFIRMED_BY_MEASUREMENT` | 接管以“会话确认 + backend 回执”结束，没有实测确认，也没有人工确认 | 不是采集错误，不需要重采；现场确认过结束方式的，在导出卡片里逐条勾选 |
| 数据源处的勾选框改了之后，导出、验证与 HF 按钮不可用 | 声明与现有清洗结果不一致 | 按新声明重新清洗（需要二次确认）后恢复 |
| 导出排除 `CURATED_FINISH_DISAGREES_WITH_RAW`、`CURATED_FINISH_DISAGREES_WITH_REPORT`、`RAW_CHANGED_AFTER_CLEANING` | 清洗结果或 RAW 在清洗之后被改动 | 不要手工修改任何一方去绕过，联系数据工程人员 |
| D3 没有有效数据 | 时间、运动或质量检查排除了全部数据 | 查看中文原因与技术详情，停止导出 |
| `NO_NEW_EPISODES` | 本批已全部存在于远端 | 正常的幂等结果，不是错误；记录即可，不上传 |
| `unknown remote files` | 远端存在程序不认识的文件 | 停止并核对仓库内容，联系数据工程人员；不要用 `--force` 覆盖，不要手动删远端文件 |
| `remote HEAD changed` | Dry Run 之后远端版本变化 | 重新执行 Dry Run，不沿用旧确认 |
| fresh cache not empty | 验收缓存目录不为空 | 用 `mktemp -d -p "$WORK_ROOT" hf_verify_XXXXXXXX` 重新建空目录 |
| “已上传 · 验收待完成” | 上传完成但远端验收未通过或中断 | 用“重试验收”或 `--retry-verification <SHA>` 只复核该提交 |

**哪些问题不要自己修**：不要改 RAW、Parquet、MP4、来源记录、Task 原文、HF chunk 或远端仓库结构；不要用 `--force` 绕过失败；不要在不明原因时改门槛。保留批次名、Episode 编号、任务编号、页面上的中文摘要与高级详情，联系算法或数据工程人员。

## 13. 每日标准 SOP

```text
□ 数采完成并确认录制程序已停止
□ 数据完整放入 /data/vla_runs/<批次名>/raw
□ 启动操作台，选择完整数采批次（不是 raw 或单个 Episode）
□ 核对 Episode 数、Task、头部与腕部相机
□ 开始数据清洗，查看失败或警告 Episode 的中文原因
□ 生成 LeRobot 数据集（一般保持默认划分选项）
□ 本地验证 PASS
□ 确认 HF 登录账户、目标 Dataset Repo 及写权限（Private/Public 均支持）
□ 执行 HF Dry Run，核对重复、新增与预期总数
□ 人工确认后才执行 HF 正式上传；无新增则不上传
□ 远端验证 PASS、官方 LeRobot 回读 PASS、文件比对无差异
□ 记录 Commit SHA、批次名和最终 Episode 与帧数
```

完成以上全部检查才算该批数据发布验收完成。需要训练时由负责 OpenPI 的工程人员另行处理，操作台不执行训练。

## 14. 离线验证

在仓库根目录，用已有的 `.venv`：

```bash
uv run --no-sync ruff format --check .
uv run --no-sync ruff check .
git diff --check
uv run --no-sync pytest -q                                   # 全部树内测试
VLA_LEROBOT_PYTHON="$LEROBOT_PYTHON" uv run --no-sync pytest -q   # 另外运行需要 LeRobot 环境的集成用例
```

需要 LeRobot 环境的集成用例在没有 `VLA_LEROBOT_PYTHON` 时跳过。操作台的回归（`tests/ui/`）覆盖路由、CSRF 与来源校验、页面元素、HF 目标以及帮助页，不连接 HF；另有少数用例在本机存有历史验收 episode 时才运行，否则跳过。界面联调可以在临时目录里进行：写一份把 `allowed_data_roots`、`allowed_raw_roots`、`state_dir` 指向临时目录的配置交给 `--config`，`--port` 选一个空闲端口，只从本机 loopback 访问。

## License and copyright / 许可与版权

Copyright © 2026 Hangzhou HeymanDex Technology Co., Ltd. Company-owned original code is proprietary / all rights reserved, subject to [LICENSE](LICENSE) and existing valid grants. Public access grants no additional open-source permission; use, modification, redistribution or commercialization requires prior written authorization except as permitted by existing licenses, applicable law or GitHub terms, including public viewing/forking rights.

Third-party and previously licensed material retains its own terms; no third-party ownership is claimed. In particular, `src/vla_data/contracts/source_contract.py` is byte-identical to the shared file distributed in the MIT/Apache companion repositories; existing valid grants are preserved, with the original texts retained in [LICENSES/MIT-VisionProTeleop.txt](LICENSES/MIT-VisionProTeleop.txt) and [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt). This does not license the whole repository under MIT/Apache or revoke earlier grants. Earlier release provenance and copied/derived material require company/legal scope review.

Company trademarks, CAD, datasets, weights and SDK assets are separate from software-license grants; no new asset rights are granted and existing rights remain valid.
