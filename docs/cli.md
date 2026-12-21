# CLI reference

根目录 [README](../README.md) 是 production happy path。本页补充命令语义；
MAINLINE 与 OPTIONAL 不可混为一条 eligibility chain。
本机约定 `UV_CACHE_DIR=/data/uv-cache`；按 README 设置后使用
`uv run --no-sync`，不会执行依赖同步。

## Production CLI — stops at HF verification

| Command | Role |
| --- | --- |
| `vla-data build-curated` | RAW → causally valid physical Curated v1 |
| `vla-data validate-curated` | Independent read-only Curated validation |
| `vla-data quality` | D3 reports and clean-transition masks |
| `vla-data export-lerobot` | Direct D2+D3 contiguous runs → LeRobot v2.1 |
| `vla-data validate-lerobot` | Reconstruct source plan and official reload |
| `vla-data publish-hf --dry-run` | Local official reload and production publication preflight |
| `vla-data publish-hf` | Publish one validated split to an existing private or public HF repo and verify it |
| `vla-data publish-hf --revision SHA` | Read-only fresh download/reload of a pinned revision |

### Curation and quality

```bash
uv run --no-sync vla-data build-curated \
  --input-root RAW \
  --output-root CURATED \
  --episode episode_000000

uv run --no-sync vla-data validate-curated \
  --input-root CURATED \
  --episode episode_000000

uv run --no-sync vla-data quality \
  --input-root CURATED \
  --output-root QUALITY \
  --episode episode_000000
```

省略 `--episode` 处理 discovery 得到的全部 canonical episode。batch stage 逐 episode
隔离；已验证且 fingerprint 相同的工件 skip。`--force` 请求 staging 重建，不会就地改
RAW 或 Curated。

`vla-data run --input-root RAW --work-root WORK --stages curated,validate,quality`
只是前三步的 batch orchestration；它不运行 annotation/export/HF。

真机 DAgger 批次（`hand_only_v1`：推理过程中由 G7 手套接管手部）在 `build-curated` 加
`--dagger --avp-python <能导入 sg100_teleop 的解释器> --avp-root <AVP 仓库根>`：每个 hand-only RAW
交给 AVP 的掩码保留 curator 在子进程里清洗，再用本仓的 Curated v1 校验器核对。不声明时 hand-only RAW
照旧被拒（`HAND_ONLY_REQUIRES_DAGGER_BATCH`）；声明的批次里出现普通 RAW 记为失败
（`DAGGER_BATCH_REQUIRES_HAND_ONLY`）。带合成标记的替身来源一律拒绝。RAW 在录制后被动过
（`RAW_CHANGED_AFTER_RECORDING`）同样拒绝。

```bash
uv run --no-sync vla-data build-curated \
  --input-root RAW \
  --output-root CURATED \
  --dagger \
  --avp-python /path/to/VisionProTeleop/.venv/bin/python \
  --avp-root /path/to/VisionProTeleop
```

`--dagger` 必须同时给出 `--avp-python` 与 `--avp-root`（缺任一项报“a DAgger batch needs the AVP
curator”）；`--avp-python` 保留 venv 的路径，不要写成它指向的基础解释器。`vla-data run`
（`--stages curated,validate,quality`）接受同样的这三个参数。省略 `--episode` 处理整个批次。

### Direct production export

```bash
uv run --no-sync vla-data export-lerobot \
  --curated-root CURATED \
  --quality-root QUALITY \
  --output-root EXPORT \
  --dataset-name rm65_sg100_mainline \
  --validation-fraction 0.1 \
  --split-seed 17 \
  --lerobot-python /data/projects/vla_ws/openpi/.venv/bin/python
```

真机 DAgger 批次导出加 `--dagger`：只收 hand-only episode，特征多一个逐帧 `expert_action_mask`
（bool[17]），provenance 带 `joint_order` 与 `published_hand_domain`，供训练侧核对（接管数据集一侧必需；基础数据集一侧是正常数据，2026-12-17 起按用户决定永久豁免配对）；它只能
发布到真机 DAgger 的 HF 目标。结束方式由实测手部姿态确认的接管照常导出；以“会话确认 + backend 回执”结束的接管
默认按 `FINISH_NOT_CONFIRMED_BY_MEASUREMENT` 排除，现场人员确认其结束方式后，用 `--confirm-finish <episode_id>`
（每个 Episode 重复一次）点名导出（2026-12-21）。详见 [HAND_ONLY_OFFLINE.md](HAND_ONLY_OFFLINE.md)。

```bash
uv run --no-sync vla-data export-lerobot \
  --curated-root CURATED \
  --quality-root QUALITY \
  --output-root EXPORT \
  --dataset-name rm65_sg100_dagger \
  --validation-fraction 0.1 \
  --split-seed 17 \
  --lerobot-python /data/projects/vla_ws/openpi/.venv/bin/python \
  --dagger
```

`--dagger` 只走直接导出（必须同时给出 `--curated-root` 与 `--quality-root`），`CURATED` 是上面
`build-curated --dagger` 的输出，`QUALITY` 是对它跑 `quality` 的输出。批次里没有可导出的接管时
整条命令报错并列出每个 episode 被排除的原因，不会产出空数据集。`--dataset-name` 是这份导出的名字
（本地 LeRobot 的 `local/<名字>-<split>`，`validate-lerobot` 从导出摘要读回）。发布沿用下面的 `publish-hf`，`--repo-id` 用真机 DAgger 的目标仓库（`config/ui.toml` 里
`kind = "dagger"` 的那一个）；导出类型与 HF 目标类型的配对由控制台核对。

Production mode only reads:

```text
Curated metadata/trajectory/media
+ D2 cleaning_report.json (captured RAW source-kind marker)
+ quality_report.json
+ quality_mask.npy
```

It never discovers annotation or verification roots. Export eligibility is D2 valid, D3 accepted
with at least one clean row, non-empty collection instruction, and a non-synthetic RAW source-kind
marker. `hardware_execution` and expert/source status fields are diagnostic provenance, not
substitutes for physical transition evidence or separate approval gates.

Every maximal True run inside one D2 segment becomes one LeRobot episode. No minimum run
length is configured. `source_end_index` is exclusive. Split assignment hashes
`source_episode_id`; derived runs cannot leak across train/val.

The stored contract is exactly:

```text
observation.images.head   video
observation.images.wrist  video
observation.state         float32 [17]
action                    float32 [17]
task                      exact collection instruction
```

The exporter writes `export_summary.json`, `export_provenance.jsonl` and independent
`export_validation.json` beside split roots. It also writes the relevant rows to each
`train|val/meta/source_provenance.jsonl`, so source provenance is included in the Hub
canonical payload without becoming a model feature. A repeat skips only when source
fingerprint, runtime identity and independent reload all match.
The mainline additionally carries `expert_training_status` from Curated into every
source/run provenance row. Its value, including `REVIEW_REQUIRED`, does not affect publication.

```bash
uv run --no-sync vla-data validate-lerobot \
  --output-root EXPORT \
  --lerobot-python /data/projects/vla_ws/openpi/.venv/bin/python
```

### HF publication (private or public)

The dataset repo must already exist; private and public repositories are supported.
The publishing account needs read/write access. Visibility is recorded, never changed
by the publisher. Authentication stays outside this
repository (`hf auth login`, `hf auth whoami`); no token is persisted.

```bash
uv run --no-sync vla-data publish-hf \
  --dataset-root EXPORT/train \
  --repo-id OWNER/DATASET \
  --hf-python /data/projects/vla_ws/openpi/.venv/bin/python \
  --lerobot-python /data/projects/vla_ws/openpi/.venv/bin/python \
  --dry-run
```

`publish-hf` is cumulative: its normal baseline is the **current valid remote HEAD**. It
fresh-downloads and validates that pinned revision, without walking backward to
older commits or automatically recovering historical/test episodes. The initial valid
baseline of `PPPPPilot/VLADexData` is
`2347702eed03bb3b4a54c1f4598c47c98e804e45` (4 episodes, 1055 frames).
The parent `b786109f06c985069c57118f5a815eedef684a2e` is legacy test history,
not part of this cumulative dataset. Historical recovery requires a separate explicit
maintenance/debug operation; these SHAs are documentation, not publisher constants.

From the valid HEAD, the command deduplicates exact source-run identities, then rebuilds
the complete LeRobot dataset by
logical episode with the official writer. Two standalone exports may both contain `chunk-000`;
their files are never directly overlaid. The same task string may occur in many separate
episodes. For example, 4 existing episodes plus 2 new ones become 6, while rerunning
the already-published 003–006 batch appends zero. Dry-run reports `BASELINE`, `INCOMING`,
`DUPLICATES`, `TO_APPEND`, and
`MERGED_TOTAL`. An exact rerun returns `NO_NEW_EPISODES`, including with `--force`.
No expert-status approval is required. Public repos, unknown files, missing baseline
provenance, 32D vectors, and missing tasks/videos fail closed. Remove `--dry-run` only
after inspecting the plan and authorizing the network mutation. A real upload is one
parent-SHA-guarded commit of the fully validated rebuilt dataset, followed by pinned fresh
download, SHA-256 comparison, and official LeRobot reload. The verifier's `--revision SHA`
mode never merges or uploads; to compare bytes independently, give it a retained **merged**
dataset root and an empty `--cache-dir`, not the standalone incoming root. The current
publisher automatically checks the pinned upload but does not retain or print its temporary
merged staging root; this independent command is conditional on separately having an exact
local copy. `--force` never
duplicates source runs or deletes unknown remote files.

## Task field naming

Curated v1 keeps its stable persisted `language_instruction`. Mainline export calls the exact
same bytes-as-text value `task_instruction`, stores its exact UTF-8 SHA-256 in provenance, and
writes it as LeRobot `task`. This is not D4/D5 `final_instruction`.

## Optional semantic tools and downstream compatibility

These tools remain supported for research and diagnostics, but none is needed for direct
export or HF publication. OpenPI training/normalization, 17→32 padding and robot deployment
are downstream, not CLI stages here. `scripts/smoke_openpi_lerobot.py` is optional
downstream compatibility evidence and not a publication gate.

| Command | Optional role |
| --- | --- |
| `vla-data annotate` | D4 hierarchical semantic analysis |
| `vla-data verify-annotations` | D5 confidence/human-review policy |
| `vla-data review-annotation` | Human correction/rejection |
| `vla-data build-manifest` | Legacy semantic training manifest |
| `vla-data export-lerobot --manifest-root ...` | Legacy manifest-authorized export |
| `vla-data render-rgb-review` | Read-only visual diagnostic |
| `vla-data probe-provider` | Provider handshake without inference |

Example annotation run:

```bash
uv run --no-sync vla-data annotate \
  --curated-root CURATED \
  --quality-root QUALITY \
  --output-root ANNOTATION \
  --episode episode_000000 \
  --provider standard-glm \
  --prompt-version v3.3
```

Provider credentials and model calls are required unless `--dry-run` is used. Optional
annotation output may coexist with production inputs; direct export ignores it and its
fingerprint does not change.

LIBERO tooling under `src/vla_data/benchmark/` validates semantic behavior only. It is not
RM65B+SG100 production training data.

## Exit codes and help

```text
0  command completed with no episode/validation failures
1  one or more episode/validation failures
2  global configuration, input, safety or dependency error
```

The parser is the source of truth:

```bash
uv run --no-sync vla-data --help
uv run --no-sync vla-data export-lerobot --help
uv run --no-sync vla-data publish-hf --help
```
