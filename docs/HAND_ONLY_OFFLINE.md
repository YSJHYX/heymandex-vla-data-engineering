# G7 hand-only 离线检查契约

本修改位于独立工作树 data-g7-offline，基于 3881cc8。它合法支持 curated expert_action_mask 与 hand_mode_generation，保留旧 clean_demo 的标准导出行为。没有安装依赖、上传 HF、训练或连接任何设备。

## 输入与来源

hand_only_v1 必须显式声明 episode_source=online_takeover、input_source=glove、episode_tags 包含 dagger。每个 transition 有 bool[M,17] 专家掩码和非负整数 mode generation。臂前六维不可为专家标签，不含手部专家标签的行拒绝；generation 变化必须切 segment。现有 AVP RAW→curated 已排除模式过渡、固定预设、等待和收尾标签。

上一阶段合成产物若尚无 input_source 与 episode_tags，只能提供原录制 capture manifest，严格核对 G7、online_takeover、simulation=true 和 training_ready=false，才能在检查计划中将已知 G7 来源规范为 glove/dagger。原文件、数值、训练就绪和硬件执行标记均不改写。未知或 AVP 来源不能转换成在线手套来源。

现有无掩码 D2 RAW 重建器拒绝含新契约的 RAW，避免静默丢弃标签掩码。此链使用已验证的 AVP mask-preserving curator 输出。普通旧 RAW/clean_demo 不受影响。

## 独立检查产物

入口为 python -m vla_data.export.hand_only_offline。只接受显式合成、hardware_execution=false、training_ready=false 的 hand_only_v1。标准 export-lerobot 与官方 writer 拒绝将 hand-only 数据写成普通 action 标签。

独立检查产物包含下面的文件。

- dataset/ 是官方 LeRobot v2.1 创建和读回的数据集，记录 observation.state、recorded_action 和两路 RGB image。
- expert_labels.npz 保留逐步 expert_action_mask、hand_mode_generation、source_curated_index、lerobot_episode_index。
- offline_manifest.json 保留来源、最终 episode 索引、段范围、源 trajectory/metadata/capture manifest 哈希，固定 simulation=true、training_ready=false、publication_allowed=false。
- dataset/meta/source_provenance.jsonl 按最终 episode 索引保留 dagger、online_takeover、glove、段范围及 sidecar 引用。
- readback.json 保存官方库读回与边界检查证据。

这里明确使用独立的 recorded_action 检查特征。旧标准行格式保持原样。检查产物没有 action 特征，默认旧 loader 的 action 取值失败，本地发布 validator 也拒绝它。没有把 hand-only 数据交给旧的全 17D 标签路径。

observation.state 与 recorded_action 的手部 11 维都以 SG100 SDK-user 弧度保存，即检查点 backend 与策略手部状态代理的域，也是标准 exporter 写出的训练域。hand_only_v1 只由保留掩码的 AVP curator 产出，其手部状态是 canonical；转换在此处一次完成，规则与标准 exporter 相同（index_j1、middle_j1、little_j1 取反）。curated 的 state_representation 对 online_takeover 写的是 REAL_MEASURED_HARDWARE_JOINT_FEEDBACK，与内容不一致，因此不拿它判断观测域。计划（schema hand_only_offline_v2）记录 observation_domain、action_domain 及其来源域，来源动作域取自 curated 的 action_hand_domain；capture manifest 若声明 state_hand_domain 只能是 canonical_rad。source_provenance.jsonl 带同样的域字段，readback.json 的 domain_sample 给出首帧转换前后的手部数值。

读取器逐步核对实际 LeRobot episode_index、原始源索引、17D 观察与记录动作、布尔掩码、mode generation，以及每个 episode 的来源。窗口只能位于同一 episode 与 generation 内。修改来源文件、就绪标记或 sidecar 索引会拒绝读取。产物仍引用源哈希和本地源路径用于独立数值验收，需要保留源测试产物。

## 复测

使用现有本机环境，测试不访问网络，也不启动 GPU 训练。本树不保留新增的测试文件；hand-only 的检查在树外的 /data/projects/g7_dagger_scratch/tests。

```bash
VLA_LEROBOT_PYTHON=/data/projects/biyivla_pi05/openpi/.venv/bin/python PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src /home/heymandex2025/heymandex-vla-data-engineering/.venv/bin/python -m pytest -q -rs tests/contracts tests/io tests/validation tests/export tests/publish tests/test_cli.py
/data/projects/g7_dagger_scratch/run_tests.sh data   # 树外的 tests/test_hand_only_offline.py 加 tests/cleaning，借用本树 conftest 的夹具
```

联合验收在 pi05-g7-web 工作树设置 G7_DATA_ENGINEERING_ROOT 为本隔离树、G7_LEROBOT_PYTHON 为上述已有 LeRobot 环境，运行树外的 /data/projects/g7_dagger_scratch/tests/test_dagger_web.py 中的 test_http_ipc_production_loop_modes_and_same_recording（/data/projects/g7_dagger_scratch/run_tests.sh web）。它调用真实 HTTP/IPC 和生产循环 mock，生成 RAW/curated 后调用此独立入口，再核对官方 LeRobot 读回。

## 发布与训练边界

检查产物（`recorded_action` 布局、`training_ready=false`、`publication_allowed=false`）仍然不能进训练。记录的策略臂和固定预设不能变成专家标签，不得通过补一个 action 列或硬改就绪标记启用训练。真机 DAgger 数据进训练走的是下面“真机 DAgger 批次”一节发布的独立数据集，由 pi05-g7-web 的掩码 loader 读取（只做过本地 CPU 验证，见该仓 `scripts/biyi/MASK_ACCEPTANCE_STATUS.md`）。

本修改没有放开真实 runner。SG100 SDK-user/canonical 映射、G7 稳定校准、真实反馈、碰撞与安全联锁仍需另行获准的现场验收。没有推送、部署或发布任何数据。

## 真机 DAgger 批次：UI 闸门到 HF

真机 DAgger 数据是推理过程中手臂执行策略指令、手部由 G7 手套接管的片段，由 live runner 归档成 RAW v4（`hand_only_v1`，见 pi05-g7-web 的 `scripts/biyi_real/dagger_raw.py`）。它不是合成数据，也不是完整示教。链路如下，入口是 UI 数据源处的“本批次是真机 DAgger 数据”：

1. **清洗**：`build_curated_dataset(..., dagger=True, avp_python=..., avp_root=...)` 把每个 `hand_only_v1` RAW 交给 AVP 的掩码保留 curator（`sg100_teleop.data_collection.build_curated_episode`，在 `avp_python` 的子进程里逐条运行），再用本仓的 Curated v1 校验器核对结果（`input_source=glove`、`episode_tags` 含 `dagger`、`training_ready=false`、bool[M,17] 掩码只标手部）。未声明时 D2 重建器照旧拒收，原因码 `HAND_ONLY_REQUIRES_DAGGER_BATCH`；声明的批次里出现非 hand-only RAW 则以 `DAGGER_BATCH_REQUIRES_HAND_ONLY` 记为失败。CLI 为 `vla-data build-curated --dagger --avp-python ... --avp-root ...`。
2. **D3**：`quality_dataset` 照常检查。上游 2026-12-09 加的 300 帧演示长度门槛按 episode 契约生效：`hand_only_v1` 是一次纠正，长度取决于故障持续多久，所以不设该门槛（`minimum_episode_frames`，报告的 `config.min_episode_frames` 记录实际使用的值）；其余时间、运动、画面检查一项不少，短于 300 帧的普通示教仍被拒绝。**这一豁免是待确认的决定**，如需对 DAgger 同样执行长度门槛，只需让 `minimum_episode_frames` 对 `hand_only_v1` 返回 `MIN_EPISODE_FRAMES`。
3. **导出**：`export_lerobot(..., dagger=True)`（CLI `export-lerobot --dagger`）只收 hand-only episode，D3 掩码 ∩ curated 段落 = 一个 LeRobot episode。特征在 `observation.state`、`action`、两路视频之外多一个 `expert_action_mask`（bool[17]）。手部状态按 SDK-user 弧度写出（AVP curator 保存的是 canonical，写入时 index_j1、middle_j1、little_j1 取反一次，与动作的现有规则相同；provenance 记 `state_hand_domain`）。`export_summary.json` 的 `kind` 为 `dagger`；provenance 行带 `label_contract`、`input_source`、`episode_source`。普通导出的 plan 字节不变，hand-only episode 仍以 `HAND_ONLY_REQUIRES_OFFLINE_MASKED_ARTIFACT` 排除。
4. **验证**：`validate_lerobot_export` 从导出记录重建带 `dagger` 的计划，官方回读逐帧核对掩码与源一致（掩码或状态被改动都会失败）。
5. **发布**：发布器把逐帧掩码随 `observation.state`、`action` 一起经官方 writer 重建与增量合并（首次发布、追加批次两条路径都保留并核对掩码），远端验收也比较掩码。`validate_dataset_root` 要求带掩码特征的数据集每一行 provenance 都是 `hand_only_v1`，反之亦然。合成来源（`SYNTHETIC`）照旧被发布器拒绝。HF 目标由 `config/ui.toml` 的 `kind` 区分：真机 DAgger 只去 `PPPPPilot/BiyiDAgger`。

复测：`/data/projects/g7_dagger_scratch/run_tests.sh data`（树外的 `test_dagger_pipeline.py`、`test_dagger_ui.py`、`test_dagger_ui_live.py`、`frontend_dagger_test.cjs`，输入为 `make_dagger_fixture.py` 生成的合成替身批次，不触网、不上传）。

## 第二轮（2026-12-16/17）：RAW 身份、替身隔离与配对字段

- **RAW 身份的范围**：AVP curator 读取时核对 RAW episode 的身份——数组、媒体、元数据各自的内容摘要。live 接管归档的 RAW 在录制完成时已写下这份身份，curator 逐项比对，任何一项变了就拒绝，原因码 `RAW_CHANGED_AFTER_RECORDING`，不会把录制之后被改动的数据清洗进批次。普通 AVP 录制的 RAW 没有这份身份，curator 以第一次读取为准（`cleaning_report.json` 的 `raw_identity.stage = first_read`），之后的处理与之前相同。身份是进程自己的报告，不是外部签名。
- **替身隔离**：测试替身（合成批次、合成 RAW）带 `synthetic_stand_in` 标记，标记随 Curated metadata、报告和导出 provenance 一路带下去。导出、发布器、合并和训练侧的 loader/冻结快照都拒绝带标记的来源；生产代码没有放行替身的开关。真机 DAgger 批次的发布闸门对替身同样关闭，解除闸门需要单独指示。
- **导出写出的配对字段**：真机 DAgger 导出的 provenance 行带 `joint_order`（17 个关节的物理顺序）和 `published_hand_domain`（写出后的手部值域），基础数据集与接管数据集在训练侧按记录逐项配对。在这两个字段加入之前导出的 DAgger 数据必须重新导出，否则 preflight 报 unverified 并拒绝；基础数据集（正常数据）一侧自 2026-12-17 起**按用户决定永久豁免**：没有记录这两项的现有第一轮数据集可以直接混训，不需要补全，训练侧只把它报告为 `exempt`；接管数据集一侧照旧严格。
- **D3 长度门槛**：`hand_only_v1` 不设 300 帧演示长度门槛这一豁免仍是待确认的决定；普通示教照旧执行门槛。
- **兼容性**：普通示教的清洗、D3、导出与导出计划字节不变（树内 853 项测试在基线与本树上结果相同）；普通 AVP 数采（手、臂、Mode 5、数字键、录制起止、RAW 字段、curator）在基线与修改后的树上输出相同。

## 推送前最后一轮（2026-12-17）：接管的结束方式与正式数据准入

- **保存完整 ≠ 可以训练**：live 接管按“会话确认 + backend 对本次 Mode 2 请求的回执”结束时（部署没有可用的实测手部姿态——今天的生产就是这样），录制算完整并在本地保存为 RAW episode，记录里如实写明：`complete = true`、`finish_basis = session_confirmation_and_backend_acknowledgement`、`physical_confirmation = unavailable`；模式来源是否可信（`takeover_mode_source_trusted`）与结束姿态是两个独立状态，各记各的。RAW 数组里的 `takeover_finish_basis` / `takeover_physical_confirmation` / `takeover_mode_source_trusted` 与媒体旁 `metadata.json` 的 `finish`、`grasp_mode_source` 是同一件事的两份记录，并且都在 RAW 内容身份的摘要之内。
- **curator**（AVP `build_curated_episode.py` 的 `hand_only_v1` 分支）：把结束方式带进 curated metadata（`takeover_finish`）与 `takeover_grasp_mode_source`，并把数组和 sidecar 对不上的 RAW 判为 `RAW_CHANGED_AFTER_RECORDING`；结束不是实测确认的接管照常清洗、保留，`training_blockers` 里记 `FINISH_NOT_CONFIRMED_BY_MEASUREMENT`。
- **导出**（`export/plan.py`）：只导出 `finish_basis = measured_posture` 且实测确认了 Mode 2 的接管；其余按名字排除，原因 `FINISH_NOT_CONFIRMED_BY_MEASUREMENT`。curator 带过来的结束方式还要与 RAW 数组本身再对一遍：curated 的 `training_ready`、`measured`、结束字段，或 RAW 的数组、sidecar、清洗报告里任何一处被单独改成“已实测”，都打不开（`CURATED_FINISH_DISAGREES_WITH_RAW` 或 `RAW_CHANGED_AFTER_CLEANING`）。RAW episode 已归档到别处时导出不再读它（与 RAW 身份的既有规则一致），改为核对 curator 写在清洗报告里的那一份：两份记录不一致，或报告仍把这次结束列为 `FINISH_NOT_CONFIRMED_BY_MEASUREMENT` 而 curated metadata 写“已实测”，拒绝（`CURATED_FINISH_DISAGREES_WITH_REPORT`）。RAW 不在盘上且两份记录被改写得一致时，导出分辨不出；导出行里的 RAW 身份仍指回归档的那一份 RAW，可据此追溯。导出的 provenance 行带 `finish_basis`、`finish_physical_confirmation`、`finish_physical_confirmation_state`；接管的 `source_run_key` 把 `finish_basis` 算在内，增量合并按同一个键识别来源，不会悄悄丢掉它。
- **发布与训练侧**：本地发布校验（`validate_dataset_root`）、训练侧的 provenance 检查与 `freeze-dagger` 读同一份来源契约（三仓各一份、逐字节相同）：行里必须写 `finish_basis = measured_posture` 且 `finish_physical_confirmation = true`（契约 v4；2026-12-21 起为 v5，见下一节）。
- **范围**：这条规则只问接管数据的结束方式；普通示教（AVP 正常数采）的清洗、D3、导出不受影响。模拟数据与测试替身照旧被拒绝。当前阶段不为“仅回执结束的数据将来如何转为正式训练数据”制定政策，也没有放开；在真机上有经过验收的姿态来源之前，真机录到的接管都会落在“保存、可追溯、不导出”这一档（2026-12-21 起可由现场人员人工确认后导出，见下一节）。以上全部只在替身数据上验证（树外 `fixes_pre_push/tests/test_pp3_admission.py`）。

## 现场人员人工确认接管的结束方式（2026-12-21，用户决定）

上一节把“仅回执结束的接管能否成为训练数据”留作未定。用户于 2026-12-21 决定：可以——由现场人员在数据工程 UI 里逐个确认后导出。来源契约升到 v5（三仓各一份、逐字节相同）。

- **导出**（`export/plan.py`，`confirmed_finish`）：`FINISH_NOT_CONFIRMED_BY_MEASUREMENT` 这一条排除只对“以 `session_confirmation_and_backend_acknowledgement` 结束、且被点名确认”的接管放开；被确认的接管照常过 RAW 身份与 `CURATED_FINISH_DISAGREES_WITH_RAW` 等检查，其它任何排除原因都不受影响。点名了批次里没有的 Episode（`CONFIRMED_FINISH_UNKNOWN_EPISODE`），或点名的不是以回执结束的接管（`CONFIRMED_FINISH_NOT_AN_ACKNOWLEDGED_END`），整个导出拒绝。未记录到完整结束（`finish_basis` 为空）的接管不能人工确认。
- **来源记录**：行里如实写结束方式——`finish_basis = session_confirmation_and_backend_acknowledgement`、`finish_physical_confirmation = null`——并写 `finish_confirmed_by = operator`；实测的样本写 `finish_confirmed_by = measurement`（v4 及之前导出的实测行可以不写）。接管的 `source_run_key` 仍只把 `finish_basis` 算在内。`export_summary.json` 的 `operator_confirmed_source_episodes` 是人工确认的来源 Episode 数；谁、何时、确认了哪些记在 UI 的任务记录里（`finish_confirmation`）。
- **发布与训练侧**：本地发布校验、训练侧的 provenance 检查与 `freeze-dagger` 读同一份来源契约 v5：实测的行必须写实测确认；回执结束的行必须写 `finish_confirmed_by = operator`，且不得写实测确认。
- **UI**：真机 DAgger 批次的导出卡片列出每个以“会话确认 + backend 回执”结束的接管，逐个勾选即确认；不勾选则照旧排除。CLI：`export-lerobot --dagger --confirm-finish <episode_id>`（每个 Episode 重复一次）。
- **同一轮的另一处改动**：数据源的“本批次是真机 DAgger 数据”在已清洗的批次上也能更改了（原来清洗后锁定）；更改后导出、验证与 HF 操作都要等按新声明重新清洗之后。
- 以上均为本地检查：没有上传 HF、没有真机数据、没有连接设备。
