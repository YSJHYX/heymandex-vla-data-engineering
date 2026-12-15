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

当前没有生产 hand-only 训练 loader/loss 接入。记录的策略臂和固定预设不能变成专家标签，不得通过补一个 action 列或硬改就绪标记启用训练。未来需单独验收真正的 mask-aware loader/loss、两仓输入/仲裁版本和三项目的数据契约，再讨论训练可用导出。

本修改没有放开真实 runner。SG100 SDK-user/canonical 映射、G7 稳定校准、真实反馈、碰撞与安全联锁仍需另行获准的现场验收。没有推送、部署或发布任何数据。
