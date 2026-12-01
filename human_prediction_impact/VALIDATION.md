# 工具验证记录

## 历史 preflight 复核与显式跳过入口（2026-11-30）

只读检查 `results/sine_300_14d94173b4b19a69` 中7个已完成的 preflight attempt；未修改历史产物或完成标记，未启动新仿真。

|条件|方法|完成20s|平均位置RMSE (m)|solver / ARJ fallback|
|---|---|---:|---:|---|
|D=0、τ=0、N=30|reactive|4/4|0.048177|0 / 不适用|
|D=0、τ=0、N=30|measured velocity|4/4|0.039859|0 / 不适用|
|D=0、τ=0、N=30|ARJ|4/4|0.039972|0 / 0|
|D=0、τ=0、N=30|Oracle sine|4/4|0.039902|0 / 不适用|
|D=30、τ=0、N=30|ARJ|4/4|0.059250|0 / 0|
|D=0、τ=500ms、N=30|ARJ|4/4|0.047227|0 / 0|
|D=0、τ=0、N=5|ARJ|4/4|0.213858|0 / 0|

复核内容和结果：

- 7份 `complete.json` 的 identity 和全部产物 SHA-256 校验通过；7份 HDF5 均标记完成。每份4个首个 episode 均为1200步，且仅有一次终止转移，终止球位置与原始轨迹一致。
- 控制步数值数组及初始/终止观测未发现 NaN/Inf；所有 solver 状态为0，solver/ARJ fallback及ARJ协方差修复次数均为0。初始元数据中的 `position_gain`、`attitude_gain` 为 NaN，这是 robustness manager 在 velocity 接口下对未使用增益保留的占位值，其余初始数值均有限。
- 正弦 A/T 参数覆盖四角点 `[0.1,0.1,0.2,0.2] m/s`、`[4,6,4,6] s`；公共条件四方法初值、目标及扰动参数逐元素配对一致。
- 重新从原始数据计算各 episode 指标，与已保存离线指标一致；MAE/RMSE/最大误差与在线计算的最大差约 `2.66e-7 m`。
- 日志中的预览重建最大误差均为0；重新计算的 Oracle 命令预览在各提前量上的最大 RMSE 为 `6.46e-9 m/s`。实际人速度相对命令的平均跟踪 RMSE 约为 `2.42e-5–2.46e-5 m/s`。
- 未发现 Python traceback、malloc abort 或 Fatal Python error 日志。延时状态预测误差已保存且有限；预测不要求与实际运动逐点相等。

结论：已覆盖的小规模控制、预览、日志与指标计算链路可作为继续正式实验的依据；短 horizon 的跟踪性能较差属于实验结果，不能单凭它判为实现错误。这28个episode不代表300环境、完整扫描或新退出机制已通过验证。历史 `runtime.json/summary.json` 中的 benchmark 分类仍有旧错误：实际目标ID为3（constant），却统计到sine；原始数据、逐episode误差不因此失效，分类修复已在当前CPU回归中覆盖，不改写旧文件。

本次复核开始时，与该 study 保存的源文件指纹相比，差异仅为 `process_supervisor.py`（新增）、`runtime.py`（collector分类）及 `scripts/run_study.py`（退出管理），控制器、ARJ、预测器、环境与物理资产指纹一致。之后新增的 `--skip-preflight` 只影响调度选择和报告说明。该选项显式跳过仿真预检，不声称复用旧版本验证结论；manifest和报告均记录选择，其他运行检查继续执行。

新增选项及相关回归检查：**47 passed**（6.67 s），覆盖默认/跳过两种CLI、运行依赖检查仍执行、跳过时完整保留64次正式任务、预检状态不冒充完成、下次去掉参数恢复预检、报告披露，以及既有退出清理与数据测试。两种模式的入口 dry-run 均通过，study身份一致，不创建结果目录；shell语法、Python编译及diff空白检查通过。

## 退出管理与 collector 分类修复（2026-11-30）

本轮修复仅运行 CPU 测试与静态检查，未启动 Isaac、300 环境实验或“7 次小任务后切换到 300 环境”的启动顺序测试。既有实验与诊断数据未修改。以下结果不证明历史 native heap 错误由资源回收冲突导致。

- `human_prediction_impact/tests` 加 `tests/test_unified_tracking_evaluator.py`：**42 passed**，5.75 s。
- 使用真实的短时 CPU 子进程验证：正常退出；主进程退出后遗留子进程（退出码 0/7）；SIGTERM 清理与 SIGKILL 升级；保存 runtime.json 后关闭超时；活动任务不受关闭时限影响；Ctrl-C/SIGTERM/磁盘异常时清理；其他进程不受影响；无法清理时拒绝继续；重复中断延迟处理。
- 冷却间隔测试采用缩短的测试参数，并断言生产默认值为 5 s。
- 假环境验证四种方法均将恒定目标正确归入 constant；额外验证混合目标类型，以及 autoreset 改写底层类型 buffer 后首个 episode 分类不受影响。在线/离线误差一致性、原始数据及原有调度回归测试继续通过。
- 入口 `bash -n`、修改 Python 文件编译、`git diff --check`：通过。
- 一键入口 `--dry-run`：64 次正式评估、19,200 个 episode；不启动仿真、不创建新结果目录。代码修改会生成新的 study 指纹，保留旧 study。

复现命令：

```bash
CUDA_VISIBLE_DEVICES='' MPLCONFIGDIR=/tmp/hpi-mpl-tests \
/home/wenminggong/anaconda3/envs/isaac-sim/bin/python -m pytest -q \
  human_prediction_impact/tests tests/test_unified_tracking_evaluator.py
```

真实 Isaac 关闭及驱动资源释放仍需后续运行验证。每次实际启动任务的退出处理记录在 `process_cleanup.json`。

## 初始实现验证（2026-11-28，历史记录）

本次仅执行静态检查、CPU单元测试、假环境与合成数据测试。**未启动 Isaac AppLauncher、未执行仿真预检、未运行正式实验。** `results/` 未创建，本文不是实验结果报告。

## 检查结果

- 新增工具测试：**22 passed**。
- 工具及相关回归检查：**183 passed、2 skipped**。两项跳过是 CUDA 设备测试；本次显式使用 `CUDA_VISIBLE_DEVICES=''`。
- `bash -n human_prediction_impact/run_all.sh`：通过。
- 新模块及两处通用入口改动的 Python 编译检查：通过。
- `git diff --check`：通过。
- 一键入口 `--dry-run`：通过，正确列出64次正式评估、每次300个首个episode、总计19,200个episode；不启动仿真、不写结果。

测试覆盖任务去重和顺序、名义参数与环境采样范围隔离、真实配置字段、真实sine模型四角点与预览、ARJ的零/小λ重建、首个episode截止、终止前状态快照、HDF5无损往返、延时末端与最后物理边界、在线/离线指标一致、历史NPZ读取、报告生成、原始数据校验、损坏检测、中断重试、已完成任务跳过、磁盘保留空间和进程锁。

完整相关CPU检查命令（在仓库根目录）：

```bash
CUDA_VISIBLE_DEVICES='' \
MPLCONFIGDIR=/tmp/hpi-mpl-tests \
LD_LIBRARY_PATH="/home/wenminggong/projects/human_robot_collaborative_transportation/acados/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
/home/wenminggong/anaconda3/envs/isaac-sim/bin/python -m pytest -q \
  human_prediction_impact/tests \
  tests/test_acados_human_motion.py \
  tests/test_human_motion_preview.py \
  tests/test_human_motion_estimator.py \
  tests/test_human_prediction_analysis.py \
  tests/test_sine_human_behavior.py \
  tests/test_human_behavior_integration.py \
  tests/test_model_state_predictor.py \
  tests/test_unified_tracking_evaluator.py
```

初次回归命令未包含 acados 的动态库路径，两个 CasADi/acados 构建测试因找不到 `libhpipm.so` 失败；补齐路径后上述检查通过。一键入口已为仿真子进程自动补充该路径，无需使用者另设。

## 尚待实际运行验证

真实 Isaac / CUDA 生命周期、300环境的资源占用、完整20s数据体积、运行时间和闭环性能均未在本次执行。工具中的2–2.5GiB及12–14小时仍为估算。由使用者执行 `bash human_prediction_impact/run_all.sh` 后，入口自动运行小规模预检和首批校准；遇到完整性或空间问题会停止并保留数据。
