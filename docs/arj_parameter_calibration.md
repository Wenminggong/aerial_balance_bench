# ARJ 仿真参数校准（2026-11-30）

本次针对 60 Hz、低噪声关节速度测量，调整六维联合 UKF 的 Q/R/P0。
物理参数、状态方程、测量方程、NMPC 代价和约束均不变；不增加裁剪或异常门控。
校准结果来自固定观测序列的 CPU 回放，**尚未验证新参数下的 Isaac 闭环性能**。

## 当前推荐值

Q、P0 顺序为 `[pb,vb,theta,vh,ah,jh]`，R 顺序为 `[pb,vb,theta,omega,vh]`。
各数值是对应变量单位的平方，即方差。Q 是每次更新的离散协方差，不自动乘以 dt。

```yaml
human_motion:
  enabled: true
  method: augment_random_jerk
  arj:
    lambda_j: 1.0
    alpha: 0.001
    beta: 2.0
    kappa: 0.0
    process_covariance_diag: [1.0e-5, 1.0e-3, 1.0e-5, 1.0e-8, 1.0e-6, 1.0e-2]
    measurement_covariance_diag: [1.0e-6, 1.0e-4, 1.0e-6, 1.0e-2, 1.0e-6]
    initial_covariance_diag: [1.0e-5, 1.0e-3, 1.0e-5, 1.0e-6, 1.0e-1, 1.0e-1]
```

此值已写入 `AugmentRandomJerkCfg` 默认值和 `acados_nmpc_human_arj_eval.yaml`。
human_prediction_impact 的生成配置经现有 policy 解析自动采用相同默认值，完整值继续
保存到 resolved metadata；没有新增滤波器实现或参数解析路径。显式提供的 Q/R/P0
仍优先于默认值。代码指纹改变后，一键入口创建新 study，保留历史结果。

|参数|旧值|新值|理由|
|---|---:|---:|---|
|R(vh)|1e-2|1e-6|标准差由 0.1 降至 0.001 m/s，符合当前精确关节速度输入；这是保守的仿真有效噪声尺度，不是实物传感器标定结果|
|R(omega)|1e-3|1e-2|允许几何模型与角速度观测不一致，减少失配通过联合更新污染人状态；该项包含模型误差，不仅是角速度传感器噪声|
|Q(vh)|1e-4|1e-8|减少用独立速度跳变解释测量变化，促使速度变化用于识别加速度|
|Q(ah)|1e-3|1e-6|减少加速度随机游走对 jerk 估计的替代，让平滑速度曲率进入 jerk 状态|
|P0(vh)|1e-2|1e-6|首帧直接以实测速度初始化，因此初始速度不确定性与 R(vh) 一致|

Q(jh)=1e-2 保留，以容纳 jerk 过程模型误差；P0(ah)=P0(jh)=0.1 保留，因为首帧
并未测得这两个导数。球/梁的 Q/R/P0、lambda_j 和 UKF 权重保留。当前参数不是对
所有噪声水平、频率或人行为的通用最优值。

## 诊断依据

原配置在 nominal delay=18 的运行中出现大幅错误的当前 v/a/j，随后外推放大误差。
角速度观测依赖 `omega=c(theta)*(vh-vrz)`；当该关系不符合实际梁/绳运动时，联合
滤波会把模型残差部分解释成人的动作。直接人速度测量原先被赋予过大的方差。
碰撞可影响联合估计，但历史日志中显著偏离先于疑似撞边，且削弱球位置/速度观测
权重几乎不改变估计；削弱角速度观测或提高直接人速度权重则显著改善。

只减小 R(vh) 可抑制当前速度异常，但仍保留明显的导数估计滞后。降低 Q(vh)、Q(ah)
进一步改善未来速度预测。本次没有通过改变球质量、绳长等已知物理量来拟合这些残差。
固定 R 无法识别所有可能的模型失效；碰撞处理、几何有效性门控仍是独立的后续工作。

## 参数选择和留出验证

来源为 `sine_300_8923fe5c4538382b` 的原始 HDF5，seed=666：

- 选择集：d0 和 d18 的旧 ARJ 轨迹，各取偶数编号的 150 个环境。d0 有 1200 行，
  d18 partial 有 697 行，不把 partial 当作完整评估结果。
- 比较 18 组配置（包含旧配置）；候选变化及全部结果保存在 `search.json`。
  在无数值 fallback、当前速度最大误差小于 0.02 m/s 的候选中，最小化两个日志上
  0.3/0.5/0.8/1.0 s 预测 RMSE 的算术平均。所选值为有限候选集内的结果。
- 冻结候选后，使用奇数编号的各 150 个环境验证；它们未参与选择，但仍来自同一个
  seed 和同一运行，不能当作独立闭环实验。
- 额外在 d18 measured/reactive 的全部 300 环境轨迹上回放，以检查不同系统运动的
  影响。这些轨迹的人参数与原 study 配对，不是新增独立随机样本。
- 对留出环境再向当前人速度输入添加标准差 0.001 m/s 的独立高斯噪声，seed=20261130。
  评估仍相对未加噪的实测速度。该噪声测试不参与参数选择。

估计器只读取当时及过去的观测。所有未来误差相对日志中**随后实测的人速度**计算，
只纳入同 episode 且未来边界仍在有效记录中的配对，不使用 partial 结束后的解析
命令延拓。所有 RMSE 包含启动阶段，首帧 a=j=0 的因果初始化仍保留。因此下面数值
与此前采用正弦命令延拓的诊断统计口径不同。

|固定输入验证轨迹|旧当前速度 RMSE|新当前速度 RMSE|旧 0.3 s RMSE|新 0.3 s RMSE|旧 0.8 s RMSE|新 0.8 s RMSE|
|---|---:|---:|---:|---:|---:|---:|
|d0 ARJ，留出150环境|0.001510|0.0000386|0.01785|0.00351|0.07643|0.03047|
|d18 ARJ，留出150环境|0.021321|0.0000400|0.05264|0.00387|0.12726|0.03135|
|d18 measured，300环境|0.001541|0.0000386|0.01785|0.00351|0.07633|0.03043|
|d18 reactive，300环境|0.002375|0.0000386|0.01863|0.00351|0.07734|0.03039|
|d18 ARJ 留出环境，加 1 mm/s 噪声|0.021321|0.0006263|0.05264|0.00840|0.12726|0.04474|

单位均为 m/s。d18 留出环境当前速度最大误差由 0.79298 降至 0.0001739 m/s；
新估计的最大 |a|=0.2970 m/s²、|j|=0.3946 m/s³。六组验证中均未出现数值 fallback
或协方差修复。加噪后最大当前速度误差为 0.002994 m/s。1.0 s 预测误差仍大于
0.3 s，ARJ 条件均值并不等于准确正弦预测。

降低 R 并非直接套用正弦真值：滤波器没有收到 A/T/phase，生成预测时也没有收到未来
动作；这些行为参数只用于原仿真。单一 sine 范围上的离线校准仍有适用范围限制，
不据此宣称 cooperative/random-walk、实物传感器或新的延时/响应条件已经验证。

## 产物和复现

校准脚本、输入 SHA256、候选配置、冻结选择和验证结果保存在：

`human_prediction_impact/results/arj_calibration_20261130/`

```bash
# 仅读取已存在的历史日志，执行 CPU 离线回放；不启动 Isaac。
OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/hpi-matplotlib \
  /home/wenminggong/anaconda3/envs/isaac-sim/bin/python \
  human_prediction_impact/results/arj_calibration_20261130/calibrate.py
OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/hpi-matplotlib \
  /home/wenminggong/anaconda3/envs/isaac-sim/bin/python \
  human_prediction_impact/results/arj_calibration_20261130/validate.py
```

回放旧参数从原日志 metadata 读取，不依赖已修改的 dataclass 默认值。脚本会重写
本校准目录的分析 JSON，原始 HDF5 只读。新单元测试还包含多周期/相位、几何失配、
球冲击观测和独立速度测量噪声，检查估计误差、预览收益和数值稳定性。

本次相关测试结果为 **137 passed、1 skipped**（CUDA 设备验证因不可用跳过），覆盖
估计器、预览、acados policy、延时预测器及 human_prediction_impact 工具。静态编译、
`git diff --check` 和入口 `--dry-run` 均通过；dry-run 未创建 study 或启动仿真。

正式入口仍为 `bash human_prediction_impact/run_all.sh`。本次未执行该入口的仿真
流程；新参数宜先通过其默认预检，再进行正式比较。控制器和 evaluator 没有更改。

## 恢复旧参数

需要复现此前设置时，可在运行 YAML 的 `policy_overrides.human_motion.arj` 下显式
设置以下三项；lambda_j=1、alpha=0.001、beta=2、kappa=0 本次均未改变：

```yaml
process_covariance_diag: [1.0e-5, 1.0e-3, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2]
measurement_covariance_diag: [1.0e-6, 1.0e-4, 1.0e-6, 1.0e-3, 1.0e-2]
initial_covariance_diag: [1.0e-5, 1.0e-3, 1.0e-5, 1.0e-2, 1.0e-1, 1.0e-1]
```
