# Random-walk 与 cooperative 手速的标准 ARJ 参数校准

在 60 Hz 的正延时测量轨迹上，调参大幅降低了原 sine 参数产生的外推误差。相对直接保持实测手速，cooperative 在多数提前量上获得小幅改善，random-walk 的中长期误差几乎与常值外推持平。固定 UKF 后验速度的消融说明，两类行为的主要收益来自当前速度估计，导数外推的额外贡献很小。

## 独立 seed 验证

每类人各 48 个独立于参数选择的首个 episode，每个 20 s。使用当前实验的恒定随机目标、名义延时 18 步（环境取 16–20 步）、τ=0、N=30。Measured 控制器驱动 Isaac 采集轨迹，随后生产版六维 UKF 从首帧开始因果回放。三种预测都用同一轨迹、同一预测起点和随后实测的关节手速评分。下表为 RMSE，单位 m/s。正值改善率表示调参后的 RMSE 更低。

| 行为与验证 seed | 提前量 | 实测速度常值 | 原 sine 参数 ARJ | 本次标准 ARJ | 相对常值改善率 |
|---|---:|---:|---:|---:|---:|
| random-walk，1907 | 0.10 s | 0.0101871 | 0.020237 | 0.0101906 | −0.034% |
| | 0.30 s | 0.0168706 | 0.075251 | 0.0168689 | +0.010% |
| | 0.50 s | 0.0208873 | 0.158079 | 0.0208831 | +0.020% |
| | 0.80 s | 0.0250360 | 0.322792 | 0.0250316 | +0.018% |
| | 1.00 s | 0.0271245 | 0.455129 | 0.0271187 | +0.021% |
| cooperative，2909 | 0.10 s | 0.0295544 | 0.071165 | 0.0285032 | +3.56% |
| | 0.30 s | 0.0353249 | 0.309700 | 0.0351929 | +0.37% |
| | 0.50 s | 0.0316354 | 0.591698 | 0.0307281 | +2.87% |
| | 0.80 s | 0.0277574 | 1.249897 | 0.0277347 | +0.08% |
| | 1.00 s | 0.0466241 | 1.757038 | 0.0458823 | +1.59% |

- **Random-walk** 在第 1–11 步（0.017–0.183 s）常值外推更准。第 12–60 步 ARJ 的点估计略优。第 18 步的配对差值（ARJ 减常值）95% 区间为 [−3.69, +0.32] µm/s，第 48 步为 [−6.24, −2.87] µm/s。后者的点估计只相差约 4.45 µm/s。
- **Cooperative** 在 60 个正提前量中有 54 个点估计占优，其中 50 个的逐点区间完全低于零。第 20–23、46–47 步常值的点估计更好。第 18 步差值区间为 [−0.190, −0.077] mm/s，第 48 步为 [−0.086, +0.046] mm/s。优势随提前量起伏。
- **导数外推消融** 对同一个已更新的 UKF，直接保持当前估计值 $\hat v_k$ 到未来。与完整 ARJ 相比，所有 1–60 步的 RMSE 差绝对值最大分别为 1.16×10⁻⁷ m/s（random-walk）和 6.2×10⁻¹¹ m/s（cooperative）。两种校准都把加速度、jerk 的过程方差压得很低。cooperative 的联合更新还利用梁角和角速度信息。此次数据支持滤波与测量融合的收益，尚不足以支持“ARJ 成功预见了未来动作变化”的解释。
- 在提前量 0 上，实测常值与评分真值使用同一测量，误差为零。所有留出回放的调优 ARJ 数值 fallback 与协方差修复次数为零。每个区间用 5000 次完整 episode 配对 bootstrap 得到，属于逐点区间。每种行为只有一个全新验证 seed，闭环控制性能和其他延时、响应时间仍需另行评估。

[两类人的误差差值曲线](../human_prediction_impact/results/arj_composite_calibration/heldout_rmse_difference.png) · [random-walk 各提前量与区间](../human_prediction_impact/results/arj_composite_calibration/rw_seed1907_holdout.csv) · [cooperative 各提前量与区间](../human_prediction_impact/results/arj_composite_calibration/coop_seed2909_holdout.csv)

## 参数选择与使用

每个行为独立筛选 1024 组速度子模型参数和 1024 组允许调整梁角与角速度权重的参数。两个近似模型仅用于缩小候选集。取平均误差比及最差提前量误差比靠前的候选，以完整非线性六维 Torch UKF 在所有校准 episode 上复评。评分提前量为 6、18、30、48、60 步，五个比值等权。优先选每个目标提前量都优于实测常值且无数值 fallback 的候选。最终逐步评分覆盖 0–60 步，包含起步瞬态与有效终止边界。

- random-walk 使用原 d18 Measured 轨迹的 150 个偶数编号环境校准。另核验奇数 150 环境、d0 和历史 100 环境 reactive 日志。原 d18 奇数环境也用于此前的诊断，最终证据使用新采集的 seed 1907。
- cooperative 的历史 d4（τ 约 0.187 s）记录有 100 个环境。使用 Measured 的偶数 50 个环境开始校准，保留奇数环境和对应的 Reactive 运动供对照。d4 初版参数迁移到 HPI d18、seed 1907 时，0.30 s 和 0.80 s 的 RMSE 分别比常值高约 0.48% 和 0.34%。第二轮将这 48 个 episode 纳入校准，d4 与 d18 等权，优先考虑两个条件下全部五个提前量。冻结参数后用新 seed 2909 做最终检验。最终参数在历史 d4 的 Measured、Reactive 奇数环境上均在 1–60 步取得较低 RMSE。这两批历史轨迹共享 episode 参数。
- 搜索使用每次更新的离散方差。完整配置含 Q、R、P0、jerk 衰减率及 UKF 权重。random-walk 的 λj=3 s⁻¹，cooperative 的 λj=50 s⁻¹。它们是有限搜索得到的 60 Hz 行为专属参数。[参数 YAML](../human_prediction_impact/configs/composite_arj.yaml) · [搜索、消融与验证代码](../scripts/calibrate_composite_arj.py) · [原始轨迹和评分](../human_prediction_impact/results/arj_composite_calibration)

正式实验可显式使用这套参数。网格入口同样接受该选项，续跑读取对应 study 的已保存配置。

```bash
bash human_prediction_impact/run_all.sh --human-behavior random-walk --calibrated-arj
bash human_prediction_impact/run_all.sh --human-behavior cooperative --calibrated-arj
```

复现时从仓库根目录使用项目 Isaac Python。前两行采集固定 seed 的测量轨迹，已有完整采集可直接执行最后一行。校准依赖 NumPy、Numba、SciPy、Torch、h5py、PyYAML、Matplotlib，以及脚本中列出的历史 HDF5 / NPZ。

```bash
python scripts/record_composite_arj_validation.py --seed 1907
python scripts/record_composite_arj_validation.py --seed 2909
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/calibrate_composite_arj.py all
```
