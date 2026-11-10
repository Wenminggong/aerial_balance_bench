# Training-objective ablation 实验报告

## 实验协议

比较 Structured（论文中的 profile + dissipative，39 个可训练参数）和 MLP（5–16–16–1，385 个参数）。四种损失配置分别训练/汇总 seed 7、17、27；共 24 组结果，其中两个 Full seed 7 为已核验的历史训练，新增 22 次训练均从头初始化。

损失为 0.25 L_point + I_integral L_integral + w_roll L_roll + R_model。Full 的 w_roll 在两阶段为 0/0.5；Without rollout 在两阶段为 0/0；Without integral 将 I_integral 设为 0；Without integral and rollout 同时关闭两项。Structured 平滑正则及投影、MLP 的 1e-5 L2 正则均保留。

数据为固定的 79/6/6 个完整 trial；不使用 stress。MLP 归一化来自原训练集统计。CPU 单线程 float64，Adam，batch 256，梯度裁剪 1。两阶段分别最多 80×16、50×8 次更新，学习率 0.003/0.0003，patience 20，改善阈值 1e-6。第二阶段从第一阶段最优状态开始，重新建立 Adam，延续随机状态；最终选取跨两阶段全局最优 checkpoint。

512 个共同验证窗口使用原有分数 S=0.15 R_pt+0.20 R_int+0.325 R_p,33+0.325 R_v,33。关闭损失仅指梯度训练，验证评分仍包含所有项。各配置可因早停而具有不同实际更新次数，未声称全过程采样 batch 相同。

测试使用 2,028 个共同窗口，给定记录命令连续因果推进 60 步，不用未来测量状态重置预测；所有 RK4 stage 从预测状态重算残差。H=30/60 约为 0.5/1.0 s，实际积分保留记录 dt。

每个 seed 单独计算 pooled-window RMSE，再对三个 RMSE 取算术均值和样本标准差（ddof=1）。阴影表示训练 seed 的标准差，不是置信区间；重叠窗口不作为独立重复。逐 trial/参考类型结果单独汇总。

实验标识：`v1_51620130cf2209e8`。完整设置及来源见 [protocol.json](protocol.json)、[来源清单](provenance/legacy_inventory.json) 和各 Full seed 7 的 import.json。

## 主要预测结果

### Structured

| 配置 | Pos H=30 (cm) | Vel H=30 (cm/s) | Pos H=60 (cm) | Vel H=60 (cm/s) |
|---|---:|---:|---:|---:|
| Full | 2.14±0.00 | 6.32±0.01 | 4.98±0.02 | 9.05±0.03 |
| Without rollout | 2.27±0.01 | 6.69±0.04 | 5.61±0.05 | 10.17±0.09 |
| Without integral | 2.15±0.00 | 6.33±0.01 | 4.99±0.02 | 9.07±0.03 |
| Without integral and rollout | 2.18±0.00 | 6.41±0.02 | 5.12±0.01 | 9.35±0.03 |

![structured](figures/structured_training_objective_ablation.png)

### MLP

| 配置 | Pos H=30 (cm) | Vel H=30 (cm/s) | Pos H=60 (cm) | Vel H=60 (cm/s) |
|---|---:|---:|---:|---:|
| Full | 1.88±0.02 | 5.12±0.05 | 3.89±0.06 | 6.55±0.10 |
| Without rollout | 1.97±0.01 | 5.39±0.01 | 4.28±0.03 | 7.29±0.08 |
| Without integral | 1.90±0.02 | 5.20±0.08 | 3.94±0.09 | 6.49±0.17 |
| Without integral and rollout | 2.01±0.02 | 5.51±0.07 | 4.37±0.09 | 7.30±0.17 |

![mlp](figures/mlp_training_objective_ablation.png)

## 配对差值与结果解读

以下差值为消融配置减 Full；正值表示移除损失后误差增大，负值表示消融配置误差更低。报告三个配对 seed 的方向，不进行显著性检验。

- **Structured / Without rollout**：H=30 位置平均差 +0.13，3/3 个 seed 增大；H=30 速度平均差 +0.37，3/3 个 seed 增大；H=60 位置平均差 +0.64，3/3 个 seed 增大；H=60 速度平均差 +1.11，3/3 个 seed 增大。
- **Structured / Without integral**：H=30 位置平均差 +0.01，3/3 个 seed 增大；H=30 速度平均差 +0.01，3/3 个 seed 增大；H=60 位置平均差 +0.01，3/3 个 seed 增大；H=60 速度平均差 +0.02，3/3 个 seed 增大。
- **Structured / Without integral and rollout**：H=30 位置平均差 +0.04，3/3 个 seed 增大；H=30 速度平均差 +0.09，3/3 个 seed 增大；H=60 位置平均差 +0.15，3/3 个 seed 增大；H=60 速度平均差 +0.30，3/3 个 seed 增大。
- **MLP / Without rollout**：H=30 位置平均差 +0.10，3/3 个 seed 增大；H=30 速度平均差 +0.27，3/3 个 seed 增大；H=60 位置平均差 +0.39，3/3 个 seed 增大；H=60 速度平均差 +0.73，3/3 个 seed 增大。
- **MLP / Without integral**：H=30 位置平均差 +0.02，3/3 个 seed 增大；H=30 速度平均差 +0.08，3/3 个 seed 增大；H=60 位置平均差 +0.05，3/3 个 seed 增大；H=60 速度平均差 -0.07，1/3 个 seed 增大。
- **MLP / Without integral and rollout**：H=30 位置平均差 +0.13，3/3 个 seed 增大；H=30 速度平均差 +0.39，3/3 个 seed 增大；H=60 位置平均差 +0.48，3/3 个 seed 增大；H=60 速度平均差 +0.74，3/3 个 seed 增大。

积分项与 rollout 项的作用应结合单项和同时移除的结果判断，不能预设 Full 最优。若不同 seed 方向不一致或差值与离散程度相近，应视为缺乏稳定收益的证据。本实验固定模型表示和验证准则，仅检验训练目标；不证明具体权重最优、域外泛化或实物闭环收益。

## 逐 seed 训练记录

| Model | Variant | Seed | 来源 | Epochs 1/2 | Best | Val score | Updates | Time (s) |
|---|---|---:|---|---|---|---:|---:|---:|
| structured | Full | 7 | reused_existing_full | 52/50 | stage2/37 | 0.923679 | 1232 | 51.3 |
| structured | Full | 17 | trained_from_scratch | 26/50 | stage2/37 | 0.924540 | 816 | 39.7 |
| structured | Full | 27 | trained_from_scratch | 46/50 | stage2/32 | 0.926166 | 1136 | 44.7 |
| mlp | Full | 7 | reused_existing_full | 46/50 | stage2/50 | 0.868705 | 1136 | 38.8 |
| mlp | Full | 17 | trained_from_scratch | 80/50 | stage2/48 | 0.846232 | 1680 | 46.4 |
| mlp | Full | 27 | trained_from_scratch | 80/50 | stage2/49 | 0.842058 | 1680 | 46.0 |
| structured | Without rollout | 7 | trained_from_scratch | 52/20 | stage1/32 | 0.995678 | 992 | 12.5 |
| structured | Without rollout | 17 | trained_from_scratch | 26/20 | stage1/6 | 0.993781 | 576 | 7.7 |
| structured | Without rollout | 27 | trained_from_scratch | 46/20 | stage1/26 | 0.997285 | 896 | 11.5 |
| mlp | Without rollout | 7 | trained_from_scratch | 46/20 | stage1/26 | 0.880837 | 896 | 12.3 |
| mlp | Without rollout | 17 | trained_from_scratch | 80/29 | stage2/9 | 0.871565 | 1512 | 20.1 |
| mlp | Without rollout | 27 | trained_from_scratch | 80/20 | stage1/61 | 0.866725 | 1440 | 19.1 |
| structured | Without integral | 7 | trained_from_scratch | 21/35 | stage2/15 | 0.923813 | 616 | 28.1 |
| structured | Without integral | 17 | trained_from_scratch | 35/35 | stage2/15 | 0.923532 | 840 | 30.4 |
| structured | Without integral | 27 | trained_from_scratch | 21/38 | stage2/18 | 0.923051 | 640 | 29.8 |
| mlp | Without integral | 7 | trained_from_scratch | 45/50 | stage2/48 | 0.872021 | 1120 | 36.8 |
| mlp | Without integral | 17 | trained_from_scratch | 80/50 | stage2/48 | 0.848711 | 1680 | 43.0 |
| mlp | Without integral | 27 | trained_from_scratch | 54/50 | stage2/50 | 0.843945 | 1264 | 38.0 |
| structured | Without integral and rollout | 7 | trained_from_scratch | 21/20 | stage1/1 | 0.936213 | 496 | 6.4 |
| structured | Without integral and rollout | 17 | trained_from_scratch | 35/20 | stage1/15 | 0.936676 | 720 | 8.4 |
| structured | Without integral and rollout | 27 | trained_from_scratch | 21/20 | stage1/1 | 0.936044 | 496 | 6.2 |
| mlp | Without integral and rollout | 7 | trained_from_scratch | 45/20 | stage1/25 | 0.890008 | 880 | 10.3 |
| mlp | Without integral and rollout | 17 | trained_from_scratch | 80/20 | stage1/64 | 0.873059 | 1440 | 16.3 |
| mlp | Without integral and rollout | 27 | trained_from_scratch | 54/20 | stage1/34 | 0.868963 | 1024 | 11.9 |

历史两次训练耗时沿用原记录，不计入本轮新训练耗时。

## 逐 seed、逐 trial 与参考类型

[逐 seed 完整指标](evaluation/per_seed_metrics.csv) 包含 all、trial、reference_type 三种口径；[跨 seed 汇总](evaluation/seed_summary.csv) 分别在每个口径下计算均值与样本标准差；[配对差值](evaluation/paired_differences.csv) 保留所有时域和分组。CSV 保留未舍入精度。

### 按参考类型：H=60

| Model | Variant | Group | Pos (cm) | Vel (cm/s) |
|---|---|---|---:|---:|
| structured | Full | constant | 3.44±0.02 | 7.04±0.03 |
| structured | Full | sine | 6.04±0.04 | 10.36±0.05 |
| structured | Full | trapezoid | 8.42±0.03 | 13.83±0.06 |
| structured | Full | triangle | 2.97±0.01 | 7.20±0.01 |
| mlp | Full | constant | 1.86±0.12 | 3.66±0.27 |
| mlp | Full | sine | 5.39±0.10 | 8.78±0.16 |
| mlp | Full | trapezoid | 7.19±0.07 | 11.52±0.15 |
| mlp | Full | triangle | 1.49±0.08 | 3.73±0.17 |
| structured | Without rollout | constant | 3.70±0.14 | 7.83±0.26 |
| structured | Without rollout | sine | 7.40±0.03 | 12.42±0.04 |
| structured | Without rollout | trapezoid | 9.33±0.06 | 15.27±0.18 |
| structured | Without rollout | triangle | 3.17±0.07 | 7.59±0.16 |
| mlp | Without rollout | constant | 2.09±0.18 | 4.17±0.40 |
| mlp | Without rollout | sine | 5.79±0.06 | 9.43±0.18 |
| mlp | Without rollout | trapezoid | 7.93±0.13 | 12.78±0.39 |
| mlp | Without rollout | triangle | 1.78±0.12 | 4.63±0.33 |
| structured | Without integral | constant | 3.47±0.08 | 7.12±0.12 |
| structured | Without integral | sine | 6.05±0.03 | 10.34±0.08 |
| structured | Without integral | trapezoid | 8.43±0.05 | 13.81±0.07 |
| structured | Without integral | triangle | 2.95±0.04 | 7.18±0.06 |
| mlp | Without integral | constant | 1.91±0.05 | 3.56±0.24 |
| mlp | Without integral | sine | 5.40±0.12 | 8.64±0.19 |
| mlp | Without integral | trapezoid | 7.29±0.17 | 11.55±0.23 |
| mlp | Without integral | triangle | 1.52±0.06 | 3.56±0.04 |
| structured | Without integral and rollout | constant | 3.44±0.05 | 7.25±0.08 |
| structured | Without integral and rollout | sine | 6.28±0.04 | 10.62±0.06 |
| structured | Without integral and rollout | trapezoid | 8.75±0.05 | 14.40±0.10 |
| structured | Without integral and rollout | triangle | 3.07±0.07 | 7.41±0.08 |
| mlp | Without integral and rollout | constant | 2.07±0.10 | 4.00±0.30 |
| mlp | Without integral and rollout | sine | 5.80±0.11 | 9.17±0.18 |
| mlp | Without integral and rollout | trapezoid | 8.27±0.15 | 13.35±0.23 |
| mlp | Without integral and rollout | triangle | 1.69±0.04 | 4.23±0.10 |

### 按测试 trial：H=60

| Model | Variant | Group | Pos (cm) | Vel (cm/s) |
|---|---|---|---:|---:|
| structured | Full | 20260815/triangle_period_6/20260815204723_trial_003_tracking_duration | 2.97±0.01 | 7.20±0.01 |
| structured | Full | 20260817/constant_015/20260817215044_trial_003_tracking_duration | 2.06±0.03 | 6.14±0.07 |
| structured | Full | 20260818/constant_035/20260818205632_trial_003_tracking_duration | 2.50±0.01 | 5.09±0.01 |
| structured | Full | 20260819_01/constant_055/20260819205033_trial_002_tracking_duration | 5.00±0.05 | 9.23±0.10 |
| structured | Full | 20260819_02/sine_period_8/20260819220311_trial_003_tracking_duration | 6.04±0.04 | 10.36±0.05 |
| structured | Full | 20260819_03/trapezoid_period_8/20260819230319_trial_003_tracking_duration | 8.42±0.03 | 13.83±0.06 |
| mlp | Full | 20260815/triangle_period_6/20260815204723_trial_003_tracking_duration | 1.49±0.08 | 3.73±0.17 |
| mlp | Full | 20260817/constant_015/20260817215044_trial_003_tracking_duration | 1.32±0.15 | 3.13±0.40 |
| mlp | Full | 20260818/constant_035/20260818205632_trial_003_tracking_duration | 1.44±0.08 | 2.94±0.16 |
| mlp | Full | 20260819_01/constant_055/20260819205033_trial_002_tracking_duration | 2.56±0.15 | 4.66±0.29 |
| mlp | Full | 20260819_02/sine_period_8/20260819220311_trial_003_tracking_duration | 5.39±0.10 | 8.78±0.16 |
| mlp | Full | 20260819_03/trapezoid_period_8/20260819230319_trial_003_tracking_duration | 7.19±0.07 | 11.52±0.15 |
| structured | Without rollout | 20260815/triangle_period_6/20260815204723_trial_003_tracking_duration | 3.17±0.07 | 7.59±0.16 |
| structured | Without rollout | 20260817/constant_015/20260817215044_trial_003_tracking_duration | 2.61±0.19 | 7.20±0.30 |
| structured | Without rollout | 20260818/constant_035/20260818205632_trial_003_tracking_duration | 2.60±0.02 | 5.28±0.04 |
| structured | Without rollout | 20260819_01/constant_055/20260819205033_trial_002_tracking_duration | 5.24±0.21 | 10.21±0.42 |
| structured | Without rollout | 20260819_02/sine_period_8/20260819220311_trial_003_tracking_duration | 7.40±0.03 | 12.42±0.04 |
| structured | Without rollout | 20260819_03/trapezoid_period_8/20260819230319_trial_003_tracking_duration | 9.33±0.06 | 15.27±0.18 |
| mlp | Without rollout | 20260815/triangle_period_6/20260815204723_trial_003_tracking_duration | 1.78±0.12 | 4.63±0.33 |
| mlp | Without rollout | 20260817/constant_015/20260817215044_trial_003_tracking_duration | 1.50±0.17 | 3.71±0.51 |
| mlp | Without rollout | 20260818/constant_035/20260818205632_trial_003_tracking_duration | 1.52±0.11 | 3.21±0.24 |
| mlp | Without rollout | 20260819_01/constant_055/20260819205033_trial_002_tracking_duration | 2.92±0.26 | 5.30±0.47 |
| mlp | Without rollout | 20260819_02/sine_period_8/20260819220311_trial_003_tracking_duration | 5.79±0.06 | 9.43±0.18 |
| mlp | Without rollout | 20260819_03/trapezoid_period_8/20260819230319_trial_003_tracking_duration | 7.93±0.13 | 12.78±0.39 |
| structured | Without integral | 20260815/triangle_period_6/20260815204723_trial_003_tracking_duration | 2.95±0.04 | 7.18±0.06 |
| structured | Without integral | 20260817/constant_015/20260817215044_trial_003_tracking_duration | 2.03±0.03 | 6.07±0.04 |
| structured | Without integral | 20260818/constant_035/20260818205632_trial_003_tracking_duration | 2.47±0.04 | 5.03±0.05 |
| structured | Without integral | 20260819_01/constant_055/20260819205033_trial_002_tracking_duration | 5.10±0.14 | 9.48±0.23 |
| structured | Without integral | 20260819_02/sine_period_8/20260819220311_trial_003_tracking_duration | 6.05±0.03 | 10.34±0.08 |
| structured | Without integral | 20260819_03/trapezoid_period_8/20260819230319_trial_003_tracking_duration | 8.43±0.05 | 13.81±0.07 |
| mlp | Without integral | 20260815/triangle_period_6/20260815204723_trial_003_tracking_duration | 1.52±0.06 | 3.56±0.04 |
| mlp | Without integral | 20260817/constant_015/20260817215044_trial_003_tracking_duration | 1.30±0.02 | 2.77±0.39 |
| mlp | Without integral | 20260818/constant_035/20260818205632_trial_003_tracking_duration | 1.44±0.06 | 2.76±0.20 |
| mlp | Without integral | 20260819_01/constant_055/20260819205033_trial_002_tracking_duration | 2.69±0.07 | 4.77±0.20 |
| mlp | Without integral | 20260819_02/sine_period_8/20260819220311_trial_003_tracking_duration | 5.40±0.12 | 8.64±0.19 |
| mlp | Without integral | 20260819_03/trapezoid_period_8/20260819230319_trial_003_tracking_duration | 7.29±0.17 | 11.55±0.23 |
| structured | Without integral and rollout | 20260815/triangle_period_6/20260815204723_trial_003_tracking_duration | 3.07±0.07 | 7.41±0.08 |
| structured | Without integral and rollout | 20260817/constant_015/20260817215044_trial_003_tracking_duration | 2.49±0.22 | 6.98±0.38 |
| structured | Without integral and rollout | 20260818/constant_035/20260818205632_trial_003_tracking_duration | 2.56±0.06 | 5.20±0.08 |
| structured | Without integral and rollout | 20260819_01/constant_055/20260819205033_trial_002_tracking_duration | 4.77±0.13 | 9.05±0.25 |
| structured | Without integral and rollout | 20260819_02/sine_period_8/20260819220311_trial_003_tracking_duration | 6.28±0.04 | 10.62±0.06 |
| structured | Without integral and rollout | 20260819_03/trapezoid_period_8/20260819230319_trial_003_tracking_duration | 8.75±0.05 | 14.40±0.10 |
| mlp | Without integral and rollout | 20260815/triangle_period_6/20260815204723_trial_003_tracking_duration | 1.69±0.04 | 4.23±0.10 |
| mlp | Without integral and rollout | 20260817/constant_015/20260817215044_trial_003_tracking_duration | 1.48±0.12 | 3.38±0.45 |
| mlp | Without integral and rollout | 20260818/constant_035/20260818205632_trial_003_tracking_duration | 1.47±0.06 | 2.97±0.17 |
| mlp | Without integral and rollout | 20260819_01/constant_055/20260819205033_trial_002_tracking_duration | 2.91±0.14 | 5.25±0.32 |
| mlp | Without integral and rollout | 20260819_02/sine_period_8/20260819220311_trial_003_tracking_duration | 5.80±0.11 | 9.17±0.18 |
| mlp | Without integral and rollout | 20260819_03/trapezoid_period_8/20260819230319_trial_003_tracking_duration | 8.27±0.15 | 13.35±0.23 |

## 数值诊断与验收

| Model | Variant | Seed | Acc RMSE (m/s²) | Stage saturation | Nonfinite predictions / residuals |
|---|---|---:|---:|---:|---:|
| structured | Full | 7 | 0.205187 | 0.000000 | 0/0 |
| structured | Full | 17 | 0.204854 | 0.000000 | 0/0 |
| structured | Full | 27 | 0.204888 | 0.000000 | 0/0 |
| mlp | Full | 7 | 0.197000 | 0.001200 | 0/0 |
| mlp | Full | 17 | 0.193091 | 0.003417 | 0/0 |
| mlp | Full | 27 | 0.194556 | 0.004454 | 0/0 |
| structured | Without rollout | 7 | 0.207292 | 0.000000 | 0/0 |
| structured | Without rollout | 17 | 0.207231 | 0.000000 | 0/0 |
| structured | Without rollout | 27 | 0.208638 | 0.000000 | 0/0 |
| mlp | Without rollout | 7 | 0.194613 | 0.000000 | 0/0 |
| mlp | Without rollout | 17 | 0.191537 | 0.002184 | 0/0 |
| mlp | Without rollout | 27 | 0.193467 | 0.002737 | 0/0 |
| structured | Without integral | 7 | 0.204050 | 0.000000 | 0/0 |
| structured | Without integral | 17 | 0.204190 | 0.000000 | 0/0 |
| structured | Without integral | 27 | 0.205319 | 0.000000 | 0/0 |
| mlp | Without integral | 7 | 0.195411 | 0.002505 | 0/0 |
| mlp | Without integral | 17 | 0.192587 | 0.004847 | 0/0 |
| mlp | Without integral | 27 | 0.193186 | 0.003517 | 0/0 |
| structured | Without integral and rollout | 7 | 0.202652 | 0.000000 | 0/0 |
| structured | Without integral and rollout | 17 | 0.202131 | 0.000000 | 0/0 |
| structured | Without integral and rollout | 27 | 0.202377 | 0.000000 | 0/0 |
| mlp | Without integral and rollout | 7 | 0.190683 | 0.000711 | 0/0 |
| mlp | Without integral and rollout | 17 | 0.189577 | 0.002523 | 0/0 |
| mlp | Without integral and rollout | 27 | 0.189624 | 0.001726 | 0/0 |

完整诊断见 [diagnostics.csv](evaluation/diagnostics.csv)，训练与早停见 [training_summary.csv](evaluation/training_summary.csv)。验收状态以 [acceptance.json](acceptance.json) 为准；报告生成本身不代表验收通过。

本次复用的是已有测试划分，用于预先固定的追加消融比较；未基于本次测试结果重新选择种子、训练配置或 checkpoint。三个 seed 仅反映有限训练随机性，六个测试 trial 不代表所有运行条件。

## 本次结果的具体解读

1. **rollout 训练的收益方向较一致。** 保留积分项时，移除 rollout 后，两模型在 H=30/60 的位置、速度 RMSE 均在三个配对 seed 上增大。即使不使用积分项，Without integral and rollout 相比 Without integral 的四项主要误差，也在两模型的全部三个 seed 上增大。因此，在本次固定数据和训练协议下，rollout 的作用并不只出现在某一种模型或是否保留积分项的特定配置中。

2. **积分项的边际收益较小，不能将其描述为获得良好多步预测的必要条件。** Structured 的 Full 与 Without integral 非常接近：H=60 的位置 RMSE 为 4.98±0.02 与 4.99±0.02 cm，速度为 9.05±0.03 与 9.07±0.03 cm/s。三个配对 seed 的 Full 均略低，但差值很小。MLP 的积分项作用还依赖指标：Full 的位置误差更低，而 H=60 速度 RMSE 为 6.55±0.10 cm/s，Without integral 为 6.49±0.17 cm/s，后者在两个 seed 上更低。这里不据此宣称显著差异。

3. **两项损失存在配置依赖，不能按“损失项越多越好”解释。** 对 Structured，在没有 rollout 时，同时移除积分项反而优于只移除 rollout：H=60 的位置/速度 RMSE 从 5.61/10.17 降为 5.12/9.35（单位分别为 cm、cm/s）。但保留 rollout 后，是否加入积分项的结果非常接近。这表明积分项的作用需要结合另一项损失及两阶段优化过程解释，而非给每个损失赋予独立、固定的收益。MLP 的同时移除配置总体不如 Full，积分项的边际作用仍远小于 rollout。

4. **评价范围仍是离线训练协议。** 这些结果支持在本文多步预测训练中保留 rollout 项，但不足以证明积分权重 1 或 rollout 权重 0.5 最优，也不能直接推断闭环控制收益。各组使用相同最大预算和早停规则，而非相同实际更新次数；最终 checkpoint 仍由包含积分及 rollout 指标的共同验证分数选择。报告的是这一完整选择协议下的消融结果。

5. **训练与验收记录。** 22 次新增训练的内部训练计时合计为 525.4 s（不包括子进程启动、数据加载、测试和绘图），没有失败记录。12 项测试通过；两组历史 Full 的完整测试预测最大绝对差均为 0。验收从保存预测重算了逐窗口误差、分组指标、跨 seed 样本标准差和配对差值，并确认旧实验产物未修改。

主表出现的 0.00 标准差仅表示按两位小数舍入，不能理解为训练结果完全相同；未舍入数值保存在 CSV 中。
