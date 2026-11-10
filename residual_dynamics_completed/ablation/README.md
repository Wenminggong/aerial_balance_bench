# Training-objective ablation

本次已完成结果：
[完整报告](../experiments/training_objective_ablation/v1_51620130cf2209e8/report.md)、
[结果解读](../experiments/training_objective_ablation/v1_51620130cf2209e8/discussion.md)、
[验收记录](../experiments/training_objective_ablation/v1_51620130cf2209e8/acceptance.json)。
`discussion.md` 保存本次结果的审阅解读；重新运行 `report` 会重生成数值报告，但不会修改该解读文件。

固定比较 Structured / MLP × Full / Without rollout / Without integral /
Without integral and rollout × seed 7 / 17 / 27。仅导入两个已核验的 Full seed 7；
其余 22 次从头训练。全局验证评分、两阶段学习率、正则、采样和数据划分保持原样。
消融仅改变梯度训练，验证仍计算积分及 rollout 指标。无 rollout 组也执行第二阶段。

从 aerial_balance_bench 根目录运行：

```bash
conda run --no-capture-output -n isaac-sim python -m unittest discover -s residual_dynamics_completed/tests -v
conda run --no-capture-output -n isaac-sim python -m residual_dynamics_completed.ablation run
```

新增结果全部位于 `../experiments/training_objective_ablation/v1_<hash>/`。
协议、运行源码及环境参与实验标识；不改写旧 runs/results、模型工厂或旧训练入口。
每次训练在独立子进程中串行执行，详细 epoch 日志保存在对应 `train.log`。

入口支持 `prepare`、`train`、`evaluate`、`report`、`verify`、`status`、`run`。
`--experiment` 可指定该隔离目录下的已准备实验；不指定则由当前协议计算路径。

```bash
# 先登记协议和来源，再只训练指定任务
conda run --no-capture-output -n isaac-sim python -m residual_dynamics_completed.ablation prepare
conda run --no-capture-output -n isaac-sim python -m residual_dynamics_completed.ablation train --model structured --variant without_rollout --seed 17
# 同协议/源码/环境下，从最近的完整 epoch 恢复；完成任务校验后跳过
conda run --no-capture-output -n isaac-sim python -m residual_dynamics_completed.ablation run --resume
conda run --no-capture-output -n isaac-sim python -m residual_dynamics_completed.ablation status
```

只在没有持久化 epoch 时，`--resume` 才会重新执行初始化后的训练。
不要同时调度同一实验；同一训练目录有进程锁，实验级 registry 由单个调度入口维护。
若修改了源码/配置/环境，必须准备新实验，不允许在原实验中混用。

报告为独立中文 `report.md`，有两模型的两面板 PDF/PNG 曲线、H=30/60 主表、
逐 trial/参考类型、训练和数值诊断。所有 seed 先各自计算 pooled-window RMSE，
再计算三个 seed 的 mean±sample SD（ddof=1）；不池化 seed、不以重叠窗口估计独立重复。
配对差值统一为 ablation − Full。报告不预设 Full 最优。

`acceptance.json` 校验旧文件未变、两个历史 Full 完整预测复现、24 组训练完整性，
并按保存预测→逐窗口误差→分组指标→跨 seed 标准差重算。数值容差预先固定为
rtol=1e-10 / atol=1e-12；精确恢复测试使用零容差。
