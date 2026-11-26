# 连续目标与连续行为增益联合贝叶斯

本方法保留目标位置 $g$ 和行为增益 $k_p,k_v$ 的连续联合后验。对增益做解析积分后，只需对一维目标做数值积分，即可计算中位数、均值、众数和可信区间。

建议先阅读[联合先验、似然、递推与增益积分](bayesian_inference.md)，再阅读本文的数值实现。点估计的损失函数解释见[中位数、均值与众数](posterior_point_estimates.md)。实现入口为 [ContinuousPosterior](../methods/bayesian/continuous.py)、[共用条件后验](../methods/bayesian/conditional.py) 和 [marginal_mode](../methods/bayesian/point_estimates.py)。

## 1. 模型和目标后验

每个 episode 内，目标和两个增益恒定；先验相互独立：

$$
g\sim\operatorname{Uniform}(0,0.7),\quad
k_p\sim\operatorname{HalfNormal}(s_p),\quad
k_v\sim N(0,s_v^2).
$$

$k_p$ 可以任意接近零，没有强制目标收敛的正下界。每条记录的动作前球状态与动作后人端速度按[统一时序](response_variants.md)构造零附加时延响应似然。

记当前累计观测为 $\mathcal D$，解析消去两个增益后得到 $\ell(g)=p(\mathcal D\mid g)$。目标边缘后验密度为

$$
f(g)=\frac{\ell(g)}{I},\qquad I=\int_0^{0.7}\ell(s)\,ds.
$$

给定 $g$ 的两个增益是 $k_p\geq0$ 截断的二维高斯。联合后验是 $f(g)p(k_p,k_v\mid g,\mathcal D)$，并不是三个独立边缘分布的乘积。

因此本方法没有使用三维网格、粒子滤波或 MCMC。自适应积分节点只是计算积分时取值的位置，目标仍可在整个物理区间连续取值。

## 2. 每帧先更新什么

首条有效记录仅缓存人端速度，充分统计量为零；目标后验仍是均匀先验，中位数和均值均为 0.35 m，首帧纳入成绩。

之后每条有效记录更新 $G=\sum zz^T,r=\sum zd,c=\sum d^2,n$。给任意目标 $g$，共用模块从这些统计量计算条件增益后验和 $\log\ell(g)$。上一帧概率分布不必离散存下来；统计量已经包含所有旧观测的似然信息。

数值上计算与 $\log\ell(g)$ 仅相差常数的 `logcore(g)`。选取接近最大值的移位 $M$，积分 $\exp[\operatorname{logcore}(g)-M]$，避免大量小似然直接相乘导致下溢。归一化后该移位消失。

## 3. 自适应目标积分如何进行

默认从完整 `[0,0.7]` 区间的 16 个均匀分段开始，可加入上一帧的七个分位数作为分段位置。**旧分位数只帮助分配计算量，不限制新的目标支持区间。**

每个分段 $[a,b]$ 上进行两次 Gauss–Legendre 求积：

$$
\int_a^b q(g)\,dg\approx\frac{b-a}{2}
\sum_{j=1}^{N}\omega_jq\!\left(\frac{a+b}{2}+\frac{b-a}{2}\xi_j\right),
\quad N=16,32.
$$

$q$ 包含移位后的目标密度，以及构造联合矩等摘要所需的加权函数。两阶积分之差用于估计积分误差；实现还比较低阶密度插值在高阶节点上的偏差，以免仅靠积分值接近就漏掉形状差异。

对明显陡峭的密度，初始化阶段会探测局部峰并加入连续极值位置。细分过程中检查已发现峰是否被节点明显低估，必要时继续划分对应区间。分段结果累加后，误差判据使用

$$
\text{error}\leq\text{absolute_tolerance}
+\text{relative_tolerance}\times\text{积分质量}.
$$

默认相对/绝对容差为 $10^{-8}/10^{-10}$，第一轮上限 256 段，失败后提高预算到 1024 段；仍无法满足要求时明确报错。容差控制的是程序的数值误差判据，不应把它解释成对所有可能尖峰都已获得数学上的全局误差证明。

## 4. 连续 CDF 和中位数如何计算

目标 CDF 为

$$
F(g)=\int_0^g f(s)\,ds.
$$

积分完成后，程序根据每段的 32 个节点构造 Legendre 密度多项式近似，再对多项式解析积分。每段前累计质量加上段内积分，形成连续 CDF；返回值被限制在 `[0,1]`。

对概率 $\alpha$，先用分段累计质量定位包含该分位数的区间，再用 Brent 求根解

$$
F(q_\alpha)-\alpha=0.
$$

默认目标坐标容差配置为 $10^{-7}$ m。$q_0$、$q_1$ 分别取物理下、上界。主发布值为

$$
\hat g_{median}=q_{0.5}.
$$

这不是把积分节点连同求积权重看作有限候选后求加权样本中位数。节点之间也可以产生分位数，因此增加积分精度不会把估计限制在某个固定网格上。

中位数最小化当前目标后验下的期望绝对误差。正式超参数也使用验证目标 MAE，但它是对留出真值计算的经验指标，两者的区别见[决策与评分](posterior_point_estimates.md)。

## 5. 均值与联合均值/协方差

均值由归一化求积权重计算：

$$
\hat g_{mean}=E[G\mid\mathcal D]=\int_0^{0.7}g f(g)\,dg.
$$

对每个积分节点，还可解析得到实际截断条件后验的增益一阶、二阶矩。令 $\eta=[g,k_p,k_v]^T$，则

$$
E[\eta\mid\mathcal D]=\int E[\eta\mid g,\mathcal D]f(g)\,dg,
$$

$$
\operatorname{Cov}(\eta\mid\mathcal D)
=\int E[\eta\eta^T\mid g,\mathcal D]f(g)\,dg
-E[\eta\mid\mathcal D]E[\eta\mid\mathcal D]^T.
$$

归档的 `mean` 是三个参数的联合均值向量，`mean[...,0]` 才是目标均值；`covariance` 同时包含目标与两个增益的相关性。默认发布中位数时，仍保存这些矩。

## 6. 边缘众数如何搜索

`point_estimate: mode` 求

$$
\hat g_{mode}=\arg\max_{g\in[0,0.7]}f(g)
=\arg\max_{g\in[0,0.7]}\operatorname{logcore}(g).
$$

实现把 257 个均匀探测点、自适应积分节点和分段边界合并，找到被这些点括住的局部峰，对每个峰使用有界连续极值搜索，再比较所有峰和两个物理边界。极值搜索坐标容差为 $10^{-10}$ m；如果优化值因舍入比已采样峰更差，则保留采样峰。

若探测到的对数密度起伏不超过 $10^{-12}$，按平坦分布返回 0.35 m；峰高差不超过 $10^{-12}$ 时，先选离物理中点最近的峰，再选较小位置。规则不读取上一帧估计，不人为引入众数保持。

这里最大化的是**对增益积分后的目标密度**，不是联合参数密度。众数不一般最小化 MAE 或 MSE，也可能在两个竞争峰交换高低时跳变。连续搜索仍依赖数值探测和求积能解析当前峰形，并非符号求得全局极值。

## 7. 概率评分、归档与后验重建

保存的七个分位数用于 50%、90%、95% 等尾区间；CRPS 由连续 CDF 的积分计算。评分时才读取真实目标，计算覆盖和区间宽度，不将真实目标传入估计更新。

每帧归档 `statistics`、`quantiles`、`mean`、`covariance`，每条 episode 归档冻结配置；无需保存绘图密度网格即可重建后验。接口可计算 `density(goals)`、`cdf(goal)`、`quantiles()`、`joint_logpdf(parameters)`。`joint_logpdf` 返回归一化三维联合密度的对数，不能直接把其指数当作某一点的概率。

绘图时选取的横坐标仅用于展示，既不参与递推也不决定推断精度。字段与读取示例见[归档格式](result_schema.md)。

## 8. 配置与适用范围

| 配置 | 意义 | 默认/选择方式 |
|---|---|---|
| `delay_seconds` | 附加时延 | 固定 0 |
| `response_seconds` | 响应时间 | 分别评估 0、0.3 s |
| `prior_kp_scale` / `prior_kv_scale` | 半正态/正态基础标准差 | 0.3、1 |
| `prior_multipliers` | 两个先验尺度的共同倍率 | `[1,0.5,2]` |
| `noise_multipliers` | 训练噪声标准差倍率 | `[2,1,4]` |
| `point_estimate` | 发布规则 | `median`，可用 `mean/mode` |
| `quadrature` | 积分与求根预算/容差 | 上述默认值 |

每个响应变体在九组先验/噪声组合中按验证全程 MAE 选择。训练噪声拟合、数据隔离和并列处理见[共用推断](bayesian_inference.md)与[评估协议](evaluation_protocol.md)。

模型失配时，后验可能很集中但偏离真实目标；弱 $k_p$ 时，目标本身可能难以辨识。目标误差、CRPS 和覆盖率应分别解释。

```bash
python3 -B -m refine_offline_human_intent_estimation run \
  --suite real --methods bayes_continuous --run-id continuous_example
```

一次执行瞬时与 0.3 s 响应两种配置，使用相同外层划分。其他点估计规则可通过实验 YAML 的 `point_estimate` 字段选择，默认全程 MAE 选参准则保持不变。
