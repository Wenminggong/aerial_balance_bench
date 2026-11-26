# 累计增量线性行为模型＋RLS

本方法把短时间内的人端速度变化写成五维线性回归，再用 RLS 累积估计系数。它与[静态方法](static_rls.md)的区别在于回归行的构造，而不是另用一种 RLS 更新公式。

共用求解过程见 [RLS 详细推导](rls_estimation.md)。实现入口为 [Features 的 increment 分支](../methods/rls.py) 和 [RLSEstimator](../methods/estimators.py)。

## 1. 量测和累计窗口

以 $k$ 表示对齐记录：$p_k,\theta_k$ 是动作前球位置、梁角度，$h_k$ 是该记录动作后的人端速度。定义

$$
x_k=p_k-p_{ref},\quad p_{ref}=0.35\ \mathrm m,\qquad
\Delta x_k=x_k-x_{k-1},\quad\Delta h_k=h_k-h_{k-1}.
$$

累计时间参数为 $H$，名义采样周期为 $\Delta t$，取 $q=\max(1,\lceil H/\Delta t-10^{-9}\rceil)$。实现对应的实际累计宽度为 $q\Delta t$。

## 2. 从局部增量关系得到五维特征

可以用以下局部线性代理关系理解实现中的特征：

$$
\Delta h_j\approx
A\Delta x_j+B\Delta t\,x_j
C\frac{\Delta x_j-\Delta x_{j-1}}{\Delta t}
-D(\theta_j-\theta_{j-1})+c\Delta t.
$$

其中目标通过 $B\Delta t(p_j-g)$ 引入，因此把位置中心化后有 $c=B(p_{ref}-g)$。这是一种低维行为近似，不声称等于完整人的控制律或系统力学。

将上式从 $j=k-q+1$ 到 $k$ 求和，差分项首尾抵消，得到

$$
y_k=h_k-h_{k-q},\qquad
\phi_k=\begin{bmatrix}
x_k-x_{k-q}\\
\Delta t\sum_{j=k-q+1}^k x_j\\
(\Delta x_k-\Delta x_{k-q})/\Delta t\\
-(\theta_k-\theta_{k-q})\\
q\Delta t
\end{bmatrix},\qquad
y_k\approx\phi_k^T[A,B,C,D,c]^T.
$$

| 特征 | 含义 | 系数 |
|---|---|---|
| $x_k-x_{k-q}$ | 窗口内位置总变化 | $A$ |
| $\Delta t\sum x_j$ | 窗口内中心化位置积分的矩形近似 | $B$ |
| $(\Delta x_k-\Delta x_{k-q})/\Delta t$ | 两端位置差分速度的变化 | $C$ |
| $-(\theta_k-\theta_{k-q})$ | 带既定负号的梁角度变化 | $D$ |
| $q\Delta t$ | 累计常量项 | $c$ |

第三项使用历史位置差分，而不是直接用观测 `vb` 替代；第四项的负号是模型定义的一部分。第五项是 $q\Delta t$，不是静态模型中的常数 1。这些细节都会影响系数的物理含义和目标恢复。

## 3. 历史何时足够，窗口如何前移

因为 $\Delta x_{k-q}$ 还需要 $x_{k-q-1}$，第一条合法回归行要求零起点下标 $k\geq q+1$，即已经收到 $q+2$ 条有效记录。程序不会虚构 reset 前的位置或人端速度。

例如 $\Delta t=1/60$ s、$H=0.1$ s 时，$q=6$，第一条合法行位于 $k=7$。此时响应为 $h_7-h_1$，位置和为 $\Delta t\sum_{j=2}^{7}x_j$，第三项为 $[(x_7-x_6)-(x_1-x_0)]/\Delta t$。

每到一条新有效记录，累计窗口前移一步，产生一条新的回归行。独立环形缓存保留所需的 $q+2$ 条历史，支持部分 reset；padding 不推进对应环境历史。

这里有两个不同时间尺度：$H$ 决定**一条回归行覆盖多长时间**；RLS 遗忘因子为 1，因而**系数使用本 episode 以来的全部合法回归行**。它不是只用最近 $H$ 秒的回归行重新拟合。

## 4. RLS 系数如何变成目标

合法行先用训练 RMS 尺度归一化，再递推解五维岭回归。定义 $D_s=\operatorname{diag}(s_1,\ldots,s_5)$，则

$$
\bar\phi=D_s^{-1}\phi,\quad\bar y=y/s_y,\qquad
\hat w=s_yD_s^{-1}\hat\beta,
\quad w=[A,B,C,D,c]^T.
$$

每个 episode 从 $\beta_0=0,P_0=I/\alpha$ 开始，用共用的误差、递推增益、系数更新和逆信息矩阵更新。恢复目标时使用物理系数

$$
\hat g_k^{raw}=p_{ref}-\frac{\hat c_k}{\hat B_k}.
$$

若直接使用归一化系数，必须保留尺度比例：$\hat c/\hat B=(\beta_4/\beta_1)(s_2/s_5)$，这里 $\beta$ 下标从 0 开始，$s$ 下标从 1 开始。归档 `denominator` 为 $\beta_1$，不是物理 $\hat B$。

合法 RLS 更新少于 5 次、归一化分母小于 $10^{-6}$ 或目标非有限时，原始目标无效。经过这些检查后，还要通过[门控、保持、平滑与限速](output_stabilization.md)。等待累计历史、预热以及未被首次接纳的阶段都计入正式误差，不能从成绩中删去。

## 5. 参数、输出和局限

累计窗口候选为 `[0.1,0.2,0.5] s`。每个窗口重新构造训练行并计算尺度，再与六个 `alpha`、三个平滑时间、三个限速组合，共 162 个候选。回退窗口先由窗口基线选择，评价完整发布路径的全程目标 MAE。选定后重估外层训练尺度，冻结到该折测试。

保存物理系数 `[A,B,C,D,c]`、归一化分母、更新前响应残差、原始比值、发布估计和保护状态。四个输出消融固定完整保护选出的累计窗口、正则化、尺度及回退窗口，不重新选参。

较长累计窗口可以改变差分噪声和激励的比例，同时延长最初等待时间；位置二阶差分仍可能放大量测噪声。相邻窗口共享大量样本，回归行通常相关，不能把每次更新当成独立重复来解释统计置信度。若 $B$ 接近零，目标恢复仍存在与静态模型相同的小分母问题。

该模型使用梁角度变化，而当前贝叶斯响应模型没有这一项；两类方法除了估计器不同，行为模型也不同。比较结果不能完全归因于 RLS 与贝叶斯这两种数值方法本身。

```bash
python3 -B -m refine_offline_human_intent_estimation run \
  --suite simulation_02 --methods increment_rls --run-id increment_example
```
