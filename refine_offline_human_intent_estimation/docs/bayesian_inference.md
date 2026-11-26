# 联合贝叶斯估计：从人的响应到目标后验

本文给出[连续目标](bayesian_continuous.md)和[离散目标](bayesian_discrete.md)共用的完整概率计算过程。[点估计与损失函数](posterior_point_estimates.md)进一步解释中位数、均值、众数和概率评分。

这里实现的是**贝叶斯参数推断**。离线超参数通过有限网格验证选择，没有使用以代理模型和采集函数为核心的“贝叶斯优化”算法。

实现对应：[响应构造与训练噪声标定](../methods/bayesian/model.py)、[充分统计量、条件后验与增益积分](../methods/bayesian/conditional.py)、[逐帧估计器](../methods/estimators.py)。

## 1. 哪些量已知，哪些量需要估计

每条对齐记录记为 $k$。$p_k,v_k$ 是动作前球位置、速度；本文的 $h_k$ 是**该记录中动作后实测的人端速度**，$h_{k-1}$ 是上一记录的动作后人端速度。这是记录编号，物理时刻上的输入/响应先后关系见[响应变体](response_variants.md)。

每个 episode 的未知参数为

$$
\eta=(g,k_p,k_v),
$$

其中 $g$ 是目标位置，$k_p,k_v$ 是人的有效行为增益。三者在一个 episode 内视为常量；新 episode 重新从先验开始。当前实现不会把 $h_k$ 当作另一个隐藏状态来滤波，它是已记录的响应量测。

固定的配置包括物理范围 $[L,U]=[0,0.7]$、周期 $\Delta t$、响应时间 $T_h$、增益先验尺度及噪声标准差 $\sigma$。真实目标不进入在线观测或递推。训练真实目标只在离线噪声标定和验证评分中使用。

## 2. 响应模型和单步似然

全部方法固定附加时延 $\tau=0$：

$$
\rho=\begin{cases}0,&T_h=0,\\e^{-\Delta t/T_h},&T_h>0,\end{cases}
\qquad
h_k=\rho h_{k-1}+(1-\rho)[k_p(p_k-g)+k_vv_k]+\epsilon_k.
$$

定义 $d_k=h_k-\rho h_{k-1}$，条件似然采用

$$
\epsilon_k\sim N(0,\sigma^2),\qquad
p(d_k\mid g,k_p,k_v,p_k,v_k)
=\frac{1}{\sqrt{2\pi}\sigma}
\exp\!\left[-\frac{\{d_k-(1-\rho)[k_p(p_k-g)+k_vv_k]\}^2}{2\sigma^2}\right].
$$

计算时把已记录的球状态和上一人端速度作为条件量，采用残差条件独立的工作模型。它没有另外建模状态量测误差、残差相关性或 episode 内变化的行为增益。$\sigma$ 是该有效响应模型的残差尺度，不是目标位置测量的标准差。

首条有效记录只缓存 $h_0$ 并输出先验，第二条记录才加入第一项似然。即使 $T_h=0$ 不需要上一响应来计算 $d_k$，也使用同一首帧规则。

## 3. 联合先验、似然和联合后验

连续目标的先验为

$$
g\sim\operatorname{Uniform}(L,U),\qquad
k_p\sim\operatorname{HalfNormal}(s_p),\qquad
k_v\sim N(0,s_v^2).
$$

三者先验独立。$k_p$ 必须非负，但可以任意接近零；$k_v$ 可以为正或负。联合先验密度为

$$
\pi_0(g,k_p,k_v)=
\frac{\mathbf1_{[L,U]}(g)}{U-L}
\frac{2\,\mathbf1_{[0,\infty)}(k_p)}{2\pi s_ps_v}
\exp\!\left[-\frac12\left(\frac{k_p^2}{s_p^2}+\frac{k_v^2}{s_v^2}\right)\right].
$$

令 $\mathcal D_n$ 为目前的 $n$ 条合法响应观测及其条件状态。累计似然是单步似然的乘积；联合后验为

$$
\pi_n(g,k_p,k_v)
=\frac{p(\mathcal D_n\mid g,k_p,k_v)\pi_0(g,k_p,k_v)}{Z_n},
\quad
Z_n=\int_L^U\int_0^\infty\int_{-\infty}^{\infty}
p(\mathcal D_n\mid g,k_p,k_v)\pi_0(g,k_p,k_v)\,dk_v\,dk_p\,dg.
$$

$Z_n$ 是证据，即保证联合后验积分为 1 的归一化常数。先验独立不意味着后验独立：例如增大 $g$ 并改变 $k_p$ 可能解释相近的人端响应，因此参数之间会形成相关性。

连续参数在一个精确点的概率为零，$\pi_n$ 是密度；一个参数区域的概率需要对该区域积分。离散版本中，目标这一维改为概率质量，两个增益维度仍是密度。

## 4. 如何递推更新，为什么只需要 14 个数

顺序贝叶斯更新在数学上是

$$
\pi_n(\eta)=
\frac{p(d_n\mid\eta,\text{当前条件状态})\pi_{n-1}(\eta)}
{\int p(d_n\mid\eta',\text{当前条件状态})\pi_{n-1}(\eta')\,d\eta'}.
$$

代码没有保存一个三维概率网格。它累计似然的充分统计量，再用**原始先验乘当前累计似然**重建后验。这与上式等价，不能再把整个累计似然乘到上一帧后验上，否则会重复计算旧数据。

取 $p_{ref}=0.35$，定义

$$
z_k=(1-\rho)[p_k-p_{ref},\ v_k,\ 1]^T,
\qquad
u(\eta)=[k_p,\ k_v,\ k_p(p_{ref}-g)]^T.
$$

于是 $d_k=z_k^Tu(\eta)+\epsilon_k$。逐条更新

$$
G_n=G_{n-1}+z_kz_k^T,\quad
r_n=r_{n-1}+z_kd_k,\quad
c_n=c_{n-1}+d_k^2,\quad n\leftarrow n+1,
$$

从而所有历史响应的平方残差为

$$
\operatorname{SSE}(\eta)
=\sum_k(d_k-z_k^Tu)^2=c_n-2u^Tr_n+u^TG_nu,
$$

$$
p(\mathcal D_n\mid\eta)
=(2\pi\sigma^2)^{-n/2}\exp[-\operatorname{SSE}(\eta)/(2\sigma^2)].
$$

`SufficientStatistics` 保存 $G$ 的 9 项、$r$ 的 3 项、$c$ 和 $n$，共 14 个数。每个批处理环境有独立统计量；padding 不更新，部分 reset 只清除指定环境。归档统计量和冻结配置足以重新构造对应时刻的后验。

## 5. 固定一个目标后，如何计算增益后验

目标 $g$ 与 $k_p$ 有乘积关系，因此三维后验不是一般的线性高斯后验。但是**固定 $g$ 后，模型对两个增益是线性的**，可以解析处理增益这一部分。

令 $\vartheta=[k_p,k_v]^T$，$\delta=p_{ref}-g$，

$$
B_g=\begin{bmatrix}1&0\\0&1\\\delta&0\end{bmatrix},\qquad
u=B_g\vartheta,\qquad S=\operatorname{diag}(s_p^2,s_v^2).
$$

先忽略 $k_p\geq0$ 的截断，将二次型配方，得到

$$
\Lambda_g=S^{-1}+B_g^TG_nB_g/\sigma^2,\qquad
V_g=\Lambda_g^{-1},\qquad
m_g=V_gB_g^Tr_n/\sigma^2.
$$

未截断的高斯是 $N_2(m_g,V_g)$。恢复 $k_p\geq0$ 后，实际条件后验为

$$
p(\vartheta\mid g,\mathcal D_n)
=\frac{N_2(\vartheta;m_g,V_g)\mathbf1_{k_p\geq0}}
{\Phi(a_g)},\qquad a_g=\frac{m_{g,p}}{\sqrt{V_{g,pp}}},
$$

其中 $\Phi$ 是标准正态 CDF。$m_g$ 是**截断前**的均值，不能直接当作实际条件增益均值。记 $\lambda_g=\varphi(a_g)/\Phi(a_g)$，$\varphi$ 为标准正态密度，则

$$
E[\vartheta\mid g,\mathcal D_n]
=m_g+\frac{V_{g,:,p}}{\sqrt{V_{g,pp}}}\lambda_g,
$$

$$
\operatorname{Cov}(\vartheta\mid g,\mathcal D_n)
=V_g-\frac{V_{g,:,p}V_{g,p,:}}{V_{g,pp}}\lambda_g(\lambda_g+a_g).
$$

程序使用这些截断后的条件矩，并对目标后验积分或求和，得到联合变量 $[g,k_p,k_v]$ 的均值与协方差。这包含目标变化带来的条件均值变化，不能只平均条件协方差。

## 6. 如何把增益积分掉，得到目标后验

目标的边缘似然是

$$
\ell_n(g)=p(\mathcal D_n\mid g)
=\int_0^\infty\int_{-\infty}^{\infty}
p(\mathcal D_n\mid g,k_p,k_v)\pi_0(k_p,k_v)\,dk_v\,dk_p.
$$

配方后，上述积分可以写成

$$
\ell_n(g)=
(2\pi\sigma^2)^{-n/2}|S|^{-1/2}|V_g|^{1/2}
\exp\!\left[-\frac{c_n}{2\sigma^2}
+\frac12m_g^T\Lambda_gm_g\right]\,2\Phi(a_g).
$$

$2$ 来自半正态先验，$\Phi(a_g)$ 是未截断条件高斯落在 $k_p\geq0$ 的概率。这个因子不能省略，否则相当于改变了增益先验。增益是被积分掉的，计算没有把增益替换成某个最小二乘解或联合众数。

连续均匀目标先验下：

$$
f_n(g)=p(g\mid\mathcal D_n)=\frac{\ell_n(g)}{\int_L^U\ell_n(s)\,ds},
\qquad
\pi_n(g,k_p,k_v)=f_n(g)\,p(k_p,k_v\mid g,\mathcal D_n).
$$

离散均匀目标先验下，把分母的积分换成有限求和：

$$
w_{i,n}=P(g=g_i\mid\mathcal D_n)
=\frac{\ell_n(g_i)}{\sum_j\ell_n(g_j)},
\qquad
\pi_n(g_i,k_p,k_v)=w_{i,n}\,p(k_p,k_v\mid g_i,\mathcal D_n).
$$

因此两个版本共用同一条件增益后验和边缘似然，只在目标维度的先验、归一化及后续积分/求和方式上不同。

## 7. 数值实现如何避免下溢和消减误差

实现主要计算 $\log\ell_n(g)$。与 $g$ 无关的常数在目标归一化时可以抵消，但计算完整证据和 `joint_logpdf` 时必须恢复。`conditional.py` 的 `logcore` 与 `common_log_evidence` 正是这种分工。

二维精度矩阵用 Schur 补处理；$\log\Phi(a)$ 使用稳定的正态对数尾概率，极端负尾部的条件矩使用渐近展开。累计平方残差采用中心化二次型减少两个大数相减的精度损失。这里用于数值中心化的辅助最小二乘坐标，不是另一个目标估计器，也不改变先验。

连续方法通过自适应积分归一化，离散方法通过 `logsumexp` 归一化。上一帧连续后验的分位数只帮助放置积分分段，既不会成为新先验，也不会缩小物理支持区间。

## 8. 噪声标定和超参数选择发生在哪里

对每个当前训练 episode，以它的已知目标 $g_e$ 构造

$$
X_k=(1-\rho)[p_k-g_e,\ v_k],\qquad
y_k=h_k-\rho h_{k-1},
$$

拟合两个常量增益：

$$
\hat\vartheta_e=\arg\min_{k_p\geq0,\,k_v\in\mathbb R}
\sum_k(y_k-X_k\vartheta)^2.
$$

没有自由截距，也没有目标搜索。求解先做列尺度归一化和最小二乘，再比较可行的内部解与 $k_p=0$ 的边界解。对有足够响应行的轨迹，计算 $s_e^2=\operatorname{SSE}_e/(n_e-2)$。它是当前约定的残差尺度估计；在约束、相关残差或模型失配下，不声称是严格无偏的噪声方差。

设训练数据有 $J$ 组，每组 $E_j$ 条轨迹，则

$$
\sigma_{base}=\max\!\left[
\sqrt{\frac1J\sum_{j=1}^{J}\frac1{E_j}\sum_{e\in j}s_e^2},
10^{-4}\ \mathrm{m/s}\right].
$$

每种响应时间分别标定；同一训练划分、同一响应时间的结果供三种目标表示复用。随后搜索

$$
(s_p,s_v)=r_p(0.3,1),\quad r_p\in[1,0.5,2],\qquad
\sigma=r_\sigma\sigma_{base},\quad r_\sigma\in[2,1,4].
$$

倍率作用于标准差，不是方差。每种表示、每种响应变体分别在九组候选中按**验证轨迹发布目标的全程 MAE**选择；$T_h$ 本轮不搜索。差异不超过 $10^{-6}$ m 时保留较早候选。选中后，用全部外层训练轨迹重估 $\sigma_{base}$，冻结配置，再回放外层测试轨迹。

上述训练步骤不等于在线时“先拟合真实目标再做估计”。测试时只有冻结的先验/噪声配置和不含目标的观测。实物 `final_config.yaml` 是另外在全部数据上选择的后续使用配置，不参与本批留出成绩。

## 9. 一帧计算流程与可解释范围

```text
首条有效记录：缓存人端速度，统计量为零，输出目标先验的点估计和摘要
以后每条有效记录：
    构造 d 和 z，更新 G、r、c、n
    对任意目标 g 解析计算条件增益后验及 log 边缘似然
    连续：在完整物理区间自适应积分；离散：在候选集合上归一化
    得到目标后验、分位数、联合矩
    根据 median / mean / mode 发布一个目标值
    保存统计量、配置和后验摘要
评分阶段：再接入真实目标，计算 MAE、RMSE、CRPS、覆盖率和区间宽度
```

后验表达的是给定先验、响应模型和冻结噪声尺度后的条件不确定性。弱行为增益、缺少激励、变化的人的策略以及模型失配都可能影响它；很窄的后验并不自动等于很小的真实目标误差。因此点误差与概率覆盖/CRPS需要分别检查。
