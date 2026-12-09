# 第九章 无约束优化算法

想让模型在训练集上的平均损失尽量小，已经算出了当前参数处的梯度。下一步该把参数往哪儿调，又该调多少？这两个问题必须分开：**朝下坡走，不等于迈多大一步都能下坡**。例如站在 $f(x)=x^2/2$ 的 $x=3$ 处，负梯度是 $-3$。乘以步长 $1$，恰好走到 $0$；乘以 $3$，却走到 $-6$，函数值反而变成原来的四倍。

本章先用两维问题学会选方向和步长，再比较四种构造方向的办法：只看当前斜率、直接利用曲率、根据前后两个梯度估计曲率，以及让新方向不破坏过去已做好的搜索。第一遍可以先读第 1–4 节，再手算第 5 节的 BFGS 和第 6 节的共轭梯度例题；标为「延伸」的推导可以回读。可用[第五章「矩阵微分」](../05-matrix-calculus/matrix-calculus.md)复习梯度和二阶近似，[第七章「最优化基本概念」](../07-optimization-basics/optimization-basics.md)复习迭代、停止和收敛速度，[第八章「最优化基础理论」](../08-optimization-theory/optimization-theory.md)复习下降方向、驻点与极小点的区别。

**记号约定**

| 记号 | 含义 |
| --- | --- |
| $f(\mathbf x)$、$\mathbf x^\star$ | 要在整个 $\mathbb R^n$ 上最小化的目标函数及其最优点；本章没有约束。 |
| $\mathbf x_k$、$\mathbf d_k$、$\alpha_k$ | 第 $k$ 步的起点、搜索方向、步长参数；从 $k=0$ 开始。$\alpha$ 读作 alpha。 |
| $\mathbf g_k=\nabla f(\mathbf x_k)$、$G_k=\nabla^2 f(\mathbf x_k)$ | 当前梯度和 Hessian 矩阵；$\mathbf g_k$ 不是约束函数。 |
| $\mathbf a^{\mathsf T}\mathbf b$、$\lVert\mathbf a\rVert$ | 普通数量积、欧氏长度；向量均为实列向量，梯度与变量同形。 |
| $A\succ0$、$I$ | $A$ 是对称正定矩阵，即任意非零 $\mathbf v$ 都有 $\mathbf v^{\mathsf T}A\mathbf v>0$；$I$ 是单位矩阵。 |

## 1. 一步怎么走：最速下降与线搜索

### 方向决定起步时会不会下降

**迭代**就是从一个初始点开始，反复用同一套规则生成新点。这里每一轮都先定箭头，再定沿箭头走多少：

$$
\mathbf x_{k+1}=\mathbf x_k+\alpha_k\mathbf d_k.
$$

真正的移动距离是 $\alpha_k\lVert\mathbf d_k\rVert$，不一定就是 $\alpha_k$。要比较起步时谁更陡，先把方向都缩放到长度为 $1$。函数可微时，沿单位方向 $\mathbf u$ 的起步斜率是 $\mathbf g_k^{\mathsf T}\mathbf u$：把各个坐标的变化按相应偏导数加权再相加。这个数量积等于梯度长度乘以两支箭头夹角的余弦；当 $\mathbf u$ 指向梯度的反方向时，余弦为 $-1$，斜率达到最小。因此在欧氏距离下，**最速下降方向**就是负梯度的方向。实际计算通常不把它归一化，而取

$$
\mathbf d_k=-\mathbf g_k,\qquad
\mathbf x_{k+1}=\mathbf x_k-\alpha_k\nabla f(\mathbf x_k).
$$

只要 $\mathbf g_k\ne\mathbf0$，就有 $\mathbf g_k^{\mathsf T}\mathbf d_k=-\lVert\mathbf g_k\rVert^2<0$，所以存在一段足够短的正步长使 $f$ 下降。**起步斜率最陡**只比较离脚下无限近的变化；它不表示这条射线一定最接近最优点，更不表示能直接走到最优点。

**最速下降法**也叫梯度下降法；使用完整目标的梯度时，也称全梯度下降。其步骤是：给定 $\mathbf x_0$ 和容许误差 $\varepsilon>0$（$\varepsilon$ 读作 epsilon），计算 $\mathbf g_k$；若 $\lVert\mathbf g_k\rVert\le\varepsilon$ 则停止，否则取 $\mathbf d_k=-\mathbf g_k$，在线搜索中选 $\alpha_k$，更新点，再进入下一轮。机器学习里常把这样的步长称为**学习率**。梯度小只表示接近一阶驻点条件，不保证当前点是局部最小值；若连着两步变化很小，也可能仅仅是步长太小。实践中还常设迭代上限，并区分是达到误差阈值还是用完预算。

### 精确线搜索：在一条射线上求最小值

方向定了以后，原来要同时选 $n$ 个坐标的问题，变成只选一个参数。把这条射线上的函数值记成 $\phi(\alpha)=f(\mathbf x_k+\alpha\mathbf d_k)$（$\phi$ 读作 phi）。**精确线搜索**在可取的正向参数里选一个使它最小的值：

$$
\alpha_k\in\operatorname*{arg\,min}_{\alpha\ge0}\phi(\alpha).
$$

$\operatorname{arg\,min}$ 指使函数取到最小值的参数，不是最小函数值。若最小值在内部 $\alpha_k>0$ 取得，由一元导数和链式法则，

$$
0=\phi'(\alpha_k)=\nabla f(\mathbf x_{k+1})^{\mathsf T}\mathbf d_k.
$$

新点的梯度与刚才的方向垂直：沿刚才那条直线，一阶上已经没有下降余地。一般函数中，导数为零只是内部极小的必要条件；射线上的最小值也可能根本取不到。例如 $f(x)=e^{-x}$，从 $0$ 向右越走越低，却没有有限的最优步长。另一方面，若允许 $\alpha=0$ 且最小值确实取得，精确线搜索不会让函数值升高；如果方向不是下降方向，选中的也可能就是 $0$，算法原地不动。

### 正定二次函数：步长可以直接算

考虑一个在不同方向上弯曲程度不同的碗：

$$
f(\mathbf x)=\tfrac12\mathbf x^{\mathsf T}A\mathbf x+\mathbf b^{\mathsf T}\mathbf x+c,\qquad A\succ0.
$$

二次项可带有不同坐标的乘积，例如两维中的 $x_1x_2$。梯度是 $A\mathbf x+\mathbf b$，所以梯度算式也是一组线性方程。对任意非零方向代入直线，得到

$$
\phi(\alpha)=f(\mathbf x_k)+\alpha\mathbf g_k^{\mathsf T}\mathbf d_k
  +\tfrac12\alpha^2\mathbf d_k^{\mathsf T}A\mathbf d_k.
$$

最后一项的二次系数为正，这条剖面一定是开口向上的抛物线。如果 $\mathbf g_k^{\mathsf T}\mathbf d_k<0$，令导数为零即得唯一正步长；反之，这条射线的最优步长为 $0$。对下降方向和最速下降方向，步长分别是

$$
\alpha_k=-\frac{\mathbf g_k^{\mathsf T}\mathbf d_k}{\mathbf d_k^{\mathsf T}A\mathbf d_k},
\qquad
\alpha_k^{\text{最速下降}}=\frac{\lVert\mathbf g_k\rVert^2}{\mathbf g_k^{\mathsf T}A\mathbf g_k}.
$$

**例 1：每一步都在线上走到最低，为什么还是走不完？** 取 $f(x_1,x_2)=x_1^2/2+x_2^2$，起点 $\mathbf x_0=(2,1)^{\mathsf T}$。梯度为 $(x_1,2x_2)^{\mathsf T}$，所以第一步取 $\mathbf d_0=(-2,-2)^{\mathsf T}$。沿这条线，

$$
\phi(\alpha)=f(2-2\alpha,1-2\alpha)=2(1-\alpha)^2+(1-2\alpha)^2.
$$

令 $\phi'(\alpha)=12\alpha-8=0$，得 $\alpha_0=2/3$，于是 $\mathbf x_1=(2/3,-1/3)^{\mathsf T}$。新梯度 $(2/3,-2/3)^{\mathsf T}$ 果然与 $\mathbf d_0$ 垂直，但还没有归零。

| 步后状态 $k$ | 到达该点所用步长 $\alpha_{k-1}$ | $\mathbf x_k^{\mathsf T}$ | $\lVert\mathbf g_k\rVert$ | $f(\mathbf x_k)$ |
| --- | --- | --- | --- | --- |
| 0 | — | $(2,1)$ | $2\sqrt2$ | $3$ |
| 1 | $2/3$ | $(2/3,-1/3)$ | $2\sqrt2/3$ | $1/3$ |
| 2 | $2/3$ | $(2/9,1/9)$ | $2\sqrt2/9$ | $1/27$ |
| 3 | $2/3$ | $(2/27,-1/27)$ | $2\sqrt2/27$ | $1/243$ |

每一步中两个梯度分量的绝对值相等，所以步长公式给出的比值始终是 $2/3$。代回更新式，第一个坐标每次乘 $1/3$，第二个每次乘 $-1/3$。于是 $\mathbf x_k=3^{-k}(2,(-1)^k)^{\mathsf T}$，位置误差每步缩小到原来的 $1/3$，这是**线性收敛**。函数值每步缩小到原来的 $1/9$，但任何有限步的点都不是原点。这不是说最速下降法永远不能有限步到达：例如 $A$ 是单位矩阵时，精确线搜索一步就到最优点。

**图例：横向走得慢，纵向来回折返。** 改用 $f(x_1,x_2)=(x_1^2+4x_2^2)/2$，从 $(4,1)^{\mathsf T}$ 出发。第一步梯度为 $(4,4)^{\mathsf T}$，步长为 $32/80=0.4$，得到 $(2.4,-0.6)^{\mathsf T}$；第二步梯度为 $(2.4,-2.4)^{\mathsf T}$，两个分量的绝对值仍然相等，步长还是 $0.4$，得到 $(1.44,0.36)^{\mathsf T}$。

![同一个二次函数上最速下降的折线与牛顿法的单步路径](images/descent-steps.svg)

先看椭圆：每一条曲线上的点有同一个函数值，越靠内圈函数值越低。再从 $(4,1)$ 沿最速下降的折线读：两次线搜索都找到各自直线上的最低点，纵坐标却先由正变负，再由负变正。最后读从同一起点直接通往原点的牛顿步；它没有沿第一条负梯度方向走，而是利用两个坐标方向上的曲率区别。第 3 节会算出这支箭头。

### 延伸：不必找到线上最低点

一般目标的线搜索也是一个优化问题。若每一步都花许多次函数和梯度计算求出射线最低点，整个算法可能反而更慢。**非精确线搜索**只要找到一个足够好的步长。以下记 $m_0=\phi'(0)<0$，比较实际的下降量和当前斜率预测的下降量：

| 判据 | 条件 | 控制什么 |
| --- | --- | --- |
| Armijo | $\phi(\alpha)\le\phi(0)+c_1\alpha m_0$，$0<c_1<1$ | 至少兑现一小部分预测的下降量。 |
| Goldstein | $\phi(0)+(1-c)\alpha m_0\le\phi(\alpha)\le\phi(0)+c\alpha m_0$，$0<c<1/2$ | 上界要求充分下降，下界排除过短的步子。 |
| Wolfe–Powell（Wolfe） | Armijo 加 $\phi'(\alpha)\ge c_2m_0$，$0<c_1<c_2<1$ | 要求新的斜率明显不像起点那样负，以免停在仍很陡的地方。 |
| 强 Wolfe | Armijo 加 $\lvert\phi'(\alpha)\rvert\le c_2\lvert m_0\rvert$ | 还限制越过谷底后出现过大的正斜率。 |

用 Armijo 做**回溯线搜索**时，先试一个步长（例如 $1$）；不满足就乘一个固定的缩短因子（例如 $1/2$），直到满足。因为 $\phi(\alpha)=\phi(0)+\alpha m_0$ 加上比 $\alpha$ 更小一阶的误差，$m_0<0$ 时足够小的正步长必会通过。注意这是「能找到下降步」的结论，不是「任何步长序列都会收敛到最优点」的结论。对开篇的 $f(x)=x^2/2$，固定步长 $\alpha$ 使 $x_{k+1}=(1-\alpha)x_k$；从非零点出发，只有 $0<\alpha<2$ 才收敛。$\alpha=2$ 会等幅来回跳，$\alpha>2$ 则振幅不断增大。

### 自测

1. 在例 1 的终点 $\mathbf x_1$，梯度与第一步方向正交。这能证明 $\mathbf x_1$ 是整个平面上的极小点吗？
2. 对 $f(x)=x^2/2$，比较固定步长 $0.01$ 和 $1.5$ 从非零点出发的行为：哪个每一步不换号？哪个更快缩小误差？

<details><summary>思路与答案</summary>

1. 不能。这里只消除了第一条直线上的一阶变化，梯度 $(2/3,-2/3)^{\mathsf T}$ 还不为零；沿它的反向仍能下降。
2. $\alpha=0.01$ 时每次乘 $0.99$，不换号。$\alpha=1.5$ 时每次乘 $-0.5$，虽然越过原点，却每次把误差减半，因而更快。越过极小点不等于发散。

</details>

## 2. 模型训练：全梯度、随机梯度和小批量

有 $N$ 条训练样本时，不妨先把每条样本的预测误差写成一个损失 $\ell_i(\mathbf w)$，其中 $\mathbf w$ 是待训练的参数。全体样本给参数的总评分通常取平均值：

$$
F(\mathbf w)=\frac1N\sum_{i=1}^N\ell_i(\mathbf w),\qquad
\nabla F(\mathbf w)=\frac1N\sum_{i=1}^N\nabla\ell_i(\mathbf w).
$$

$\sum$ 表示逐项相加。先求平均再求导，和先求每项的导数再取平均相同。问题在于：如果每次移动都要拿全部样本算一遍梯度，就要等完整遍历一次数据后才能更新。

**随机梯度下降**（Stochastic Gradient Descent，SGD）每次只随机取一个样本 $i_k$。**小批量随机梯度下降**每次取一批 $\mathcal B_k$，用该批梯度的平均值。$|\mathcal B_k|$ 是批内样本数，$\eta_k$（eta）是学习率。两种更新分别为

$$
\begin{aligned}
\mathbf w_{k+1}&=\mathbf w_k-\eta_k\nabla\ell_{i_k}(\mathbf w_k),\\
\mathbf w_{k+1}&=\mathbf w_k-\eta_k\frac1{|\mathcal B_k|}\sum_{i\in\mathcal B_k}\nabla\ell_i(\mathbf w_k).
\end{aligned}
$$

**易混淆点：同一处的梯度估计，可能指向不同方向。** 例如只有两个样本，损失分别为 $w^2/2$、$(w-2)^2/2$。在 $w=1$ 处，全梯度是 $(1-1)/2=0$；抽第一个样本便往左走 $\eta_k$，抽第二个则往右走 $\eta_k$；若整批选两个样本就不动。一个方向平均起来正确，不等于每次抽到的方向都正确，更不意味着每一步都会降低完整损失。

| 每次用的数据 | 计算的样本梯度数 | 估计的波动 |
| --- | --- | --- |
| 全部样本 | $N$ | 同一个点的全梯度不随抽样波动。 |
| 单个随机样本 | $1$ | 通常波动较大，但很快就能做一次更新。 |
| 大小为 $m$ 的小批量 | $m$ | 均匀随机取样时，平均多个样本通常更稳定，也便于并行计算。 |

这张表数的是样本梯度，不是运行时间；内存读取、并行程度都会影响实际耗时。按样本计算量比较，小批量每步约是全梯度的 $m/N$，单样本约为 $1/N$，但达到同一精度所需的步数未必相同。工程中常把数据打乱后分批，依次处理；一遍数据用完再打乱。这样做时，相邻小批不是彼此独立的随机样本。

### 延伸：平均方向正确，不等于迭代一定收敛

若每轮在给定当前参数的条件下重新均匀抽一个样本，则期望（按抽样概率取平均）满足

$$
\mathbb E[\nabla\ell_{i_k}(\mathbf w_k)\mid\mathbf w_k]=\nabla F(\mathbf w_k).
$$

均匀抽取一个小批时，批平均梯度也有相同的条件期望。独立有放回抽取 $m$ 次时，平均梯度在任意固定坐标上的方差（衡量与平均值的平方偏离）是单样本的 $1/m$；均匀无放回抽一批时也不会比独立有放回抽取更大。若按固定次序轮换数据，或同一遍中从剩余样本继续取批，就不能直接把条件下的平均梯度等同于整个训练集的梯度。

收敛还取决于目标、抽样和学习率。例如 $F$ 光滑且强凸（曲率有统一的正下界），梯度变化率有统一上界，随机梯度条件无偏且条件方差有界时，可以在适当的递减学习率下得到以概率 $1$ 收敛到最优点的结论。一类条件是 $\sum_k\eta_k=\infty$、$\sum_k\eta_k^2<\infty$，例如 $\eta_k=1/(k+1)$：总的移动机会不能太少，噪声造成的累积平方影响又必须可控。固定学习率通常会在最优点附近继续波动；没有凸性时也不能由无偏性推出会到全局最优点。

### 自测

1. 上述两样本例子在 $w=1$ 时，单样本 SGD 以相同概率抽两条数据之一。取 $\eta_k=0.1$，下一步可能在哪？这一步的完整损失会降吗？

<details><summary>思路与答案</summary>

1. 下一点为 $0.9$ 或 $1.1$；完整损失是 $F(w)=\tfrac12(w-1)^2+\tfrac12$，因此两种情况下都从 $0.5$ 升到 $0.505$。估计无偏并不意味着每步都下降。

</details>

## 3. 牛顿法：先用一个二次函数描述脚下的地形

最速下降只看脚下的坡度。若两个方向同样陡，一个方向的坡很快变平，另一个要走很远才变平，就不应沿两个方向移动同样多。为看出这种区别，把梯度的各个分量对坐标再求一次导数，得到 **Hessian 矩阵** $G_k$；它描述梯度怎样随位置改变，也就是二阶曲率信息。

在 $\mathbf x_k$ 附近，设位移是 $\mathbf s$。用二阶 Taylor 近似，把实际目标替换成局部的二次模型

$$
q_k(\mathbf s)=f(\mathbf x_k)+\mathbf g_k^{\mathsf T}\mathbf s+\tfrac12\mathbf s^{\mathsf T}G_k\mathbf s.
$$

为了找这张近似地形的最低点，令对 $\mathbf s$ 的梯度 $\mathbf g_k+G_k\mathbf s$ 为零。于是得到**牛顿方程** $G_k\mathbf d_k=-\mathbf g_k$。若 $G_k$ 可逆，唯一解叫**牛顿方向**，写成 $\mathbf d_k=-G_k^{-1}\mathbf g_k$；程序通常直接解方程，不显式构造逆。纯牛顿法取 $\alpha_k=1$：给定起点和精度，每轮在梯度不过关时解方程，令 $\mathbf x_{k+1}=\mathbf x_k+\mathbf d_k$，随后重新计算梯度及 Hessian。

**易混淆点：可逆只保证方程有唯一解，正定才保证二次模型有唯一最低点。** 若 $G_k\succ0$ 且梯度不为零，

$$
\mathbf g_k^{\mathsf T}\mathbf d_k=-\mathbf d_k^{\mathsf T}G_k\mathbf d_k<0.
$$

因此它至少是个下降方向。若 Hessian 不定（有些方向向上弯，有些方向向下弯），解可能只是模型的鞍点；若 Hessian 奇异，牛顿方程可能无解，也可能有无穷多解，标准公式不能给出唯一的一步。

### 正定二次函数为什么一步就能求解

若目标本身是正定二次函数，则 $q_k$ 不是近似，而是完全相同的函数，只是把坐标原点移到了当前点。此时 $G_k=A$，牛顿方程变成 $A(\mathbf x_k+\mathbf d_k)+\mathbf b=\mathbf0$。新点正是梯度为零的点，也是整个二次碗的唯一最低点。

图例中的 $G_k$ 始终是对角线上为 $1,4$ 的矩阵。起点梯度 $(4,4)^{\mathsf T}$ 两个分量一样大，牛顿方程却分别给出 $d_1=-4$、$4d_2=-4$，即 $\mathbf d_0=(-4,-1)^{\mathsf T}$。曲率大的纵向只需走 $1$ 个单位，曲率小的横向需要走 $4$ 个单位；单位步长恰好到原点。

**例 2：坐标有交叉项时，也可以按同一组方程解。** 设

$$
f(x_1,x_2)=x_1^2+x_2^2+x_1x_2+2x_1-3x_2,\qquad
\mathbf x_0=(0,0)^{\mathsf T}.
$$

其梯度为 $(2x_1+x_2+2,\ x_1+2x_2-3)^{\mathsf T}$，Hessian 为 $\begin{pmatrix}2&1\\1&2\end{pmatrix}$。相应二次型 $2u^2+2uv+2v^2=u^2+v^2+(u+v)^2$ 对任意非零 $(u,v)$ 都为正。第一轮解 $2d_1+d_2=-2$、$d_1+2d_2=3$，得 $\mathbf x_1=\mathbf d_0=(-7/3,8/3)^{\mathsf T}$；代回梯度两个分量均为零，这就是唯一全局最优点。

### 例 3：换起点，可能出现三种完全不同的结果

考虑 $f(x_1,x_2)=4x_1^2+x_2^2-x_1^2x_2=(4-x_2)x_1^2+x_2^2$。先留意：沿 $x_2=5$ 增大 $|x_1|$，函数值 $25-x_1^2$ 没有下界，所以不能把某个驻点叫作全局最优点。各轮需要代入的导数为

$$
\nabla f(\mathbf x)=\begin{pmatrix}(8-2x_2)x_1\\2x_2-x_1^2\end{pmatrix},\qquad
\nabla^2 f(\mathbf x)=\begin{pmatrix}8-2x_2&-2x_1\\-2x_1&2\end{pmatrix}.
$$

取 $\varepsilon=10^{-3}$。从 $\mathbf x_A=(1,1)^{\mathsf T}$ 出发，初始梯度为 $(6,1)^{\mathsf T}$，Hessian 对角线为 $6,2$，非对角元为 $-2$；代入方程得 $\mathbf d_0=(-7/4,-9/4)^{\mathsf T}$。起步斜率 $\mathbf g_0^{\mathsf T}\mathbf d_0=-51/4$，确实向下；整步走完，函数值却上升。以下各轮都从上一轮未舍入的数值计算：

| $k$ | $\mathbf x_k^{\mathsf T}$（约） | $f(\mathbf x_k)$（约） | $\mathbf g_k^{\mathsf T}$（约） | $\lVert\mathbf g_k\rVert$（约） |
| --- | --- | --- | --- | --- |
| 0 | $(1,1)$ | $4$ | $(6,1)$ | $6.08276$ |
| 1 | $(-0.75,-1.25)$ | $4.515625$ | $(-7.875,-3.0625)$ | $8.44953$ |
| 2 | $(-0.155,-0.165)$ | $0.127289$ | $(-1.29115,-0.354025)$ | $1.33881$ |
| 3 | $(-0.00572644,-0.01112490)$ | $2.5530\times10^{-4}$ | $(-0.045939,-0.022283)$ | $0.051058$ |
| 4 | $(-1.5859,-1.6305)\times10^{-5}$ | $1.2719\times10^{-9}$ | $(-1.2687,-0.3261)\times10^{-4}$ | $1.3100\times10^{-4}$ |

第四步后满足停止准则，点已接近原点。原点的 Hessian 对角线是 $8,2$，非对角元为 $0$，所以原点是严格局部极小点。表中的「停止」不是数学上恰好到达原点。

从 $\mathbf x_B=(3,4)^{\mathsf T}$ 出发时，第二坐标会一直等于 $4$。牛顿方程的第一行是 $-2x_1d_2=0$，迫使 $d_2=0$；第二行给出更新 $x_{1,\mathrm{new}}=(x_1+8/x_1)/2$。因此第一坐标依次为 $3,17/6,577/204$，趋向 $2\sqrt2$。梯度第一分量恒为 $0$，第二分量依次为 $-1,-1/36,-1/41616$；两步后梯度范数已小于 $10^{-3}$，但三处的函数值都为 $16$。在极限点 $(2\sqrt2,4)^{\mathsf T}$，梯度为零而 Hessian 行列式是 $-32$，两个特征值一正一负。这是**鞍点**：沿不同方向试探，既有比它高的点也有比它低的点。

从 $\mathbf x_C=(2,0)^{\mathsf T}$ 出发时，Hessian 为 $\begin{pmatrix}8&-4\\-4&2\end{pmatrix}$，右端 $-\mathbf g_0=(-16,4)^{\mathsf T}$。矩阵第二行是第一行的 $-1/2$，右端却没有这个比例（$-16$ 的 $-1/2$ 是 $8$，不是 $4$）。因此这一次不只是矩阵奇异，方程还确实无解。

### 延伸：二阶收敛是局部结论

设 $\mathbf x^\star$ 是一个梯度为零且 Hessian 正定的点，并且附近的 Hessian 变化满足 Lipschitz 条件，即两处 Hessian 的差不超过某个常数乘两点距离。这样，在足够小的邻域里，Hessian 可逆且逆矩阵不会任意大；在 $\mathbf x_k$ 处用梯度的线性近似预测 $\mathbf x^\star$ 的零梯度时，余差至多是距离的平方乘常数。牛顿步恰好把这份线性近似置零；把余差乘以 $G_k^{-1}$，便得到位置误差估计

$$
\lVert\mathbf x_{k+1}-\mathbf x^\star\rVert\le C\lVert\mathbf x_k-\mathbf x^\star\rVert^2,
$$

其中 $C$ 与该邻域的曲率界有关，$\mathbf x_0$ 必须足够近。这叫**二阶收敛**。它与**二次目标上的有限步终止**不同：一般函数即使误差每步近似平方，也可以在每个有限步都仍有误差。牛顿法另一个限制是代价：密集 Hessian 存储有 $n^2$ 个量级的元素，常规密集直接解方程的运算量为 $O(n^3)$，此外还要算梯度和 Hessian；$O$ 表示随维度增大时的数量级，不是对所有目标的实际计时。

### 自测

1. 对 $f(x)=-x^2/2$，从 $x=1$ 求牛顿步。Hessian 可逆吗？得到的是下降方向吗？
2. 为什么例 3 的 A 起点不能用「Hessian 正定」来证明第一步函数值下降？

<details><summary>思路与答案</summary>

1. $f'(1)=-1$、$f''(1)=-1$，所以 Hessian 可逆，牛顿方向为 $-1$，但起步斜率 $(-1)(-1)=1>0$。它走向的是极大点 $0$。
2. 正定只保证初始方向的斜率为负，也就是足够小的正步长能下降。例 3 的二次模型遗漏了三次项，走完整步时，三次项已经足以逆转下降。

</details>

## 4. 阻尼牛顿法：曲率仍决定方向，走多远另问目标函数

上例 A 不需要换方向就能避免第一步升高：先沿牛顿方向试走，把过大的步长缩短即可。**阻尼牛顿法**保留 $G_k\mathbf d_k=-\mathbf g_k$，但不预先把 $\alpha_k$ 定死为 $1$。给定起点和精度，每轮先查梯度范数；若还没有达到阈值，解牛顿方程，沿 $\mathbf d_k$ 做线搜索，再更新 $\mathbf x_{k+1}=\mathbf x_k+\alpha_k\mathbf d_k$。在线上最低点存在、而且线搜索成本可接受时，可以选 $\alpha_k\in\operatorname*{arg\,min}_{\alpha\ge0}f(\mathbf x_k+\alpha\mathbf d_k)$；实际常用 Armijo 回溯或其他非精确判据。

**用例 3 的 A 起点比较。** 第一轮的实际剖面为

$$
\phi(\alpha)=(3+9\alpha/4)(1-7\alpha/4)^2+(1-9\alpha/4)^2
 =4-\tfrac{51}{4}\alpha+\tfrac{51}{8}\alpha^2+\tfrac{441}{64}\alpha^3.
$$

求导并取正根得到 $\alpha_0\approx0.53534243$。它既是全射线上的最小点，也是区间 $[0,1]$ 上的最小点；第一步只走了约一半，$f$ 由 $4$ 降到约 $0.0585963$，对照纯牛顿步的 $4.515625$。

接下来不能照搬全射线精确搜索：第二轮的牛顿方向约为 $(-0.060106,0.202719)^{\mathsf T}$。沿它作 $\phi(\alpha)$，三次项系数是 $-d_1^2d_2<0$，故 $\alpha\to+\infty$ 时函数值趋于 $-\infty$，全射线上不存在最优步长。为做同一个局部最小化实验，下面**每一步都在 $0\le\alpha\le1$ 内**选函数值最小的步长；这叫对限定区间作精确线搜索，不等于求整条射线的最小值。限制的是一轮允许走的距离，不是给原优化问题加约束。

| $k$ | 到达该点的步长 | $\mathbf x_k^{\mathsf T}$（约） | $f(\mathbf x_k)$（约） | $\lVert\mathbf g_k\rVert$（约） |
| --- | --- | --- | --- | --- |
| 0 | — | $(1,1)$ | $4$ | $6.08276$ |
| 1 | $0.53534243$ | $(0.06315075,-0.20452047)$ | $0.0585963$ | $0.672751$ |
| 2 | $1$ | $(0.00304478,-0.00180173)$ | $4.03457\times10^{-5}$ | $0.0246355$ |
| 3 | $1$ | $(1.3673,-4.6312)\times10^{-6}$ | $2.8926\times10^{-11}$ | $1.4333\times10^{-5}$ |

后两轮可用同一种算法重算：对方向 $(d_1,d_2)^{\mathsf T}$，剖面导数是 $\mathbf g_k^{\mathsf T}\mathbf d_k+\alpha\mathbf d_k^{\mathsf T}G_k\mathbf d_k-3\alpha^2 d_1^2d_2$。两轮最先出现的正根分别约为 $1.01976$ 和 $1.00062$，都在试探区间右侧，所以取端点 $1$。第三步满足 $10^{-3}$ 的停止阈值，而不是梯度精确等于零。这次比纯牛顿法少用一步，但没有「加了线搜索，每个问题都更少步」的承诺。

### 延伸：线搜索能修步长，不能修一个坏方向

若 $G_k$ 奇异，依然可能解不出方向；若 $G_k$ 不定，方向可能起步就上坡，回溯把步长减得再小也不会满足下降要求。实际的保护办法包括改用负梯度，或给 Hessian 加上足够大的正数倍单位矩阵，使修改后的矩阵正定。这时改的是找方向所用的模型，不是在原目标里增加一项惩罚。阻尼也没有免掉计算 Hessian 和解线性方程的成本。

可给出一个有条件的全局收敛例子：若二阶连续可微的 $f$ 在任意位置的 Hessian 特征值都处在固定的 $[m,M]$ 内，$0<m\le M<\infty$，从步长 $1$ 开始作 Armijo 回溯即可从任意起点收敛到唯一最小点。原因是牛顿方向始终下降，斜率和方向长度分别满足 $-\mathbf g_k^{\mathsf T}\mathbf d_k\ge \lVert\mathbf g_k\rVert^2/M$、$-\mathbf g_k^{\mathsf T}\mathbf d_k\ge m\lVert\mathbf d_k\rVert^2$；上曲率界使 $f(\mathbf x_k+\alpha\mathbf d_k)$ 至多比线性预测多 $M\alpha^2\lVert\mathbf d_k\rVert^2/2$。合起来，回溯接受的步长有统一正下界，每轮至少下降一个固定常数倍的梯度范数平方。目标有下界，所以梯度趋于零；下曲率界再把这一点转成位置趋向最优点。若在解附近还有上一节的局部光滑条件，且 Armijo 常数 $c_1<1/2$，近解时二次模型预测的单位步下降约为 $-\mathbf g_k^{\mathsf T}\mathbf d_k/2$，会最终接受单位步，从而恢复局部二阶收敛。一般非凸问题没有这些保证；「全局收敛」也要先说明结论是从任意起点到驻点，还是到唯一全局最优点。

### 自测

1. 如果 $\mathbf g_k^{\mathsf T}\mathbf d_k>0$，解释为什么单纯缩短步长不是可靠补救。

<details><summary>思路与答案</summary>

1. 沿该方向的起步斜率为正，所有充分小的正步长都会使目标上升。某个大步或许碰巧能落到另一处低谷，但回溯不会因此得到通用保证；应先改成下降方向。

</details>

## 5. 拟牛顿法：从两次梯度反推沿途曲率

牛顿法想知道 $G_k$ 如何作用在各种方向上，但计算整张 Hessian 代价很高。已经走过的一步却提供了一条线索：知道移动了多少，也知道梯度变了多少。若以 $\mathbf x_{k+1}$ 为中心对梯度作一阶近似，则

$$
\nabla f(\mathbf x_k)\approx\nabla f(\mathbf x_{k+1})
 +\nabla^2f(\mathbf x_{k+1})(\mathbf x_k-\mathbf x_{k+1}).
$$

记位移 $\mathbf s_k=\mathbf x_{k+1}-\mathbf x_k$、梯度差 $\mathbf y_k=\mathbf g_{k+1}-\mathbf g_k$，就有 $\nabla^2f(\mathbf x_{k+1})\mathbf s_k\approx\mathbf y_k$。若目标是二次函数，Hessian 恒为 $A$，这条关系就是准确的 $A\mathbf s_k=\mathbf y_k$。**拟牛顿法**不用真实 Hessian，而要求下一轮的矩阵近似至少能复现这一条关系，得到**拟牛顿方程**：

$$
B_{k+1}\mathbf s_k=\mathbf y_k,\qquad
H_{k+1}\mathbf y_k=\mathbf s_k.
$$

**易混淆点：$B_k$ 近似 Hessian，$H_k$ 近似 Hessian 的逆。** 前者把位移映成梯度差；后者做反向转换。若两者互逆，上面两种方程等价。通常直接维护 $H_k$，便可取 $\mathbf d_k=-H_k\mathbf g_k$，不用每一轮重新求逆。初始取 $H_0=I$ 时第一步就是最速下降。每轮检查梯度范数，按当前近似选方向，在线搜索中选步长；走完再用新的 $\mathbf s_k,\mathbf y_k$ 计算 $H_{k+1}$，回到下一轮。只要 $H_k\succ0$，非零梯度处就有 $\mathbf g_k^{\mathsf T}\mathbf d_k=-\mathbf g_k^{\mathsf T}H_k\mathbf g_k<0$。

一对位移和梯度差只要求矩阵把**一个**向量映对。在 $n>1$ 时，$n$ 条方程不足以决定对称矩阵的 $n(n+1)/2$ 个独立元素；例如两维中，若 $H_{k+1}(1,0)^{\mathsf T}=(2,1)^{\mathsf T}$，只确定了矩阵的第一列和第一行，右下角可以另选。这就是为什么同一拟牛顿方程会产生不同的校正公式。

### 延伸：从秩 1 到 DFP、BFGS 与 Broyden 族

下面的式子只推一轮，省略 $\mathbf s_k,\mathbf y_k$ 的下标，写成 $\mathbf s,\mathbf y$。两个列向量构成的外积 $\mathbf u\mathbf v^{\mathsf T}$ 把任意输入映到 $\mathbf u$ 所在的直线上，所以最多只有秩 1；两项相加最多秩 2。「秩 2 校正」说的是**矩阵改变量**的秩，不是说更新后的近似只能在两个方向上起作用。

**对称秩 1 校正（SR1）。** 令 $H_{k+1}=H_k+\gamma\mathbf u\mathbf u^{\mathsf T}$，$\gamma$ 读作 gamma。代入拟牛顿方程，要求 $\gamma(\mathbf u^{\mathsf T}\mathbf y)\mathbf u=\mathbf s-H_k\mathbf y$。记右端为 $\mathbf r$，取 $\mathbf u=\mathbf r$ 即得

$$
H_{k+1}=H_k+\frac{(\mathbf s-H_k\mathbf y)(\mathbf s-H_k\mathbf y)^{\mathsf T}}
 { (\mathbf s-H_k\mathbf y)^{\mathsf T}\mathbf y}.
$$

若 $\mathbf r=\mathbf0$，原矩阵已满足本步方程，无需更新；若 $\mathbf r\ne\mathbf0$ 却有 $\mathbf r^{\mathsf T}\mathbf y=0$，这个形式无解。即使分母非零，太接近零也会放大误差。更新也不保证正定，例如 $H_k=I$、$\mathbf y=(1,0)^{\mathsf T}$、$\mathbf s=(1,1)^{\mathsf T}$ 时分母就是零；另取 $\mathbf s=(1/2,1)^{\mathsf T}$，虽然 $\mathbf s^{\mathsf T}\mathbf y=1/2>0$，更新后矩阵右下角变成 $1-2=-1$，因而不再正定。

**DFP 校正。** 现在允许两项改动，取 $\mathbf u=\mathbf s$、$\mathbf v=H_k\mathbf y$。让第一项乘以 $\mathbf y$ 时产生 $\mathbf s$，第二项乘以 $\mathbf y$ 时消掉原来的 $H_k\mathbf y$，便得到

$$
H_{k+1}^{\mathrm{DFP}}=H_k+
 \frac{\mathbf s\mathbf s^{\mathsf T}}{\mathbf s^{\mathsf T}\mathbf y}
 -\frac{H_k\mathbf y\mathbf y^{\mathsf T}H_k}{\mathbf y^{\mathsf T}H_k\mathbf y}.
$$

若 $H_k\succ0$ 且 $\mathbf s^{\mathsf T}\mathbf y>0$，修正后仍正定。对任意非零 $\mathbf v$，原二次型减去最后一项后的值是 $\mathbf v^{\mathsf T}H_k\mathbf v-(\mathbf v^{\mathsf T}H_k\mathbf y)^2/(\mathbf y^{\mathsf T}H_k\mathbf y)$，由 $H_k$ 加权的柯西–施瓦茨不等式，它非负，仅在 $\mathbf v$ 与 $\mathbf y$ 成比例时为零。这时第一项校正的二次型 $(\mathbf s^{\mathsf T}\mathbf v)^2/(\mathbf s^{\mathsf T}\mathbf y)$ 为正，补上了缺口。

**BFGS 校正。** 交换「位移」和「梯度差」的角色，在 $B_k$ 上做类似的两项更新。先让其中一项乘以 $\mathbf s$ 后得到 $\mathbf y$，再减掉原来的 $B_k\mathbf s$：

$$
B_{k+1}^{\mathrm{BFGS}}=B_k+\frac{\mathbf y\mathbf y^{\mathsf T}}{\mathbf y^{\mathsf T}\mathbf s}
 -\frac{B_k\mathbf s\mathbf s^{\mathsf T}B_k}{\mathbf s^{\mathsf T}B_k\mathbf s}.
$$

把结果改写成逆矩阵更新，可以用第 2 章的低秩求逆思想；为看清两边为何等价，记 $a=\mathbf s^{\mathsf T}\mathbf y$、$P=I-\mathbf s\mathbf y^{\mathsf T}/a$，考虑下面的公式：

$$
H_{k+1}^{\mathrm{BFGS}}
 =\Bigl(I-\frac{\mathbf s\mathbf y^{\mathsf T}}{a}\Bigr)H_k
    \Bigl(I-\frac{\mathbf y\mathbf s^{\mathsf T}}{a}\Bigr)
  +\frac{\mathbf s\mathbf s^{\mathsf T}}{a}
 =P H_kP^{\mathsf T}+\frac{\mathbf s\mathbf s^{\mathsf T}}a.
$$

验证时，利用 $B_{k+1}\mathbf s=\mathbf y$ 可知 $B_{k+1}P$ 等于 $B_k$ 减去 $B_k$ 公式里的秩 1 减项；再右乘 $H_k$ 得 $I-B_k\mathbf s\mathbf s^{\mathsf T}/(\mathbf s^{\mathsf T}B_k\mathbf s)$。因为 $\mathbf s^{\mathsf T}P^{\mathsf T}=\mathbf0^{\mathsf T}$，继续右乘 $P^{\mathsf T}$ 只剩 $P^{\mathsf T}$，再加上 $B_{k+1}\mathbf s\mathbf s^{\mathsf T}/a$ 就是 $I$。这也是实际计算不需构造 $B_{k+1}^{-1}$ 的原因。对非零 $\mathbf v$，若 $\mathbf s^{\mathsf T}\mathbf v\ne0$，更新式最后一项的二次型为正；若 $\mathbf s^{\mathsf T}\mathbf v=0$，则 $P^{\mathsf T}\mathbf v=\mathbf v$，第一项为正。因此在 $H_k\succ0$、$a>0$ 时，新矩阵也正定。

这两种校正有**对偶关系**：把逆形式 DFP 中的 $(H_k,\mathbf s,\mathbf y)$ 换成 $(B_k,\mathbf y,\mathbf s)$，就得到 Hessian 形式的 BFGS。反过来，把逆形式 BFGS 中的这三项作同样的交换，得到 Hessian 形式的 DFP：

$$
B_{k+1}^{\mathrm{DFP}}
 =\Bigl(I-\frac{\mathbf y\mathbf s^{\mathsf T}}a\Bigr)B_k
    \Bigl(I-\frac{\mathbf s\mathbf y^{\mathsf T}}a\Bigr)+\frac{\mathbf y\mathbf y^{\mathsf T}}a.
$$

如何取得 $a>0$？正定二次函数上 $\mathbf y=A\mathbf s$，非零位移自动给出 $a>0$。一般函数若用下降方向及 Wolfe 线搜索，则

$$
\mathbf s^{\mathsf T}\mathbf y=\alpha\bigl(\phi'(\alpha)-\phi'(0)\bigr)
 \ge\alpha(c_2-1)\phi'(0)>0.
$$

单用 Armijo 不保证这一点。若曲率条件不满足，不能直接声称 DFP 或 BFGS 保持正定；实践中可采用有曲率保护的线搜索，也可跳过或修改不合适的更新。BFGS 在合适的非精确线搜索下通常比 DFP 更稳健，因而更常用，并不是说它对任意初值、步长或目标都必然稳定。

**Broyden 族。** 可以在两个逆形式更新之间插值，得到一族公式：

$$
H_{k+1}^{(\varphi)}=(1-\varphi)H_{k+1}^{\mathrm{DFP}}
   +\varphi H_{k+1}^{\mathrm{BFGS}}.
$$

$\varphi$ 也读作 phi，这里是插值参数，不是线搜索的剖面函数。$\varphi=0,1$ 分别给出 DFP、BFGS；若 $H_k\succ0$、$a>0$，取 $0\le\varphi\le1$ 就是两个正定阵的凸组合，所以仍正定。为找到族中与 SR1 相同的成员，记 $b=\mathbf y^{\mathsf T}H_k\mathbf y$、$\mathbf v=H_k\mathbf y$。展开乘积可得两个更新的差是 $b(\mathbf s/a-\mathbf v/b)(\mathbf s/a-\mathbf v/b)^{\mathsf T}$；令 $\varphi=a/(a-b)$ 并代回，合并外积项便得到 $(\mathbf s-\mathbf v)(\mathbf s-\mathbf v)^{\mathsf T}/(a-b)$，即 SR1 的改变量。在这些公式的分母非零时这个等式成立；对应的 $\varphi$ 一般不在 $[0,1]$ 内。

### 例 4：用 BFGS 在两维碗上走两步

目标和初值为

$$
f(x_1,x_2)=\tfrac32x_1^2+\tfrac12x_2^2-x_1x_2-2x_1,\qquad
\mathbf x_0=(0,0)^{\mathsf T},\quad H_0=I.
$$

梯度是 $(3x_1-x_2-2,\ x_2-x_1)^{\mathsf T}$，Hessian $A=\begin{pmatrix}3&-1\\-1&1\end{pmatrix}$ 正定，因为二次型为 $2u^2+(u-v)^2$。初梯度 $(-2,0)^{\mathsf T}$，所以 $\mathbf d_0=(2,0)^{\mathsf T}$。沿第一条直线上 $\phi(\alpha)=6\alpha^2-4\alpha$，导数为零给出 $\alpha_0=1/3$、$\mathbf x_1=(2/3,0)^{\mathsf T}$。到这一步为止，与最速下降没有区别。

在新点，$\mathbf g_1=(0,-2/3)^{\mathsf T}$，所以

$$
\mathbf s_0=\begin{pmatrix}2/3\\0\end{pmatrix},\quad
\mathbf y_0=\begin{pmatrix}2\\-2/3\end{pmatrix},\quad
\mathbf s_0^{\mathsf T}\mathbf y_0=4/3.
$$

BFGS 用这两个差向量修改下一轮的方向。逆形式中左右两个因子转置对称；代入得

$$
H_1=\begin{pmatrix}0&1/3\\0&1\end{pmatrix}
    \begin{pmatrix}0&0\\1/3&1\end{pmatrix}+
    \begin{pmatrix}1/3&0\\0&0\end{pmatrix}
   =\begin{pmatrix}4/9&1/3\\1/3&1\end{pmatrix}.
$$

由此 $\mathbf d_1=-H_1\mathbf g_1=(2/9,2/3)^{\mathsf T}$。负梯度只指向上方，这个新方向却略朝右，因此能够同时调整两个坐标。$\mathbf g_1^{\mathsf T}\mathbf d_1=-4/9$、$A\mathbf d_1=(0,4/9)^{\mathsf T}$，二次目标的精确步长为 $(4/9)/(8/27)=3/2$。得到 $\mathbf x_2=(1,1)^{\mathsf T}$，梯度为零，最小值为 $-1$。步长大于 $1$ 并不矛盾：这里的方向来自一个近似矩阵，且步长不是实际走过的距离。

### 延伸：代价与有限步到达的条件

密集逆矩阵形式的 DFP、BFGS 每轮主要做矩阵乘向量和外积，运算、存储的数量级均为 $O(n^2)$。BFGS 的式子虽然写成 $P H_kP^{\mathsf T}$，实现时应按秩修正展开，不必做密集的矩阵乘矩阵。大规模问题可以只保留最近若干对差向量来计算方向，即有限内存 BFGS（L-BFGS）。在适当的局部光滑性、非退化最优解和步长等条件下，拟牛顿法可以**超线性收敛**，即相邻位置误差的比值趋于零；不应把这等同于纯牛顿法的局部二阶收敛。

对正定二次目标，若 $H_0\succ0$，在精确算术和精确线搜索下，DFP、BFGS 至多 $n$ 步到达最优点。关键是保留已经学到的曲率信息：若此前 $H_k\mathbf y_i=\mathbf s_i$ 已成立，且本步 $\mathbf s$ 与旧 $\mathbf s_i$ 关于 $A$ 共轭（即 $\mathbf s^{\mathsf T}A\mathbf s_i=0$，第 6 节详述），则 $\mathbf s^{\mathsf T}\mathbf y_i=\mathbf y^{\mathsf T}\mathbf s_i=0$，代入两个逆更新式会发现旧方程没有被破坏。反过来，旧方程给出 $H_k A\mathbf d_i=\mathbf d_i$，因此新方向满足 $\mathbf d_i^{\mathsf T}A\mathbf d_k=-\mathbf d_i^{\mathsf T}\mathbf g_k$；对已搜索方向，后者由精确线搜索与共轭性保持为零。两条性质互相递推，于是可以应用下一节的有限步结论。离开这些条件，不应把「至多 $n$ 步」当作一般拟牛顿法的保证。

### 自测

1. 若 $H_0=I$，BFGS 的第一步和最速下降有何区别？从哪一步开始可能有区别？
2. 在例 4 中，直接验证 $H_1\mathbf y_0=\mathbf s_0$。这等于说 $H_1=A^{-1}$ 吗？

<details><summary>思路与答案</summary>

1. 第一轮方向相同；若线搜索规则也相同，第一轮的点相同。从用 $\mathbf s_0,\mathbf y_0$ 得到 $H_1$ 后，两者的方向就可以不同。
2. 第一分量为 $8/9-2/9=2/3$，第二分量为 $2/3-2/3=0$，的确等于所观测位移。但 $A^{-1}=\tfrac12\begin{pmatrix}1&1\\1&3\end{pmatrix}$，与 $H_1$ 不同。一次观测只确定了一个输入向量的映射。

</details>

## 6. 共轭梯度法：在新方向上走，却不弄丢旧方向的最优性

### 从「能到达」变成「不用回头」

如果已经知道最优点 $\mathbf x^\star$，当然可以取 $\mathbf d_0=\mathbf x^\star-\mathbf x_0$，一步走到。但需要算法，就是因为并不知道这支箭头。退一步，取 $n$ 个线性无关的方向，它们构成 $\mathbb R^n$ 的一组基，因此

$$
\mathbf x^\star=\mathbf x_0+\sum_{i=0}^{n-1}\alpha_i\mathbf d_i
$$

有唯一一组实系数。问题是，能不能只通过每条线上的搜索，逐个求得这些系数，而不必重算已经选好的那些？为使这个办法成立，后面的步子不能破坏前面已达到的最优性。

对正定二次目标，梯度的变化有一个简单形式：$\mathbf g_{k+1}-\mathbf g_k=\alpha_k A\mathbf d_k$。对旧方向 $\mathbf d_i$ 取数量积，得到

$$
\mathbf d_i^{\mathsf T}\mathbf g_{k+1}=\mathbf d_i^{\mathsf T}\mathbf g_k+\alpha_k\mathbf d_i^{\mathsf T}A\mathbf d_k.
$$

若第一项已因过去的搜索变成零，就让第二项也等于零。于是为不同步构造满足 $\mathbf d_i^{\mathsf T}A\mathbf d_k=0$ 的方向。两个非零向量满足这个等式，就称它们**关于 $A$ 共轭**，也叫 $A$-正交；全组两两满足则称为共轭方向组。

**易混淆点：普通正交与共轭不是同一个条件。** 当 $A=I$ 时两者确实一样。若 $A$ 对角线为 $1,4$，取 $\mathbf p=(2,1)^{\mathsf T}$、$\mathbf q=(2,-1)^{\mathsf T}$；普通数量积是 $3$，但 $\mathbf p^{\mathsf T}A\mathbf q=4-4=0$。反过来，$\mathbf p$ 与 $\mathbf v=(1,-2)^{\mathsf T}$ 普通正交，但 $\mathbf p^{\mathsf T}A\mathbf v=2-8=-6$，不共轭。这里要消掉的是带曲率权重的干扰，不是图上两支普通箭头的夹角。

### 延伸：共轭方向法与扩展子空间定理

由正定性，$\mathbf v^{\mathsf T}A\mathbf v>0$ 对任意非零 $\mathbf v$ 成立。一组两两共轭的非零向量 $\mathbf p_1,\ldots,\mathbf p_m$ 必定线性无关：若 $\sum_i t_i\mathbf p_i=\mathbf0$，将它放进二次型，交叉项全为零，故 $0=\sum_i t_i^2\mathbf p_i^{\mathsf T}A\mathbf p_i$。右端每项非负，且 $\mathbf p_i^{\mathsf T}A\mathbf p_i>0$，只可能所有 $t_i$ 均为零。

**共轭方向法**先给定起点和精度，在梯度不为零时选首个下降方向，以后选取与前面所有方向共轭的新方向；每轮精确线搜索、更新点、重新计算梯度，梯度范数足够小就停。如果方向是一组预先给定的共轭方向，可以沿整条直线搜索，或按当前斜率改变箭头正负再沿正向射线搜索；若斜率为零，该方向的最优系数就是零。光有共轭性不保证预先选定的箭头就是下降方向。后一小节的共轭梯度构造会自动选到下降方向。

精确线搜索让新梯度与当轮方向正交。共轭性又使任何一步不破坏新梯度与旧方向的正交关系，因此

$$
\mathbf g_{k+1}^{\mathsf T}\mathbf d_i=0\quad(0\le i\le k).
$$

于是 $\mathbf x_{k+1}$ 不只在最新一条线最优，还是整个**扩展子空间**中的唯一最优点：这个集合是从 $\mathbf x_0$ 出发，用最初 $k+1$ 个方向的任意实系数所能到达的所有点，写作

$$
\left\{\mathbf x_0+\sum_{i=0}^k t_i\mathbf d_i:\ t_0,\ldots,t_k\in\mathbb R\right\}.
$$

理由是沿这些方向的任意组合 $\mathbf u$，都有 $\mathbf g_{k+1}^{\mathsf T}\mathbf u=0$；若 $\mathbf u\ne0$，从新点位移 $\mathbf u$ 所增加的目标值正好是 $\mathbf u^{\mathsf T}A\mathbf u/2>0$。空间逐步扩大，当已经用了 $n$ 个方向时，它们线性无关并张成整个空间，梯度对所有方向的数量积都为零，因此点就是整个问题的最优解。这就是**扩展子空间定理**及至多 $n$ 步终止的原因；这里假设正定二次目标、精确线搜索和精确算术，并以零梯度判定数学上的到达。

### 自动构造方向：当前负梯度加上旧方向

**共轭梯度法**（Conjugate Gradient，CG）不必预先找一组共轭方向。先取 $\mathbf d_0=-\mathbf g_0$；走完一步后，取 $\mathbf d_1=-\mathbf g_1+\beta_{1,0}\mathbf d_0$，其中 $\beta$ 读作 beta。要求 $\mathbf d_0^{\mathsf T}A\mathbf d_1=0$，便得 $\beta_{1,0}=\mathbf d_0^{\mathsf T}A\mathbf g_1/(\mathbf d_0^{\mathsf T}A\mathbf d_0)$。这个式子不是把负梯度投影到与旧方向普通垂直的一侧，而是挑一个修正量，把两条方向的曲率干扰刚好消掉。

原则上，构造第 $k$ 个方向需要除掉全部旧方向的干扰，即

$$
\mathbf d_k=-\mathbf g_k+\sum_{i=0}^{k-1}\beta_{k,i}\mathbf d_i,
\qquad
\beta_{k,i}=\frac{\mathbf d_i^{\mathsf T}A\mathbf g_k}{\mathbf d_i^{\mathsf T}A\mathbf d_i}.
$$

把第一式两侧与 $A\mathbf d_i$ 做数量积，其他交叉项因旧方向两两共轭而消失，即得第二式。精确线搜索使 $\mathbf g_k$ 与所有旧方向普通正交，所以 $\mathbf g_k^{\mathsf T}\mathbf d_k=-\lVert\mathbf g_k\rVert^2$，只要梯度不为零，这就是一个非零下降方向。进一步的简化是：**上述修正里只有最近一项需要计算**。

### 延伸：为什么只需保留上一步方向

按方向构造式，$\mathbf g_i$ 可以由 $\mathbf d_0,\ldots,\mathbf d_i$ 线性组合得到。后来的梯度 $\mathbf g_k$ 与这些方向垂直，所以 $\mathbf g_k^{\mathsf T}\mathbf g_i=0$（$i<k$）。而对二次目标，$A\mathbf d_i=(\mathbf g_{i+1}-\mathbf g_i)/\alpha_i$；只要 $i\le k-2$，右边两个梯度都是旧梯度，因而 $\mathbf d_i^{\mathsf T}A\mathbf g_k=0$。这正是旧修正系数自动消失的原因。

只剩 $i=k-1$ 时，精确线搜索公式还给出 $\alpha_{k-1}\mathbf d_{k-1}^{\mathsf T}A\mathbf d_{k-1}=\lVert\mathbf g_{k-1}\rVert^2$。据此将最后一个修正系数的分子和分母同乘 $\alpha_{k-1}$，得到两种常见写法：

$$
\begin{aligned}
\mathbf d_k&=-\mathbf g_k+\beta_{k-1}\mathbf d_{k-1},\\
\beta_{k-1}^{\mathrm{FR}}&=\frac{\lVert\mathbf g_k\rVert^2}{\lVert\mathbf g_{k-1}\rVert^2}
 &&\text{（Fletcher–Reeves）},\\
\beta_{k-1}^{\mathrm{PRP}}&=\frac{\mathbf g_k^{\mathsf T}(\mathbf g_k-\mathbf g_{k-1})}{\lVert\mathbf g_{k-1}\rVert^2}
 &&\text{（Polak–Ribière–Polyak）}.
\end{aligned}
$$

由于 $\mathbf g_k^{\mathsf T}\mathbf g_{k-1}=0$，这两种写法在精确算术、正定二次目标和精确线搜索下完全相同。这是**梯度之间的普通正交**，不同于**搜索方向之间的 $A$-共轭**。

### 算法与例 5：与 BFGS 解同一个问题

给定起点和精度，先算梯度；若梯度范数达标便停止。第 $0$ 轮使用 $-\mathbf g_0$，之后用 FR 或 PRP 系数组合当前负梯度与上一步方向。确定步长并更新点，再由新梯度继续下一轮。对正定二次函数，线搜索和梯度更新可以直接写成

$$
\alpha_k=\frac{\lVert\mathbf g_k\rVert^2}{\mathbf d_k^{\mathsf T}A\mathbf d_k},\qquad
\mathbf g_{k+1}=\mathbf g_k+\alpha_k A\mathbf d_k.
$$

只需一次矩阵乘向量 $A\mathbf d_k$，两个式子可以共享结果。这一版本也叫**线性共轭梯度法**，因为最小化该二次函数等价于解线性方程 $A\mathbf x=-\mathbf b$；若写成求线性方程，残差 $-\mathbf b-A\mathbf x_k$ 就是负梯度。

仍用例 4 的目标和起点。FR 第一步与 BFGS 一样，$\mathbf d_0=(2,0)^{\mathsf T}$、$\alpha_0=1/3$、$\mathbf x_1=(2/3,0)^{\mathsf T}$，得到 $\mathbf g_1=(0,-2/3)^{\mathsf T}$。按 FR，

$$
\beta_0=\frac{4/9}{4}=\tfrac19,\qquad
\mathbf d_1=-\mathbf g_1+\tfrac19\mathbf d_0=(2/9,2/3)^{\mathsf T}.
$$

现在 $A\mathbf d_1=(0,4/9)^{\mathsf T}$，所以 $\mathbf d_0^{\mathsf T}A\mathbf d_1=0$，第一步的搜索成果会保留下来。用第二轮的步长 $(4/9)/(8/27)=3/2$，走到 $\mathbf x_2=(1,1)^{\mathsf T}$，最小值仍是 $-1$。在此例中 BFGS 与 CG 的两步恰好完全相同；前者修正矩阵，后者直接修正方向，并没有维护同一份信息。

### 用在一般目标上：非线性共轭梯度与重启

如果 Hessian 随位置变化，就没有一个固定 $A$ 能把各轮梯度差都写成 $\alpha_k A\mathbf d_k$。仍可沿用 FR、PRP 的短递推并配合线搜索，这叫**非线性共轭梯度法**。在一般目标上，甚至在线性情形用了非精确步长，两轮梯度通常也不再正交；FR 与 PRP 的结果不同，方向不再保证严格共轭。PRP 会直接考虑前后梯度差，常有较好的实际表现，但不是对某个仍然精确的共轭系数「精度更高」，也不保证不需要重启。有些目标上它得到的方向不是下降方向。

**重启**就是把修正系数置零，从当前负梯度重新开始。可以在下降方向检查失败时重启，也可定期重启，以免旧方向误差长期累积。PRP 的常见变体 PRP+ 取 $\max(0,\beta^{\mathrm{PRP}})$，负修正系数会自动触发重启；仍可检查新方向是否下降。FR 的常用理论设置是以强 Wolfe 线搜索配合 $c_2<1/2$，从负梯度出发可保证各轮仍是下降方向；进一步的收敛结论还要对目标下界、梯度光滑性等作假设。不能把二次问题的有限步结果或某个问题上的线性收敛速度，搬到所有非线性目标上。

计算开销也要分清：非线性 CG 的**方向更新本身**只需若干向量运算，运算和额外存储都是 $O(n)$，但梯度与线搜索不是免费的。线性 CG 每轮还有 $A\mathbf d_k$：密集 $A$ 的矩阵向量乘法要 $O(n^2)$，若显式保存它也要 $O(n^2)$ 空间；稀疏矩阵可按非零元数计算，能直接算矩阵作用时也未必要存矩阵。有限步终止是精确算术结论；实际舍入误差会使共轭性逐步偏离，通常按残差或梯度阈值停止，而不硬性假定第 $n$ 步必然精确归零。

### 自测

1. 在例 5 的第一步之后，如果不加 FR 修正，直接取 $-\mathbf g_1$，会保留已完成的第一方向搜索吗？用 $\mathbf d_0^{\mathsf T}A(-\mathbf g_1)$ 检查。
2. 若正定二次问题恰好在第一步后梯度为零，是否仍须把余下 $n-1$ 个方向都算出来？

<details><summary>思路与答案</summary>

1. 不会。$A(-\mathbf g_1)=(-2/3,2/3)^{\mathsf T}$，故数量积 $\mathbf d_0^{\mathsf T}A(-\mathbf g_1)=-4/3$。沿这个方向走非零步，梯度马上又在旧方向上有分量。
2. 不必。$\mathbf g_1=\mathbf0$ 已足以确认正定二次目标的唯一最优点；「至多 $n$ 步」是上界，不是规定步数。

</details>

## 本章小结与习题

每一种方法都放在同一个框架里：算方向 $\mathbf d_k$，选步长 $\alpha_k$，用 $\mathbf x_k+\alpha_k\mathbf d_k$ 更新。**精确线搜索**适合正定二次函数等能准确求步长的情形和理论推导；**非精确线搜索**用可检验的条件换取更低的单轮成本。一个方法用什么信息构造方向，与它怎样选步长，是两个不同的选择。

| 方法 | 方向从哪里来 | 主要代价与适用边界 |
| --- | --- | --- |
| 最速下降 | $-\mathbf g_k$ | 只需梯度；狭长二次碗中可能折返。模型训练可按全部、单个或一批样本计算梯度。 |
| 牛顿、阻尼牛顿 | 解 $G_k\mathbf d_k=-\mathbf g_k$ | 需 Hessian 和解方程；纯牛顿固定单位步，阻尼牛顿以线搜索控制步长。正定二次目标上单位步一步到达。 |
| 拟牛顿 | $-H_k\mathbf g_k$，用位移和梯度差校正 $H_k$ | 不必计算 Hessian；密集更新仍用 $O(n^2)$ 存储。DFP、BFGS 在正定二次目标、精确线搜索等条件下至多 $n$ 步。 |
| 共轭梯度 | 当前负梯度与上一方向的组合 | 方向递推省存储；正定二次目标上严格共轭并有限步终止，一般目标则须检查方向与线搜索，不照搬有限步结论。 |

### 习题

1. 对 $f(x_1,x_2)=(x_1^2+4x_2^2)/2$，从图例的第二个步后点 $(1.44,0.36)^{\mathsf T}$ 再做一次精确最速下降。算新位置及新旧函数值的比值，并解释为什么后者不是新旧位置误差的比值。
2. 对 $f(x)=x^4/4-x^2/2$，在 $x=1/2$ 处算纯牛顿方向及起步斜率。若做 Armijo 回溯，能否仅凭步长足够小来保证接受？给出一个不同的下降方向。
3. 例 4 中用同一对 $\mathbf s_0,\mathbf y_0$、同样的 $H_0=I$，把 BFGS 更新换成 DFP。算 $H_1^{\mathrm{DFP}}$ 与第二步方向；第二步方向是否仍与第一步关于 $A$ 共轭？
4. 设 $A=\begin{pmatrix}2&1\\1&2\end{pmatrix}$、$f(\mathbf x)=\mathbf x^{\mathsf T}A\mathbf x/2$。从 $(2,-1)^{\mathsf T}$ 出发，先沿 $\mathbf d_0=(-1,0)^{\mathsf T}$ 精确线搜索，再分别沿 $\mathbf v=(0,1)^{\mathsf T}$ 和 $\mathbf d_1=(-1/2,1)^{\mathsf T}$ 精确线搜索。比较两种第二步末尾的梯度。
5. 有三个样本，在当前同一点处的一维梯度分别为 $-2,1,4$。求全梯度、均匀抽一个样本的估计方差、均匀无放回抽两个样本时批均值的方差。若选学习率 $0.1$，能否只凭这些梯度保证每个随机步都降低完整损失？

<details><summary>思路与答案</summary>

1. 梯度 $(1.44,1.44)^{\mathsf T}$ 的分量等大，故仍取 $\alpha=0.4$，新点是 $(0.864,-0.216)^{\mathsf T}$。横坐标乘 $0.6$，纵坐标乘 $-0.6$，离原点的距离乘 $0.6$；函数由坐标平方组成，故乘 $0.6^2=0.36$。
2. $f'(1/2)=1/8-1/2=-3/8$，$f''(1/2)=3/4-1=-1/4$，所以 $d=-f'/f''=-3/2$。起步斜率为 $9/16>0$，足够小的正步反而上升，不能按下降方向的回溯保证选步。可取负梯度 $d=3/8$，斜率为 $-9/64$。
3. $\mathbf y_0^{\mathsf T}\mathbf y_0=40/9$；DFP 的减项是 $\begin{pmatrix}9/10&-3/10\\-3/10&1/10\end{pmatrix}$，加项是 $\operatorname{diag}(1/3,0)$（把两个数放在对角线上）。故 $H_1^{\mathrm{DFP}}=\begin{pmatrix}13/30&3/10\\3/10&9/10\end{pmatrix}$，方向是 $(1/5,3/5)^{\mathsf T}$。其 $A$ 像为 $(0,2/5)^{\mathsf T}$，与第一步方向 $(2,0)^{\mathsf T}$ 的数量积为零。它仍是共轭方向；与 BFGS 算出的第二方向长度不同，但在同一条射线上。
4. 初梯度为 $(3,0)^{\mathsf T}$，第一步步长为 $3/2$，新点 $(1/2,-1)^{\mathsf T}$、新梯度 $(0,-3/2)^{\mathsf T}$。沿 $\mathbf v$ 的最优步长为 $3/4$，末点为 $(1/2,-1/4)^{\mathsf T}$、梯度为 $(3/4,0)^{\mathsf T}$，第一方向上又有下降余地；沿 $\mathbf d_1$，$A\mathbf d_1=(0,3/2)^{\mathsf T}$，步长为 $1$，末点为原点、梯度为零。
5. 全梯度为 $1$，单样本估计的方差为 $(9+0+9)/3=6$。三种等概率批均值为 $-1/2,1,5/2$，方差为 $(9/4+0+9/4)/3=3/2$。抽到梯度 $-2$ 时，一步向右，而当前全梯度为正，局部下坡方向向左；这些梯度也不足以描述区间内的曲率。不能保证每个随机步都降低完整损失。

</details>

*参考：课程讲义《人工智能数学基础》第九章「无约束优化算法」。本章围绕方向、步长与算法条件重组，并补充了线搜索存在性、数值复算和有限步终止的适用范围。*
