# 第五章 矩阵微分

一个模型先用权重和偏置做一次计算，再把结果平方，最后拿预测与真实值比较。如果最后的误差太大，该改哪个权重？改一点点，误差会变大还是变小？数据每经过一步，变化就被那一步放大、缩小或重新分配。**矩阵微分**研究怎样记录这些变化，以及怎样把多步计算的变化连起来。

第一遍可以先读第 1、2 节，认识梯度与 Jacobi 矩阵；再读第 5、6 节，跟着一个小网络正算和反算。第 3 节另开一条计算路线：不逐格求导，直接推导矩阵参数的梯度。第 4 节回答一阶近似没有回答的问题：函数在当前点附近怎样弯曲？各节的「延伸」可以第二遍再读；其中张量的缩并是理解高阶 Taylor 展开和矩阵参数链式法则的共同准备。

前置阅读：[第一章：矩阵基础](../01-matrix-basics/matrix-basics.md)的矩阵乘法、转置、行列式、逆、特征方向和二次型；[第二章：矩阵的运算与性质](../02-matrix-operations/matrix-operations.md)的迹与循环置换。只需要先掌握单变量导数表示斜率的意思；多变量求导的读法从本章开始。

| 记号 | 读法与形状 |
| --- | --- |
| $x=(x_1,\ldots,x_n)^{\mathsf T}\in\mathbb R^n$ | 实列向量，形状 $n\times1$；$X=[x_{ij}]\in\mathbb R^{m\times n}$ 是 $m$ 行 $n$ 列的实矩阵 |
| $f$ 与 $F$ | 通常用 $f$ 表示标量值函数，$F$ 表示向量或矩阵值函数 |
| $\partial f/\partial x_i$ | 对第 $i$ 个变量的偏导：其余变量暂时固定，只让这一项改变 |
| $\Delta x,\Delta X$ 与 $\mathrm dx,\mathrm dX$ | 前者是实际施加的增量；后者在微分算式中表示送入一阶线性计算的增量，同变量形状 |
| $\lVert x\rVert_2=\sqrt{x^{\mathsf T}x}$ | 列向量的欧氏长度；$x^{\mathsf T}v$ 是高中数量积的矩阵写法 |
| $\sum_{i=1}^n$、$\operatorname{tr}$、$\operatorname{diag}$ | 分别表示从第 $1$ 项加到第 $n$ 项、相加方阵对角元、以给定分量为对角元构造对角矩阵 |

## 1. 梯度：每个输入格子的影响有多大

### 从一次只改一格，到同时改几格

设 $f(x_1,x_2)=x_1^2+3x_2$。站在 $(2,1)$，只改 $x_1$，这里的斜率是 $2\cdot2=4$；只改 $x_2$，斜率是 $3$。两个输入各有一个斜率，把它们按输入顺序竖着放起来，就得到列向量 $(4,3)^{\mathsf T}$。

一般地，把标量函数 $f:\mathbb R^n\to\mathbb R$ 的各个偏导按输入顺序排成列，称为**梯度** $\nabla_x f(x)$，其中 $\nabla$ 读作 nabla。它有 $n\times1$ 个位置，和 $x$ 的形状相同。若 $f$ 在 $x$ **可微**，也就是这些斜率能合起来给出可靠的局部线性近似，那么

$$
f(x+\Delta x)\approx f(x)+\nabla_x f(x)^{\mathsf T}\Delta x.
$$

行 $1\times n$ 乘列 $n\times1$ 才得到一个数。回到刚才的例子，取 $\Delta x=(0.1,-0.2)^{\mathsf T}$，线性预测的变化是 $4\cdot0.1+3\cdot(-0.2)=-0.2$；实际函数从 $7$ 变为 $2.1^2+3\cdot0.8=6.81$，变化是 $-0.19$。差出的 $0.01$ 来自平方展开中的 $(0.1)^2$。一般而言，可微时误差除以 $\|\Delta x\|_2$ 趋于零：增量缩小，误差比增量本身消失得更快。只在一点算出各坐标偏导，不足以保证这种近似。

要公平比较哪个方向上升最快，先把每个方向 $v$ 的长度都定为 $1$。沿 $v$ 走距离 $t$，以 $\Delta x=tv$ 代入，一阶变化率是 $\nabla_x f(x)^{\mathsf T}v$，称为**方向导数**。数量积等于两向量长度相乘再乘夹角余弦，所以最大变化率是 $\|\nabla_x f(x)\|_2$；梯度非零时，沿梯度的单位方向达到它。前例中朝 $(4/5,3/5)^{\mathsf T}$ 走，最大变化率是 $5$。如果梯度是零，各单位方向的一阶变化率都为零，没有唯一最速上升方向；这不等于函数附近是平的。

### 把熟悉的单变量法则用在每一格

偏导时其余坐标固定，原来的一元求导公式就能逐格使用。对可微标量函数 $f,g:\mathbb R^n\to\mathbb R$，以及常数 $\alpha,\beta$（读作 alpha、beta），有

$$
\begin{aligned}
\nabla_x(\alpha f+\beta g)&=\alpha\nabla_x f+\beta\nabla_x g,\\
\nabla_x(fg)&=g\nabla_x f+f\nabla_x g,\\
\nabla_x(h\circ g)(x)&=h'(g(x))\nabla_x g(x),\qquad h:\mathbb R\to\mathbb R.
\end{aligned}
$$

最后一行的 $h\circ g$ 表示先算 $g(x)$ 再送进 $h$。这里 $g$ **只输出一个数**，才能用一个数 $h'(g(x))$ 乘整列梯度。若中间量有多个分量，要把各条变化路线加起来，见第 5 节。

从逐格求导可以得到几条常用公式。$a^{\mathsf T}x=\sum_i a_ix_i$ 中只有一项含 $x_i$，偏导是 $a_i$；$x^{\mathsf T}x=\sum_i x_i^2$ 的第 $i$ 格偏导是 $2x_i$。因此

$$
\nabla_x(a^{\mathsf T}x)=a,\qquad
\nabla_x\|x\|_2^2=2x,\qquad
\nabla_x\left(a^{\mathsf T}x+\tfrac12\|x\|_2^2\right)=a+x.
$$

例如 $a=(2,-1)^{\mathsf T}$、$x=(1,3)^{\mathsf T}$ 时，最后一个梯度是 $(3,2)^{\mathsf T}$。对长度本身而非长度的平方，外层还要对平方根求导：$\nabla_x\|x\|_2=\frac12(x^{\mathsf T}x)^{-1/2}2x=x/\|x\|_2$，即朝离开原点的单位方向。例如 $x=(3,4)^{\mathsf T}$ 时是 $(3/5,4/5)^{\mathsf T}$。原点不能套公式：沿一条坐标轴切过去得到 $|t|$，在 $t=0$ 左右斜率不同，长度在原点不可微。

二次型 $x^{\mathsf T}Ax$ 的一个输入坐标会在乘积的左右两边出现。展开为 $\sum_{i,j}a_{ij}x_ix_j$ 后，对 $x_k$ 求导，一方面从 $i=k$ 得到 $\sum_j a_{kj}x_j$，另一方面从 $j=k$ 得到 $\sum_i a_{ik}x_i$；对角项的两个贡献加出 $2a_{kk}x_k$。所以

$$
\nabla_x(x^{\mathsf T}Ax)=(A+A^{\mathsf T})x.
$$

只有在 $A$ 对称时才可以直接写 $2Ax$；$A=I$（单位矩阵）给出长度平方的公式。以 $f(x)=3x_1^2+2x_1x_2+5x_2^2$ 为例，对称写法 $A=\begin{bmatrix}3&1\\1&5\end{bmatrix}$ 把交叉项的 $2$ 平分到两边，得到

$$
\nabla_x f=2Ax=\begin{bmatrix}6x_1+2x_2\\2x_1+10x_2\end{bmatrix}.
$$

在 $(1,2)$ 处是 $(10,22)^{\mathsf T}$。用不对称的 $A=\begin{bmatrix}3&2\\0&5\end{bmatrix}$ 也表示同一函数，但这时 $2Ax=(14,20)^{\mathsf T}$ 是错的，必须用 $A+A^{\mathsf T}$。另一个常见情形是 $(b^{\mathsf T}x)^2=x^{\mathsf T}(bb^{\mathsf T})x$；$bb^{\mathsf T}$ 对称，故梯度是 $2(b^{\mathsf T}x)b$，也可以用标量链式法则直接得到。

还有一种常见组合是先取指数、加和，再取自然对数 $\log$。**log-sum-exp 函数**为 $f(x)=\log\sum_i e^{x_i}$。令 $S=\sum_i e^{x_i}>0$，改变 $x_i$ 只会改动和里的 $e^{x_i}$。由 $\log$ 的导数是 $1/S$，得

$$
[\nabla_x f(x)]_i=\frac{e^{x_i}}{S}.
$$

这一列分量都为正，且合计为 $1$；这正是分类问题里把分数转成相对权重的 **softmax** 函数。例如 $x=(\log 2,0)^{\mathsf T}$ 时，两个指数是 $2,1$，梯度为 $(2/3,1/3)^{\mathsf T}$。下一节会问：如果分数再动一下，这两个权重本身又会怎样变？

### 矩阵参数：把梯度放回原来的格子

如果输入是一张 $m\times n$ 权重表 $X$，而输出只有一个数 $f(X)$，最方便的做法是把每个偏导放回相应的权重格子。**矩阵梯度**定义为 $[\nabla_X f]_{ij}=\partial f/\partial x_{ij}$，形状仍为 $m\times n$，这样每格的更新方向一目了然。

例如 $f(X)=\operatorname{tr}(A^{\mathsf T}X)$，其中 $A$ 与 $X$ 同形，且 $A$ 固定。迹是 $\sum_{i,j}a_{ij}x_{ij}$，所以 $\nabla_X f=A$。取

$$
A=\begin{bmatrix}1&-2&3\\4&0&-1\end{bmatrix},\qquad
X=\begin{bmatrix}2&3&1\\0&1&4\end{bmatrix},
$$

则 $f(X)=2-6+3+0+0-4=-5$。只把 $x_{12}$ 加 $0.1$，函数减 $0.2$，因为那一格的梯度就是 $-2$。这里 $A^{\mathsf T}X$ 是 $3\times3$，但梯度是 $2\times3$，并不跟中间计算出来的方阵同形。

### 自测

1. 若 $f(x)=\frac12\|x\|_2^2+(b^{\mathsf T}x)^2$，取 $b=(2,-1)^{\mathsf T}$，求 $x=(2,3)^{\mathsf T}$ 处的梯度与沿 $v=(0,1)^{\mathsf T}$ 的方向导数。
2. $f(x_1,x_2)=x_1^2-x_2^2$ 在原点的梯度是什么？能否据此判定原点附近无论怎么走，函数值都不变？

<details><summary>思路与答案</summary>

1. $b^{\mathsf T}x=4-3=1$，梯度为 $x+2(b^{\mathsf T}x)b=(6,1)^{\mathsf T}$，与 $v$ 作数量积得 $1$。
2. 梯度是零。沿第一轴走会得到正的 $t^2$，沿第二轴走会得到负的 $-t^2$。消失的是一阶变化，不是所有变化。

</details>

## 2. Jacobi 矩阵：把输入变化传给多个输出

### 同一组偏导的两种布局

一个标量只有一套输入斜率。若 $F(x)=(f_1(x),\ldots,f_m(x))^{\mathsf T}$ 有 $m$ 个输出，就要同时记录「第 $i$ 个输出受第 $j$ 个输入影响多少」。为了让一次矩阵乘法传递输入变化，把每个输出的偏导横着排成一行。

这样得到的 $D_x F$ 称为 **Jacobi 矩阵**（也称雅可比矩阵），其中 $[D_x F]_{ij}=\partial f_i/\partial x_j$。可微时 $\Delta F\approx(D_xF)\Delta x$，形状为 $(m\times n)(n\times1)=m\times1$。如果沿用第 1 节的列梯度，把每个 $\nabla_x f_i$ 按列放入同一张表，会得到**梯度矩阵** $\nabla_x F=[\nabla_x f_1,\ldots,\nabla_x f_m]$。

这是易混淆点：几项偏导完全相同，但摆法决定了怎么乘。

| 布局 | 第几行、列对应谁 | 形状 | 用法 |
| --- | --- | --- | --- |
| Jacobi 矩阵 $D_xF$ | 输出在行，输入在列 | $m\times n$ | $D_xF\,\Delta x$ 把输入增量传给输出 |
| 梯度矩阵 $\nabla_xF=(D_xF)^{\mathsf T}$ | 输入在行，输出在列 | $n\times m$ | $(D_xF)^{\mathsf T}\nabla_F L$ 把下游标量损失的梯度传回输入 |

当 $m=1$，第一行是 $1\times n$ 的一元输出 Jacobi 矩阵；转置后就是第 1 节的列梯度，常用于优化。第二种布局不是把输入输出换成了相反的函数，更不是求逆。不同教材可能都把自己的导数布局简称为「Jacobi」，此时以行、列各表示谁为准。

以 $F(x)=Ax$ 为例，$A\in\mathbb R^{m\times n}$ 的第 $i$ 行给出 $f_i(x)=\sum_j a_{ij}x_j$ 的全部偏导，故 $D_xF=A$，$\nabla_xF=A^{\mathsf T}$。取

$$
A=\begin{bmatrix}2&-1\\0&3\\4&1\end{bmatrix},\qquad
\Delta x=\begin{bmatrix}0.1\\-0.2\end{bmatrix},
$$

则 $\Delta F=A\Delta x=(0.4,-0.6,0.2)^{\mathsf T}$，这里 $F$ 线性，所以等号成立。$A^{\mathsf T}$ 是 $2\times3$，直接乘 $\Delta x$ 连形状都对不上；它右乘的是长度为 $3$ 的输出梯度。

### softmax：改一个分数，所有比例都会重新分配

令 $s=\operatorname{softmax}(x)$，即 $s_i=e^{x_i}/S$、$S=\sum_k e^{x_k}$。提高 $x_j$ 时，分母总会增大；只有在 $i=j$ 时分子也增大。因此必须区分两种位置：

$$
\begin{aligned}
\frac{\partial s_i}{\partial x_i}
 &=\frac{e^{x_i}S-e^{x_i}e^{x_i}}{S^2}=s_i(1-s_i),\\
\frac{\partial s_i}{\partial x_j}
 &=-\frac{e^{x_i}e^{x_j}}{S^2}=-s_is_j\qquad(i\ne j).
\end{aligned}
$$

$s_is_j$ 正是外积 $ss^{\mathsf T}$ 的第 $(i,j)$ 格，对角线上额外加 $s_i$，得 $D_xs=\operatorname{diag}(s)-ss^{\mathsf T}$。只要知道输出 $s$ 就能组装导数。这里恰好对称，所以两种布局数值一样，不能据此推断其他函数也一样。

在 $x=(\log 2,0)^{\mathsf T}$ 处，$D_xs=\frac29\begin{bmatrix}1&-1\\-1&1\end{bmatrix}$。只提高第一个分数一点，第一项权重会上升、第二项下降，一阶变化之和为零。如果两个分数都加同一个数，分子、分母同乘同一个指数因子，比例完全不变；在矩阵上对应 $D_xs(1,1)^{\mathsf T}=0$。

### 延伸：张量、外积与缩并

二阶数组用「哪行、哪列」定位。求矩阵变量的向量输出时，每一个偏导还要说明「哪个输出」，两个下标不够用了。在本章固定坐标下，把需要 $r$ 个自由下标定位的数组称为 **$r$ 阶张量**：$\mathcal A=[a_{i_1\cdots i_r}]$，第 $k$ 个下标 $i_k$ 从 $1$ 到 $n_k$，整个形状是 $n_1\times\cdots\times n_r$。标量、向量和矩阵分别需要零个、一个和两个下标；$r\ge3$ 的叫高阶张量。「三阶」说的是要用三个下标，不是有三行，也不是有三个数。

先看两种改变下标数量的操作。

- **外积（张量积）**把两个数组的元素两两相乘，并保留两套下标。若 $\mathcal A$ 是 $p$ 阶，$\mathcal B$ 是 $q$ 阶，记 $\mathcal C=\mathcal A\otimes\mathcal B$，则 $c_{i_1\cdots i_p j_1\cdots j_q}=a_{i_1\cdots i_p}b_{j_1\cdots j_q}$，阶为 $p+q$。例如 $a=(1,2)^{\mathsf T}$、$b=(3,-1)^{\mathsf T}$ 的外积是 $ab^{\mathsf T}=\begin{bmatrix}3&-1\\6&-2\end{bmatrix}$，没有对任何下标求和。
- **缩并**把数组里两个范围相同的下标取成同一个值，对这个共同下标求和。例如第 $s,t$ 个下标范围都是 $1$ 到 $n$ 时，固定其他下标，取 $i_s=i_t=1,\ldots,n$ 的项相加。结果用 $\mathcal A^{\langle s,t\rangle}$ 表示，两个被合并的下标都不再是结果的自由下标，阶从 $r$ 降到 $r-2$。方阵对第 $1,2$ 个下标缩并就是 $\sum_i a_{ii}=\operatorname{tr}A$。如果 $\mathcal B=[b_{ijk}]$ 的两个固定 $k$ 的切片是 $\begin{bmatrix}1&2\\3&4\end{bmatrix}$、$\begin{bmatrix}0&-1\\3&6\end{bmatrix}$，缩并第 $1,2$ 个下标得到列向量 $(1+4,0+6)^{\mathsf T}=(5,6)^{\mathsf T}$。

矩阵乘法就是这两步的组合：$A\in\mathbb R^{m\times n},B\in\mathbb R^{n\times p}$ 的外积有四个下标，形状 $m\times n\times n\times p$，第 $(i,j,k,l)$ 格是 $a_{ij}b_{kl}$；让第 $2,3$ 个下标相等并相加，得 $c_{il}=\sum_j a_{ij}b_{jl}$，正是 $AB$ 的第 $(i,l)$ 格。例如 $A=\begin{bmatrix}1&2\\3&0\end{bmatrix}, B=(4,-1)^{\mathsf T}$，只保留匹配的中间下标，得到 $(1\cdot4+2\cdot(-1),3\cdot4+0\cdot(-1))^{\mathsf T}=(2,12)^{\mathsf T}$。这是解释矩阵乘法的记号，不要求真的造出四阶数组。

形状相同的张量也可以做**内积**：对应位置相乘，再把所有格子的积相加。

$$
\langle\mathcal A,\mathcal B\rangle=\sum_{i_1,\ldots,i_p}a_{i_1\cdots i_p}b_{i_1\cdots i_p}.
$$

这等价于对外积的两套下标逐对缩并，直到只剩一个数。一阶时是向量点积 $a^{\mathsf T}b$，二阶时是矩阵同位置相乘再求和；例如外积例子中的 $a,b$ 作内积得到 $1\cdot3+2\cdot(-1)=1$，与保留所有格子的外积不同。

### 延伸：张量梯度的两个算例

如果 $X$ 有 $p$ 个输入下标，$Y=F(X)$ 有 $q$ 个输出下标，本章按**输入在前、输出在后**记录所有偏导：

$$
[\nabla_X F]_{i_1\cdots i_p j_1\cdots j_q}
 =\frac{\partial y_{j_1\cdots j_q}}{\partial x_{i_1\cdots i_p}}.
$$

这个 $p+q$ 阶数组称为**张量梯度**。输出为标量时，$q=0$，梯度与输入同形；输入和输出都是列向量时，$p=q=1$，正好得到前述的梯度矩阵布局。求完一次梯度仍可以把结果当作一张数组继续求导，前提是所需的更高阶导数存在。

**算例一：矩阵乘固定向量。** 对矩阵参数 $A\in\mathbb R^{m\times n}$ 求 $F(A)=Ax$ 的梯度，固定 $x\in\mathbb R^n$。输出有 $m$ 格，故 $\nabla_A F$ 的形状为 $m\times n\times m$。由 $f_k=\sum_\ell a_{k\ell}x_\ell$（$\ell$ 读作 ell）可见，改变 $a_{ij}$ 只会影响第 $i$ 行所给的输出：

$$
[\nabla_A F]_{ijk}=\frac{\partial f_k}{\partial a_{ij}}=\delta_{ki}x_j,
$$

其中 $\delta$ 读作 delta，$\delta_{ki}$ 在 $k=i$ 时为 $1$，否则为 $0$。固定输出 $k$，所得 $m\times n$ 切片只有第 $k$ 行是 $x^{\mathsf T}$。比如 $m=2$、$x=(2,-3,1)^{\mathsf T}$ 时，完整的两个 $2\times3$ 切片为

$$
[\nabla_A F]_{\cdot\,\cdot\,1}=\begin{bmatrix}2&-3&1\\0&0&0\end{bmatrix},\qquad
[\nabla_A F]_{\cdot\,\cdot\,2}=\begin{bmatrix}0&0&0\\2&-3&1\end{bmatrix}.
$$

点号表示该下标全部保留。$a_{22}$ 增加 $0.1$ 时，第一输出不变，第二输出减 $0.3$，与第二张表的第 $(2,2)$ 格一致。

**算例二：矩阵乘自己的转置形式 $K=R^{\mathsf T}R$。** $R=[r_{ij}]\in\mathbb R^{m\times n}$，第 $s,t$ 列的数量积是 $K_{st}=\sum_\ell r_{\ell s}r_{\ell t}$，故梯度形状是 $m\times n\times n\times n$。乘积两侧都含 $R$，两侧都要贡献：

$$
[\nabla_R K]_{ijst}=\frac{\partial K_{st}}{\partial r_{ij}}=\delta_{sj}r_{it}+\delta_{tj}r_{is}.
$$

对某个输出格 $(s,t)$，其梯度切片与 $R$ 同形。如果 $s\ne t$，把 $R$ 的第 $t$ 列填入切片的第 $s$ 列，把 $R$ 的第 $s$ 列填入第 $t$ 列，其余填零。若 $s=t$，两项在同一列相加，因此第 $s$ 列是 $R$ 的第 $s$ 列的两倍。取 $R=\begin{bmatrix}1&2\\-1&3\end{bmatrix}$，则 $K=\begin{bmatrix}2&-1\\-1&13\end{bmatrix}$，四个输出的梯度为

$$
\begin{aligned}
\nabla_R K_{11}&=\begin{bmatrix}2&0\\-2&0\end{bmatrix}, &
\nabla_R K_{12}=\nabla_R K_{21}&=\begin{bmatrix}2&1\\3&-1\end{bmatrix}, &
\nabla_R K_{22}&=\begin{bmatrix}0&4\\0&6\end{bmatrix}.
\end{aligned}
$$

虽然 $K_{12}=K_{21}$ 数值相同，作为数组的两个输出位置仍分别保留；这和将对称矩阵只存一半时选用的坐标表示不是一回事。

### 自测

1. $F(x_1,x_2)=(x_2,2x_1+x_2,3x_1)^{\mathsf T}$ 的两种布局各是什么？若只把 $x_2$ 加 $0.2$，用哪一张表的哪一列算输出变化？
2. 若 $R$ 是 $4\times2$，$K=R^{\mathsf T}R$，$\nabla_R K$ 的形状是什么？固定输出 $K_{22}$ 后，为什么第一列全是零？

<details><summary>思路与答案</summary>

1. $D_xF=\begin{bmatrix}0&1\\2&1\\3&0\end{bmatrix}$，$\nabla_x F=\begin{bmatrix}0&2&3\\1&1&0\end{bmatrix}$。把 Jacobi 矩阵的第二列乘 $0.2$，得到 $(0.2,0.2,0)^{\mathsf T}$。
2. 形状为 $4\times2\times2\times2$。$K_{22}$ 是 $R$ 第二列的长度平方，不依赖第一列，所以第一列各偏导都是零；第二列是原第二列的两倍。

</details>

## 3. 矩阵微分：不拆开每个格子也能求梯度

拟合一片二维数据云时，需要估计它向哪个方向散得宽、向哪个方向散得窄。用矩阵 $\Sigma$（读作大写 sigma）描述这种散布，常需同时处理 $\log\det\Sigma$ 和 $\Sigma^{-1}$。把行列式、逆矩阵的每一格展开成原参数，再逐格求导，重复工作很多。另一条路是把增量 $\mathrm d\Sigma$ 当作整张矩阵，让行列式和逆矩阵的公式直接告诉我们一阶变化。

### 微分要保留乘法的顺序

**矩阵微分** $\mathrm dX=[\mathrm dx_{ij}]$ 与 $X$ 同形。给定任意实际增量 $H$，把 $\mathrm dX$ 取成 $H$，就能用微分公式算函数在这个增量下的一阶变化。例如 $(X+H)(Y+K)-XY=HY+XK+HK$；最后一项含两个小增量，计算一阶变化时只保留前两项。这给出以下规则，其中 $\alpha,\beta$ 为常数，乘积均假定形状相容：

$$
\begin{aligned}
\mathrm dA&=0 &&(A\text{ 固定}),\\
\mathrm d(\alpha X+\beta Y)&=\alpha\mathrm dX+\beta\mathrm dY,\\
\mathrm d(XY)&=(\mathrm dX)Y+X(\mathrm dY),\\
\mathrm d(X^{\mathsf T})&=(\mathrm dX)^{\mathsf T}.
\end{aligned}
$$

转置只交换左右下标，因此也只交换增量的下标。反复用乘积法则可得 $\mathrm d(AXB)=A(\mathrm dX)B$，因为常矩阵 $A,B$ 的微分为零。即使 $X,Y$ 都依赖同一参数，也要把两项都算进去。

矩阵乘法**不能交换**，这与标量乘法不同。例如 $X=\operatorname{diag}(1,2)$，取 $\mathrm dX=\begin{bmatrix}0&1\\0&0\end{bmatrix}$。$((\mathrm dX)X)_{12}=2$，$(X(\mathrm dX))_{12}=1$，所以 $[\mathrm d(X^2)]_{12}=3$，并不是 $[2X\mathrm dX]_{12}=2$。

但取迹后，可以用**循环置换**，这是易混淆点：$\operatorname{tr}(ABC)=\operatorname{tr}(BCA)=\operatorname{tr}(CAB)$，不是可以任意把 $ABC$ 排成 $ACB$。迹自己只是对角线求和，故 $\mathrm d\operatorname{tr}X=\operatorname{tr}(\mathrm dX)$。因此

$$
\mathrm d\operatorname{tr}(X^2)=\operatorname{tr}((\mathrm dX)X)+\operatorname{tr}(X\mathrm dX)=2\operatorname{tr}(X\mathrm dX).
$$

对正整数 $k$，$\mathrm d(X^k)=\sum_{j=0}^{k-1}X^j(\mathrm dX)X^{k-1-j}$；每一项取迹之后才能通过循环移动变成 $\operatorname{tr}(X^{k-1}\mathrm dX)$，结果是 $\mathrm d\operatorname{tr}(X^k)=k\operatorname{tr}(X^{k-1}\mathrm dX)$。

### 逆、行列式与对数行列式

**逆矩阵的微分。** 在 $X$ 可逆的地方，由 $XX^{-1}=I$ 和乘积法则，

$$
(\mathrm dX)X^{-1}+X\mathrm d(X^{-1})=0
\quad\Longrightarrow\quad
\mathrm d(X^{-1})=-X^{-1}(\mathrm dX)X^{-1}.
$$

左乘 $X^{-1}$ 是为了解出第二项，不能把两份 $X^{-1}$ 随意移到同一侧。例如 $X=\operatorname{diag}(2,3)$，取 $\mathrm dX$ 只在 $(1,2)$ 格为 $1$，逆的该格微分是 $-1/(2\cdot3)=-1/6$，其他为零。直接考察 $\begin{bmatrix}2&t\\0&3\end{bmatrix}$，其逆的该格恰为 $-t/6$，与公式一致。

**行列式的微分。** 沿第 $i$ 行展开 $\det X=\sum_j x_{ij}C_{ij}$，其中 $C_{ij}$ 是代数余子式，不用第 $i$ 行任何元素，所以 $\partial\det X/\partial x_{ij}=C_{ij}$。伴随矩阵 $\operatorname{adj}X$ 把 $C_{ij}$ 转置排列，这给出总是成立的 **Jacobi 公式**：

$$
\mathrm d\det X=\sum_{i,j}C_{ij}\,\mathrm dx_{ij}=\operatorname{tr}((\operatorname{adj}X)\mathrm dX).
$$

这个公式与前面记录输出、输入的 Jacobi 矩阵同名，但这里特指行列式的一阶变化。如果 $X$ 可逆，代入 $\operatorname{adj}X=(\det X)X^{-1}$，就得到 $\mathrm d\det X=(\det X)\operatorname{tr}(X^{-1}\mathrm dX)$。如果 $\det X>0$，再对自然对数用标量链式法则，得到

$$
\mathrm d\log\det X=\frac{\mathrm d\det X}{\det X}=\operatorname{tr}(X^{-1}\mathrm dX).
$$

不能在奇异矩阵（不可逆的方阵）上生搬逆矩阵版本。例如 $X=\operatorname{diag}(1,0)$ 的行列式是零，但把右下角增加 $t$ 就会使行列式变成 $t$；该格的偏导为 $1$，由余子式版本照样可以读出。

### Frobenius 内积：从一个微分式读出整张梯度

两张同形矩阵的逐格乘积之和称为 **Frobenius 内积**（Frobenius 读作「弗罗贝尼乌斯」）：

$$
\langle A,B\rangle_F=\sum_{i,j}a_{ij}b_{ij}=\operatorname{tr}(A^{\mathsf T}B).
$$

$A^{\mathsf T}B$ 的第 $j$ 个对角元正是两张表第 $j$ 列的内积；再加所有列，就得到所有格子的乘积和。这也是第 2 节张量内积的二阶情形。对于标量函数 $f(X)$，其**全微分**是把每个输入格子的微小变化乘上对应偏导再相加：

$$
\mathrm df=\sum_{i,j}\frac{\partial f}{\partial x_{ij}}\,\mathrm dx_{ij}
=\langle\nabla_X f,\mathrm dX\rangle_F=\operatorname{tr}((\nabla_X f)^{\mathsf T}\mathrm dX).
$$

这就是 **$\mathrm dX$ 法**的读数规则：先微分，再把算式整理成 $\operatorname{tr}(G^{\mathsf T}\mathrm dX)$，梯度就是 $G$。理由是 $\mathrm dX$ 可以只有任意指定的一格非零，每格的系数都能由此单独识别。若得到 $\operatorname{tr}(M\mathrm dX)$，读出来的是 $M^{\mathsf T}$，而不是 $M$。

**线性迹函数。** 对 $f(X)=\operatorname{tr}(A^{\mathsf T}X)$，$\mathrm df=\operatorname{tr}(A^{\mathsf T}\mathrm dX)$，故 $\nabla_X f=A$，与逐格计算相同。更一般地，若 $X\in\mathbb R^{p\times q}$，取常矩阵 $A\in\mathbb R^{m\times p}$ 和 $B\in\mathbb R^{q\times m}$，$AXB$ 才是可直接取迹的 $m\times m$ 方阵。循环移动可得

$$
\mathrm d\operatorname{tr}(AXB)=\operatorname{tr}(A(\mathrm dX)B)=\operatorname{tr}(BA\mathrm dX),\qquad
\nabla_X\operatorname{tr}(AXB)=A^{\mathsf T}B^{\mathsf T}\in\mathbb R^{p\times q}.
$$

具体取 $A=[2,-1]$、$B=(3,4,-2)^{\mathsf T}$，$X$ 是 $2\times3$。只提高 $x_{23}$ 时，贡献系数是 $A$ 的第 $2$ 格乘 $B$ 的第 $3$ 格，即 $(-1)(-2)=2$，正是梯度 $A^{\mathsf T}B^{\mathsf T}=\begin{bmatrix}6&8&-4\\-3&-4&2\end{bmatrix}$ 的第 $(2,3)$ 格。

**行列式与平方的迹。** 用前面推导的微分式直接读得

$$
\nabla_X\det X=(\operatorname{adj}X)^{\mathsf T}
=(\det X)X^{-\mathsf T}\quad(X\text{ 可逆时第二个等号成立}),\qquad
\nabla_X\operatorname{tr}(X^2)=2X^{\mathsf T}.
$$

$X^{-\mathsf T}$ 指逆的转置。若 $X$ 对称，平方的迹的梯度可写成 $2X$；一般不可以。例如 $X=\begin{bmatrix}1&2\\3&4\end{bmatrix}$，迹等于 $x_{11}^2+2x_{12}x_{21}+x_{22}^2$，所以第 $(1,2)$ 格是 $2x_{21}=6$，而不是 $2x_{12}=4$。

**矩阵最小二乘。** 令 $E=AX-B$ 为残差表，其中 $A$ 是 $m\times p$，$X$ 是 $p\times q$，$B$ 和 $E$ 是 $m\times q$。**Frobenius 范数**的平方 $\|E\|_F^2=\langle E,E\rangle_F$ 就是残差每格平方后相加。$\mathrm dE=A\mathrm dX$，于是

$$
\begin{aligned}
\mathrm d\|AX-B\|_F^2
&=\operatorname{tr}((A\mathrm dX)^{\mathsf T}E+E^{\mathsf T}A\mathrm dX)\\
&=2\operatorname{tr}(E^{\mathsf T}A\mathrm dX),\\
\nabla_X\|AX-B\|_F^2&=2A^{\mathsf T}(AX-B)\in\mathbb R^{p\times q}.
\end{aligned}
$$

第一项和第二项互为转置，迹相同；选第二项是因为它已经把 $\mathrm dX$ 放在最右边。线性回归中，$A$ 存输入特征，$B$ 存观测值，$X$ 存要拟合的系数，这个函数是误差平方和。梯度为零等价于 $A^{\mathsf T}E=0$。这一条件确实足以给出最小值：把 $X$ 改成 $X+H$，新的误差平方和等于原值加 $2\operatorname{tr}(E^{\mathsf T}AH)+\|AH\|_F^2$，其中交叉项为零、最后一项非负。若 $A$ 的列线性无关，$AH=0$ 只能是 $H=0$，最优系数才唯一。

例如 $A=(1,2)^{\mathsf T}$、$B=\begin{bmatrix}1&0\\3&5\end{bmatrix}$，$X$ 为 $1\times2$，两列同时做同一种线性预测。$A^{\mathsf T}A=5$，$A^{\mathsf T}B=[7,10]$，所以 $X=[7/5,2]$。第一列残差是 $(2/5,-1/5)^{\mathsf T}$，第二列是 $(2,-1)^{\mathsf T}$；分别与 $A$ 点乘都为零，却不要求每格残差为零。

### 延伸：高斯混合模型的协方差更新

**高斯混合模型**（GMM）用多个高斯分量描述一群数据。可把一个分量想成一片有中心和散布方向的云。第 $k$ 个分量的中心是均值 $\mu_k$（$\mu$ 读作 mu），形状 $d\times1$；**协方差矩阵** $\Sigma_k$ 为 $d\times d$，对角线记各坐标的方差，非对角元记两个坐标一起变化的程度。为使这一分量有普通的 $d$ 维高斯密度，$\Sigma_k$ 必须对称正定，即沿任意非零方向 $v$ 都有 $v^{\mathsf T}\Sigma_k v>0$。其行列式为正，逆也存在。

先看单个分量的估计：已知 $n$ 个样本 $x_1,\ldots,x_n$ 都归它管。**似然**把观测到的数据固定，比较不同参数给这些数据的密度乘积；取对数以后，乘积变成和，最大的位置不变。该高斯对数似然去掉与参数无关的常数后为

$$
\ell(\mu_k,\Sigma_k)=-\frac n2\log\det\Sigma_k-\frac12\sum_{i=1}^n z_i^{\mathsf T}\Sigma_k^{-1}z_i,\qquad z_i=x_i-\mu_k.
$$

第一项来自密度的归一化，第二项按分量的散布方向衡量样本离中心有多远。这个式子也适用于只求某个分量、并已知哪些样本属于它的情形；它**不是**完整混合模型的边际对数似然。若归属未知，每个样本的混合密度要先对各分量的密度取加权和，再对这个和取对数，不能交换操作次序。

先固定 $\mu_k$，于是每个 $z_i$ 在对 $\Sigma_k$ 微分时不动。用对数行列式公式及逆矩阵公式，分别得到

$$
\begin{aligned}
\mathrm d\left(-\tfrac n2\log\det\Sigma_k\right)
&=-\tfrac n2\operatorname{tr}(\Sigma_k^{-1}\mathrm d\Sigma_k),\\
\mathrm d\left(-\tfrac12\sum_i z_i^{\mathsf T}\Sigma_k^{-1}z_i\right)
&=\tfrac12\sum_i z_i^{\mathsf T}\Sigma_k^{-1}(\mathrm d\Sigma_k)\Sigma_k^{-1}z_i\\
&=\tfrac12\operatorname{tr}\left(\Sigma_k^{-1}\left(\sum_i z_i z_i^{\mathsf T}\right)\Sigma_k^{-1}\mathrm d\Sigma_k\right).
\end{aligned}
$$

第二项从负号变成正号，是因为逆矩阵的微分自带一个负号。它本是 $1\times1$ 标量，可加上迹符号再循环移动，把 $\mathrm d\Sigma_k$ 放到末尾。记 $S_k=\frac1n\sum_i z_i z_i^{\mathsf T}$；在均值取样本平均时，这是最大似然用的样本协方差（此处除以 $n$，不是用于无偏估计的 $n-1$）。由于 $\Sigma_k^{-1}$ 与 $S_k$ 都对称，迹中 $\mathrm d\Sigma_k$ 的系数也是对称的，所以

$$
\nabla_{\Sigma_k}\ell=-\tfrac n2\Sigma_k^{-1}+\tfrac n2\Sigma_k^{-1}S_k\Sigma_k^{-1}.
$$

这里对称矩阵的变化也是对称的，上式给出在这个空间中按 Frobenius 内积表示的梯度；若只用上三角格存储参数，改一个非对角参数会同步改动两格，不能把它当成只改一格。梯度置零后，两边分别左乘和右乘 $\Sigma_k$，得 $\Sigma_k=S_k$。反过来，固定 $\Sigma_k$ 而只变 $\mu_k$ 时，$\mathrm dz_i=-\mathrm d\mu_k$，两边的 $z_i$ 各贡献一项，合起来得

$$
\mathrm d\ell=\sum_i z_i^{\mathsf T}\Sigma_k^{-1}\mathrm d\mu_k,
\qquad \nabla_{\mu_k}\ell=\Sigma_k^{-1}\sum_i z_i.
$$

因此均值的解是 $\mu_k=\frac1n\sum_i x_i$；固定任意正定 $\Sigma_k$ 时，这个均值都最优，因为偏离平均值 $u$ 会在二次和里多出 $n u^{\mathsf T}\Sigma_k^{-1}u$，而交叉项因中心化残差之和为零而抵消。

得到驻点还没说明它是最大值。若 $S_k$ 正定，记 $M=S_k^{1/2}\Sigma_k^{-1}S_k^{1/2}$，其中 $S_k^{1/2}$ 由正交对角化后把特征值开方得到。设 $M$ 的正特征值为 $t_j$。因为 $\det M=\det S_k/\det\Sigma_k$、$\operatorname{tr}M=\operatorname{tr}(\Sigma_k^{-1}S_k)$，对数似然与取 $\Sigma_k=S_k$ 时的差为 $\frac n2\sum_j(\log t_j-t_j+1)\le0$。不等式来自单变量函数 $\log t-t+1$ 在 $t=1$ 取唯一最大值 $0$；所以全部 $t_j=1$（也即 $M=I$）时才达到最大值。若 $S_k$ 奇异，它不是合法的正定解：在 $S_k$ 的零方差方向上让 $\Sigma_k$ 的方差趋于零，二次项不受该方向影响而 $-\log\det\Sigma_k$ 趋向正无穷，没有正定的有限最大似然解。

以四个样本 $(2,0)^{\mathsf T},(-2,0)^{\mathsf T},(0,1)^{\mathsf T},(0,-1)^{\mathsf T}$ 为例，均值为零。四个外积之和是 $\operatorname{diag}(8,2)$，得 $S_k=\operatorname{diag}(2,1/2)$。若从 $\Sigma_k=I$ 开始，协方差梯度是 $-2I+2S_k=\operatorname{diag}(2,-1)$：一阶上应增加第一方向的方差、减少第二方向的方差。代入 $\Sigma_k=S_k$ 后梯度为零，且两个方差都为正。

真正拟合混合模型时，常先根据当前参数估计每个样本属于各分量的概率，再固定这些概率更新参数。记第 $i$ 个样本对第 $k$ 个分量的权重为 $r_{ik}$，$N_k=\sum_i r_{ik}>0$。原推导只要把每个样本项乘 $r_{ik}$、把 $n$ 换成 $N_k$，就得 $\mu_k=\sum_i r_{ik}x_i/N_k$，$\Sigma_k=\sum_i r_{ik}(x_i-\mu_k)(x_i-\mu_k)^{\mathsf T}/N_k$，协方差的正定条件仍要检查。若没有权重分给该分量（$N_k=0$），这一更新式没有定义。逐个分量的加权更新属于固定归属权重的一步，不是直接解完整混合似然的闭式解。

### 自测

1. 为什么 $\operatorname{tr}(X\mathrm dX)$ 对应的梯度是 $X^{\mathsf T}$ 而不是 $X$？取 $X=\begin{bmatrix}1&2\\3&4\end{bmatrix}$，只让 $(\mathrm dX)_{12}=1$ 检查。
2. 若一组二维样本都落在第一坐标轴上，均值扣掉后的协方差 $S_k$ 为什么不是正定的？能不能直接把它当作普通二维高斯的协方差估计？

<details><summary>思路与答案</summary>

1. $X\mathrm dX=\begin{bmatrix}0&1\\0&3\end{bmatrix}$，迹为 $3$，所以对应梯度的 $(1,2)$ 格是 $3$，恰为 $(X^{\mathsf T})_{12}$。
2. 所有中心化样本的第二个坐标都为零，所以 $S_k$ 的第二行、第二列都为零，第二轴的方差为零。它不可逆，不能直接用作有普通二维密度的正定协方差。

</details>

## 4. Hessian 矩阵：梯度会怎样改变

梯度给出局部斜率；若从一个斜率为零的点出发，就要进一步问斜率将往哪个方向改变。把标量函数的列梯度当作一项新的向量值函数，再求它的 Jacobi 矩阵，就得到 **Hessian 矩阵**（读作「海森矩阵」）：

$$
H(x)=\nabla_x^2 f(x)=D_x(\nabla_x f)(x),\qquad
H_{ij}=\frac{\partial}{\partial x_j}\left(\frac{\partial f}{\partial x_i}\right).
$$

它是 $n\times n$。行指「哪一格梯度在变」，列指「哪个输入坐标在动」。如果 $f$ 在附近的二阶偏导都连续，常写作 $f\in C^2$，那么交换两次偏导的次序不改变结果，$H$ 是对称矩阵。仅知道某一点偏导都能写出来，并不等价于这一正则条件。

第 1 节的 $f(x)=3x_1^2+2x_1x_2+5x_2^2$ 的梯度是 $(6x_1+2x_2,2x_1+10x_2)^{\mathsf T}$，再逐行求各格的偏导得 $H=\begin{bmatrix}6&2\\2&10\end{bmatrix}$。一般地，$f(x)=x^{\mathsf T}Ax+b^{\mathsf T}x$ 的梯度是 $(A+A^{\mathsf T})x+b$，是一个仿射函数，也就是线性变换再加固定偏移。因偏移不随输入变化，$H=A+A^{\mathsf T}$；若 $A$ 对称便是 $2A$，与前例相符。

### 二阶 Taylor 近似：分开斜率和弯曲

从 $x$ 沿增量 $\Delta x$ 走可以看成一条直线 $x+t\Delta x$，用一个数 $t$ 表示已经走了多少。记 $\varphi(t)=f(x+t\Delta x)$（$\varphi$ 读作 phi），按链式法则，$\varphi'(0)=\nabla_x f(x)^{\mathsf T}\Delta x$。再对这个斜率求一次导，因 $\Delta x$ 固定，得到 $\varphi''(0)=\Delta x^{\mathsf T}H(x)\Delta x$。把单变量函数用当前位置的值、斜率和二阶导数作近似，即得到 **二阶 Taylor 近似**（Taylor 读作「泰勒」）：

$$
f(x+\Delta x)=f(x)+\nabla_x f(x)^{\mathsf T}\Delta x+\tfrac12\Delta x^{\mathsf T}H(x)\Delta x+o(\|\Delta x\|_2^2).
$$

$o(\|\Delta x\|_2^2)$ 表示误差除以 $\|\Delta x\|_2^2$ 趋于零；在附近 $C^2$ 时这一近似成立。系数 $1/2$ 使得 $\tfrac12\varphi''(0)t^2$ 的二阶导数恰等于 $\varphi''(0)$。二次项的形状是 $(1\times n)(n\times n)(n\times1)$，所以加到函数值上的是一个数。

以 $f(x)=3x_1^2+2x_1x_2+5x_2^2$ 为例，从 $x=(1,2)^{\mathsf T}$ 走 $\Delta x=(0.1,-0.2)^{\mathsf T}$，起点函数值为 $27$，一阶项为 $10\cdot0.1-22\cdot0.2=-3.4$。二阶项为 $3(0.1)^2+2(0.1)(-0.2)+5(0.2)^2=0.19$，故预测值是 $23.79$。直接代入 $(1.1,1.8)$ 得 $3.63+3.96+16.20=23.79$；函数本来就是二次的，所以这里二阶展开没有误差。

### 哪些方向向上弯，哪些方向向下弯

沿单位方向 $v$ 的二阶变化率为 $v^{\mathsf T}Hv$。对称的 $H$ 可以**正交对角化**：取单位正交特征向量组成矩阵 $Q$，有 $Q^{\mathsf T}HQ=\operatorname{diag}(\lambda_1,\ldots,\lambda_n)$，其中 $\lambda$ 读作 lambda。若 $v$ 在这组方向里的坐标为 $c=Q^{\mathsf T}v$，则 $v^{\mathsf T}Hv=\sum_i\lambda_i c_i^2$。沿第 $i$ 个单位特征方向走，二阶变化率恰为 $\lambda_i$：正的向上弯，负的向下弯，绝对值越大，二阶变化越快。这里说的是直线截面上的二阶导数，不是在说函数值肯定会立刻上升或下降；一阶斜率仍可能占主导。

在**驻点**（梯度为零的点），二阶项才直接决定非退化情形的局部极值。例如 $f(x)=a x_1^2+b x_2^2$ 有 $H=\operatorname{diag}(2a,2b)$，两条坐标轴就是特征方向：

| 在原点的二阶情况 | 沿坐标轴看到的变化 | 结论 |
| --- | --- | --- |
| $a=1,b=2$ | 沿两条轴分别增加 $t^2,2t^2$ | 碗底，最小值 |
| $a=-1,b=-2$ | 沿两条轴分别减少 $t^2,2t^2$ | 山顶，最大值 |
| $a=1,b=-2$ | 一条轴增加 $t^2$，另一条减少 $2t^2$ | 既非局部最小也非局部最大，是鞍点 |

一般地，在驻点且 $f$ 在附近为 $C^2$ 时，若 $H$ 正定（所有特征值为正），由最小特征值可把二次项从下方界为正的常数乘 $\|\Delta x\|_2^2$，余项比它小，故是严格局部最小；负定（所有特征值为负）同理给出严格局部最大；特征值有正有负时，沿两种方向可获得符号相反的变化，是鞍点。若有零特征值且没有正负并存，二阶信息可能不够：$t^4,-t^4,t^3$ 在 $0$ 的一、二阶导数都为零，分别是最小、最大和非极值。梯度非零时，即使 Hessian 正定也不意味着当前点是最小值，例如 $f(t)=t^2$ 在 $t=1$。

### 延伸：高阶张量与多元 Taylor 展开

标量函数的 $k$ 阶导数 $\nabla^k f(x_0)$ 是 $k$ 阶张量：每再求一次偏导，就多一个说明「对哪个坐标求导」的下标。给定增量 $\Delta=x-x_0$，记 $\Delta^{\otimes k}$ 为 $k$ 份 $\Delta$ 的张量外积，其第 $(i_1,\ldots,i_k)$ 格是 $\Delta_{i_1}\cdots\Delta_{i_k}$。零阶约定为 $\nabla^0f=f$、$\Delta^{\otimes 0}=1$。

沿直线 $x_0+t\Delta$ 每求一次导，就按链式法则增加一个来自 $\Delta$ 的因子。所以在 $t=0$ 的 $k$ 阶导数为全缩并 $\langle\nabla^k f(x_0),\Delta^{\otimes k}\rangle$，即所有对应格乘积之和。若 $f$ 在 $x_0$ 附近具有连续的直到 $N$ 阶导数，沿直线应用 Taylor 定理，得到 $N$ 次 Taylor 多项式与余项：

$$
f(x_0+\Delta)=\underbrace{\sum_{k=0}^N\frac1{k!}\langle\nabla^k f(x_0),\Delta^{\otimes k}\rangle}_{T_N(x_0+\Delta)}+o(\|\Delta\|_2^N)\qquad(N\ge1).
$$

其中 $k!=1\cdot2\cdots k$，$0!=1$。一阶项是 $\nabla f(x_0)^{\mathsf T}\Delta$，含有步长；若 $\Delta\ne0$，它等于单位方向导数乘以 $\|\Delta\|_2$。二阶项正是 $\tfrac12\Delta^{\mathsf T}H(x_0)\Delta$。

若函数在该点附近由其 Taylor 级数表示（例如解析函数在其收敛邻域内），才可把上限写成 $\infty$，并把无穷和等同于函数值。一直能求导并不保证这个等号：例如函数在 $t\ne0$ 时为 $e^{-1/t^2}$，在 $0$ 为零；其任意阶导数在 $0$ 都为零，故 Taylor 级数恒为零，但函数在非零处为正。原因是每次在非零处求导都是 $1/t$ 的某个多项式乘 $e^{-1/t^2}$，而指数衰减胜过任意次幂，逐次取差商在零处都得到零。

**算例：**求 $f(x,y)=x^2+2xy+y^3$ 在 $(1,2)$ 的 Taylor 展开，这里 $x,y$ 是两个标量坐标。逐阶求导并代入：

| 级别 | 求出的量 | 在 $(1,2)$ 的值 |
| --- | --- | --- |
| 函数值 | $x^2+2xy+y^3$ | $1+4+8=13$ |
| 一阶 | $(2x+2y,2x+3y^2)^{\mathsf T}$ | $(6,14)^{\mathsf T}$ |
| 二阶 | $\begin{bmatrix}2&2\\2&6y\end{bmatrix}$ | $\begin{bmatrix}2&2\\2&12\end{bmatrix}$ |
| 三阶 | 只有对 $y$ 连续求三次偏导才不为零 | $\partial^3 f/\partial y^3=6$ |

令 $u=x-1,v=y-2$。二阶项由两个非对角元各贡献一个 $2uv$，再除以 $2$ 后给出 $u^2+2uv+6v^2$；三阶项为 $6v^3/3!=v^3$，所有更高阶导数为零。故这是一个精确等式：

$$
f(x,y)=13+6u+14v+u^2+2uv+6v^2+v^3.
$$

例如 $(x,y)=(2,1)$ 时，$(u,v)=(1,-1)$，上式给出 $13+6-14+1-2+6-1=9$，与直接代入的 $4+4+1=9$ 一致。

### 自测

1. 求 $f(x_1,x_2)=2x_1^2-4x_1x_2+x_2^2+3x_2$ 的 Hessian。沿第一轴和沿 $(1,1)^{\mathsf T}/\sqrt2$，二阶变化率各是多少？
2. 若 $f(x,y)=x^2+y^4$，用原点的 Hessian 能否单独断定严格局部最小？从原函数看，结论是什么？

<details><summary>思路与答案</summary>

1. $H=\begin{bmatrix}4&-4\\-4&2\end{bmatrix}$。沿第一轴是 $4$；沿另一单位方向是 $(4-4-4+2)/2=-1$。
2. $H=\operatorname{diag}(2,0)$，二阶项无法判断第二轴，不能单靠它断定。原式的两项都非负，且只有同时 $x=y=0$ 才为零，所以原点确是严格局部最小，甚至是唯一的全局最小。

</details>

## 5. 链式法则：沿中间量传递变化

把 $x$ 先送进 $F$ 得到中间向量 $u$，再送进 $G$ 得到 $y$。某个输入 $x_j$ 可能同时改变许多格 $u_k$；每格 $u_k$ 又会影响输出 $y_i$。所以「$x_j$ 对 $y_i$ 的影响」不是任选一条路径的乘积，而是把经过每格 $u_k$ 的贡献乘出来再相加。

### Jacobi 布局与梯度布局的乘法顺序

令 $F:\mathbb R^n\to\mathbb R^p$、$G:\mathbb R^p\to\mathbb R^m$，且在相关点可微。对每个输出格 $i$ 和输入格 $j$，

$$
\frac{\partial y_i}{\partial x_j}=\sum_{k=1}^p\frac{\partial y_i}{\partial u_k}\frac{\partial u_k}{\partial x_j}.
$$

右侧就是 $D_uG$ 的第 $i$ 行乘 $D_xF$ 的第 $j$ 列。因此 **矩阵链式法则**是

$$
\underbrace{D_x(G\circ F)}_{m\times n}
=\underbrace{D_uG}_{m\times p}\,\underbrace{D_xF}_{p\times n}.
$$

两因子分别在当前的 $u=F(x)$ 和 $x$ 处计算。把一个输入增量放在最右边，实际计算先用右边的 $D_xF$ 得到中间增量，再用左边的 $D_uG$ 得到输出增量。形状中间的两个 $p$ 对应同一组中间变量。

在**梯度布局**里，对整个 Jacobi 等式取转置，乘积次序必须反过来：

$$
\underbrace{\nabla_x(G\circ F)}_{n\times m}
=\underbrace{\nabla_x F}_{n\times p}\,\underbrace{\nabla_u G}_{p\times m}.
$$

这是易混淆点：Jacobi 的书写顺序是外层在左、内层在右；梯度布局反过来，内层在左、外层在右。如果 $G$ 的输出为标量 $L$，右端可读成「先有下游梯度 $\nabla_u L$，然后左乘 $(D_xF)^{\mathsf T}$ 把它传回 $x$」。书写次序和真正施加到列向量上的次序不能混为一谈。

对 $h_k=F_k(h_{k-1})$、$k=1,\ldots,K$，在相邻两段反复用同一法则，得到

$$
\begin{aligned}
D_{h_0}h_K&=(D_{h_{K-1}}F_K)\cdots(D_{h_1}F_2)(D_{h_0}F_1),\\
\nabla_{h_0}h_K&=(\nabla_{h_0}F_1)(\nabla_{h_1}F_2)\cdots(\nabla_{h_{K-1}}F_K).
\end{aligned}
$$

**算例一：线性映射后算长度平方。** 令 $u=Ax$、$y=u^{\mathsf T}u$，其中 $A$ 为 $p\times n$。$D_xy$ 是一个 $1\times n$ 行，计算如下：

$$
D_xy=(2u^{\mathsf T})A=2x^{\mathsf T}A^{\mathsf T}A,\qquad
\nabla_x y=2A^{\mathsf T}Ax.
$$

例如 $A=[2,-1]$、$x=(1,3)^{\mathsf T}$ 时，$u=-1$，$D_xy=-2[2,-1]=[-4,2]$，所以梯度是 $(-4,2)^{\mathsf T}$。展开 $y=(2x_1-x_2)^2$ 也得到相同结果。

**算例二：三维输出逐元素取余弦。** 令 $u=Ax+b$，其中 $x\in\mathbb R^2$、$A\in\mathbb R^{3\times2}$、$b\in\mathbb R^3$，输出 $y=(\cos u_1,\cos u_2,\cos u_3)^{\mathsf T}$。每个输出只依赖相同下标的中间格，故 $D_u y=\operatorname{diag}(-\sin u_1,-\sin u_2,-\sin u_3)$。于是

$$
D_x y=\operatorname{diag}(-\sin u_i)A\in\mathbb R^{3\times2},\qquad
\nabla_x y=A^{\mathsf T}\operatorname{diag}(-\sin u_i)\in\mathbb R^{2\times3}.
$$

取 $x=(0,0)^{\mathsf T}$、$A=\begin{bmatrix}1&2\\-1&3\\4&0\end{bmatrix}$、$b=(0,\pi/2,-\pi/2)^{\mathsf T}$，其中 $\pi$（pi）是圆周率，则 $u=b$。对角系数为 $0,-1,1$，左乘 $A$ 就是把三行分别乘以这三个数，$D_xy=\begin{bmatrix}0&0\\1&-3\\4&0\end{bmatrix}$，梯度布局则转置。此时改变 $x_2$，只让第二个输出产生非零的一阶变化，其斜率为 $-3$。

### 延伸：张量链式法则

输入或输出是矩阵时，同样要把经过所有中间格的贡献相加，只是每一格可能用不止一个下标定位。设 $X$ 为 $p$ 阶、$U=F(X)$ 为 $q$ 阶、$Y=G(U)$ 为 $r$ 阶。左因子 $\nabla_X F$ 有 $p+q$ 个下标，右因子 $\nabla_U G$ 有 $q+r$ 个下标。把左因子**末尾** $q$ 个和右因子**开头** $q$ 个下标一一配对缩并：

$$
[\nabla_X Y]_{i_1\cdots i_p j_1\cdots j_r}
=\sum_{k_1,\ldots,k_q}
[\nabla_X F]_{i_1\cdots i_p k_1\cdots k_q}
[\nabla_U G]_{k_1\cdots k_q j_1\cdots j_r}.
$$

每对中间下标都表示 $U$ 的同一个坐标位置，求和后消失，只剩 $X,Y$ 的 $p+r$ 个下标。有时简记成 $(\nabla_X F)(\nabla_U G)$，此处并置就表示这些缩并，并不是对任意高阶张量照搬普通矩阵乘法。三个变量都是向量时，中间只有一个下标，恰好回到梯度布局的矩阵乘法。

例如 $U=Ax$，$A$ 为 $2\times3$、$x=(2,-3,1)^{\mathsf T}$ 固定，令 $Y=u_1-2u_2$。第 2 节已算出两个 $2\times3$ 输出切片，$\nabla_U Y=(1,-2)^{\mathsf T}$。中间下标 $k$ 遍历两个输出，第一张表乘 $1$，第二张乘 $-2$ 再相加，得

$$
\nabla_A Y=\begin{bmatrix}2&-3&1\\-4&6&-2\end{bmatrix}.
$$

例如这一结果的 $(2,2)$ 格是 $6$：$a_{22}$ 对 $u_2$ 的影响为 $-3$，$u_2$ 对 $Y$ 的影响为 $-2$，它们的乘积为 $6$。最终输出是标量，梯度回到 $A$ 的原形状。

### 自测

1. 若 $u=(x_1+x_2,x_1-x_2)^{\mathsf T}$、$y=3u_1+u_2$，分别用两种布局求 $x$ 的导数。$x_2$ 经过两条路径的贡献各是多少？
2. 若 $X,U,Y$ 分别是 $3\times2$ 的矩阵、$2\times4$ 的矩阵、长度为 $5$ 的列向量，$\nabla_X F$ 和 $\nabla_U G$ 各是什么形状？缩并之后呢？

<details><summary>思路与答案</summary>

1. $D_xy=[3,1]\begin{bmatrix}1&1\\1&-1\end{bmatrix}=[4,2]$，$\nabla_x y=\begin{bmatrix}1&1\\1&-1\end{bmatrix}^{\mathsf T}(3,1)^{\mathsf T}=(4,2)^{\mathsf T}$。$x_2$ 经 $u_1$ 贡献 $3\cdot1=3$，经 $u_2$ 贡献 $1\cdot(-1)=-1$，合计 $2$。
2. 分别为 $3\times2\times2\times4$ 与 $2\times4\times5$。中间 $2\times4$ 对应的两个下标被缩并，留下 $3\times2\times5$。

</details>

## 6. 反向传播：梯度为什么可以从后往前算

### 一张小计算图，两种行走方向

设标量输入为 $x$，权重为 $w$，偏置为 $b$；算 $z=wx+b$，再作非线性变换 $a=z^2$，最后用目标 $y$ 算损失 $L=(a-y)^2/2$。**损失**是用一个数衡量预测与目标差异的函数。**计算图**把中间值和输入画成结点：一条正向箭头表示后一个结点的计算依赖前一个结点。

![由输入、权重、偏置和目标组成的损失计算图](images/gradient-flow.svg)

按依赖方向读图：$w,x,b$ 一起汇入 $z$，只有算出 $z$ 才能得到 $a$；到最后，预测 $a$ 与目标 $y$ 在 $L$ 汇合。**反向传播**则从 $L$ 开始，沿这些依赖反着传梯度：先得 $L$ 对 $a$ 的斜率，再乘 $a$ 对 $z$ 的斜率，得到一个可复用的 $L$ 对 $z$ 的斜率，用它分别传给 $w,x,b$。目标 $y$ 只与 $L$ 有直接依赖；若要计算对 $y$ 的导数，在这条边上直接计算，训练时通常固定目标不更新它。反着走的是梯度计算顺序，不是把平方或损失函数求逆。

取 $w=2,x=3,b=-1,y=21$，正向算得 $z=5,a=25,L=8$。反向从 $\partial L/\partial L=1$ 开始：

| 要找的斜率 | 用到的局部斜率 | 结果 |
| --- | --- | --- |
| $\partial L/\partial a$ | $a-y=4$ | $4$ |
| $\partial L/\partial z$ | $\partial a/\partial z=2z=10$ | $4\cdot10=40$ |
| $\partial L/\partial w$ | $\partial z/\partial w=x=3$ | $40\cdot3=120$ |
| $\partial L/\partial x$ | $\partial z/\partial x=w=2$ | $40\cdot2=80$ |
| $\partial L/\partial b$ | $\partial z/\partial b=1$ | $40$ |
| $\partial L/\partial y$ | $y-a=-4$ | $-4$ |

同一个中间梯度 $40$ 不用分别为三个上游输入重算。若某结点还同时流向多个后续运算，就应把每条路径传回的贡献相加，而不是用最后一条覆盖。例如若把损失改成 $L+a$，$a$ 同时通往平方损失和附加项，$\partial(L+a)/\partial a=4+1=5$，继而 $\partial(L+a)/\partial z=50$。

### 从一个结点到多层前馈网络

**前馈网络**按层依次传递输入。令 $x_0$ 是输入（例如一张图像的像素列向量），第 $i$ 个变换从 $x_i$ 得到 $x_{i+1}$，下标 $i$ 从 $0$ 到 $K-1$：

$$
z_i=W_i x_i+b_i,\qquad x_{i+1}=\sigma_i(z_i),\qquad
W_i\in\mathbb R^{n_{i+1}\times n_i},\quad b_i,z_i,x_{i+1}\in\mathbb R^{n_{i+1}}.
$$

$z_i$ 称为**预激活**，$\sigma_i$（sigma）是逐元素应用的**激活函数**，例如 sigmoid（把实数平滑地挤到 $0$ 与 $1$ 之间）、双曲正切 $\tanh$（输出在 $-1$ 与 $1$ 之间），或线性整流函数 ReLU（$\max(0,z)$）。有了逐层复合，输出 $x_K$ 才能包含多次变换。记第 $i$ 层参数为 $\theta_i=(W_i,b_i)$（$\theta$ 读作 theta），$\theta$ 表示所有层的参数；给定观测列向量 $y$，本节接下来的网络算例采用**不带** $1/2$ 的平方损失 $L(\theta)=\|y-x_K\|_2^2$。

先正向算出各层的 $x_i,z_i$，再从末层开始反算。记 $g_i=\nabla_{x_i}L$。对于层函数 $F_{i+1}:x_i\mapsto x_{i+1}$，

$$
g_K=2(x_K-y),\qquad g_i=(D_{x_i}F_{i+1})^{\mathsf T}g_{i+1}.
$$

而第 $i$ 层参数的梯度共享右侧的 $g_{i+1}$：分别用 $\nabla_{W_i}x_{i+1}$ 或 $\nabla_{b_i}x_{i+1}$ 与它缩并。比如 $g_{K-1}=(D_{x_{K-1}}F_K)^{\mathsf T}g_K$ 算好后，既能求出第 $K-2$ 层的参数梯度，又能继续计算 $g_{K-2}$，不必每次从 $L$ 展开一条完整的长链。训练算法用这些梯度选择怎样改参数；**反向传播本身只算梯度，不做参数更新**。

实际计算还可以跳过构造整张 Jacobi 矩阵。逐元素激活的 Jacobi 是对角矩阵，只需把上游梯度的每一格乘以该格激活的斜率。记 $e_i=\nabla_{z_i}L$，$\odot$ 表示逐元素相乘，则

$$
\begin{aligned}
e_i&=g_{i+1}\odot\sigma_i'(z_i) &&(n_{i+1}\times1),\\
\nabla_{b_i}L&=e_i &&(n_{i+1}\times1),\\
\nabla_{W_i}L&=e_i x_i^{\mathsf T} &&(n_{i+1}\times n_i),\\
g_i&=W_i^{\mathsf T}e_i &&(n_i\times1).
\end{aligned}
$$

这些式子在所用激活可微的位置成立；ReLU 在 $0$ 没有通常的导数，计算框架在该点采用约定值（通常为 $0$），不应把这个约定当成它在 $0$ 可微。对偏置，$z_i$ 相应位置直接加上 $b_i$ 的一格；对输入，$D_{x_i}z_i=W_i$，所以用转置向回传。对 $W_i$，逐格读 $z_i$ 可知其第 $k$ 个输出对权重第 $(a,b)$ 格的偏导为 $\delta_{ka}(x_i)_b$，形状为 $n_{i+1}\times n_i\times n_{i+1}$。跟 $e_i$ 缩并最后一个下标，剩下第 $(a,b)$ 格的 $(e_i)_a(x_i)_b$，正是上表的外积，不必显式创建三阶数组。

### 两层网络完整算例

给定输入 $x_0=(1,1)^{\mathsf T}$，目标 $y=[2]$ 是长度为 $1$ 的列向量。第一层用 sigmoid $\sigma_0(z)=1/(1+e^{-z})$，第二层用恒等函数 $\sigma_1(z)=z$。各参数为

$$
W_0=\begin{bmatrix}1&-1\\-1&1\end{bmatrix},\quad b_0=\begin{bmatrix}0\\0\end{bmatrix},\qquad
W_1=[1,1],\quad b_1=[0].
$$

在正向过程中，$W_0$ 的每行与 $x_0$ 点乘都得到 $0$，故 $z_0=(0,0)^{\mathsf T}$，$x_1=(1/2,1/2)^{\mathsf T}$；接着 $z_1=x_2=[1]$，得到 $L=\|[2]-[1]\|_2^2=1$。

先对输出求导：$g_2=2(x_2-y)=[-2]$，因第二层的激活是恒等，$e_1=g_2=[-2]$。于是

$$
\nabla_{W_1}L=[-2][1/2,1/2]=[-1,-1],\quad
\nabla_{b_1}L=[-2],\quad
 g_1=W_1^{\mathsf T}e_1=(-2,-2)^{\mathsf T}.
$$

第一层逐格的 sigmoid 斜率由一元求导得到 $\sigma_0'(z)=e^{-z}/(1+e^{-z})^2=\sigma_0(z)(1-\sigma_0(z))$，在两个预激活 $0$ 处均为 $1/4$。所以 $e_0=g_1\odot(1/4,1/4)^{\mathsf T}=(-1/2,-1/2)^{\mathsf T}$，这也是 $\nabla_{b_0}L$。关于矩阵 $W_0$ 的梯度，要把 $\nabla_{W_0}z_0$ 的末下标与 $e_0$ 的下标缩并：

$$
[\nabla_{W_0}L]_{ab}=\sum_{k=1}^2\delta_{ka}(x_0)_b(e_0)_k=(e_0)_a(x_0)_b,
\qquad
\nabla_{W_0}L=\begin{bmatrix}-1/2\\-1/2\end{bmatrix}[1,1]
=\begin{bmatrix}-1/2&-1/2\\-1/2&-1/2\end{bmatrix}.
$$

例如只增加 $(W_0)_{12}$ 一点，第一格预激活随之增加，第二格不变；接着 sigmoid 只传下 $1/4$ 倍的变化，第二层对此的局部权重为 $1$，最后损失对输出的斜率为 $-2$，故总斜率确为 $-1/2$。如果还要求对输入的梯度，这时 $g_0=W_0^{\mathsf T}e_0=(0,0)^{\mathsf T}$：第一层两个结点沿同一输入坐标的贡献正好抵消，不能据此说所有权重梯度也为零。

### 自测

1. 在标量图 $z=wx+b,a=z^2,L=(a-y)^2/2$ 中，若 $z=0$ 但 $y\ne0$，$\partial L/\partial a$ 与 $\partial L/\partial w$ 分别是什么？为什么不矛盾？
2. 一层网络的输入有 $4$ 格，输出有 $3$ 格。若实际反传到预激活的梯度为 $(2,0,-1)^{\mathsf T}$，输入为 $(1,3,-2,0)^{\mathsf T}$，权重梯度哪一行、哪一列为零？第 $(3,2)$ 格是多少？

<details><summary>思路与答案</summary>

1. $\partial L/\partial a=-y$ 非零，但 $\partial a/\partial z=2z=0$，链上的梯度传不到 $w$，因此 $\partial L/\partial w=0$。前者说改预测能改变损失，后者说这时小幅改权重不产生一阶预测变化。
2. $\nabla_W L=(2,0,-1)^{\mathsf T}[1,3,-2,0]$。第二行和第四列为零，第 $(3,2)$ 格是 $(-1)\cdot3=-3$，形状为 $3\times4$。

</details>

## 本章小结与习题

| 遇到的问题 | 先选什么工具 | 形状检查 |
| --- | --- | --- |
| 多个参数只影响一个标量，想知道逐格斜率 | 梯度 | 跟参数同形 |
| 想把列向量输入的变化送给多分量输出 | Jacobi 矩阵 | 输出维数 $\times$ 输入维数 |
| 想把输出端的标量损失梯度传回输入 | 转置后的 Jacobi 或张量缩并 | 输出下标消去，留下输入形状 |
| 目标里有迹、逆或行列式，逐格求导太长 | $\mathrm dX$ 法 | 比对 $\operatorname{tr}(G^{\mathsf T}\mathrm dX)$，不是 $\operatorname{tr}(G\mathrm dX)$ |
| 想区分斜率与弯曲，判断驻点附近的形态 | Hessian 与 Taylor 展开 | Hessian 为 $n\times n$；二次项为标量 |
| 很多层都依赖同一个最终损失 | 反向传播 | 复用已算的中间梯度；多条路径的贡献相加 |

下一章研究凸集与凸函数，将用这里的二阶信息判断函数是否沿各方向向上弯，并进一步区分局部最优和全局最优。

1. **两种布局与线性预测。** 令 $u=(2x_1+x_2,x_2-x_1,x_1)^{\mathsf T}$、$y=(u_1+2u_2,u_2-u_3)^{\mathsf T}$。求 $D_x y$ 与 $\nabla_x y$。从任意 $x$ 出发把 $x_1$ 提高 $0.1$，输出两格各变多少？

   <details><summary>思路与答案</summary>

   $D_u y=\begin{bmatrix}1&2&0\\0&1&-1\end{bmatrix}$、$D_xu=\begin{bmatrix}2&1\\-1&1\\1&0\end{bmatrix}$，乘积为 $D_xy=\begin{bmatrix}0&3\\-2&1\end{bmatrix}$，故 $\nabla_xy=\begin{bmatrix}0&-2\\3&1\end{bmatrix}$。第一列乘 $0.1$ 得到精确变化 $(0,-0.2)^{\mathsf T}$。第一输出对 $x_1$ 的两条路径抵消了。

   </details>

2. **从迹读梯度。** 设 $f(X)=\operatorname{tr}(X^3)$，$X=\begin{bmatrix}1&2\\0&3\end{bmatrix}$。求梯度，预测只把 $x_{21}$ 增加小量 $t$ 时的一阶变化，并用 $\operatorname{tr}\left(\begin{bmatrix}1&2\\t&3\end{bmatrix}^3\right)$ 检验。

   <details><summary>思路与答案</summary>

   微分为 $3\operatorname{tr}(X^2\mathrm dX)$，故梯度为 $3(X^2)^{\mathsf T}=\begin{bmatrix}3&0\\24&27\end{bmatrix}$。一阶变化是 $24t$。把改变后的矩阵平方，得到 $\begin{bmatrix}1+2t&8\\4t&9+2t\end{bmatrix}$，再乘一次原本带 $t$ 的矩阵，两格对角元为 $1+10t$ 和 $27+14t$，迹正好为 $28+24t$。

   </details>

3. **软归属的协方差。** 某二维高斯分量对三个样本 $(0,0)^{\mathsf T},(2,0)^{\mathsf T},(0,2)^{\mathsf T}$ 的固定归属权重分别为 $1,1/2,1/2$，求均值与协方差更新，判断所得协方差是否正定。

   <details><summary>思路与答案</summary>

   有效样本数为 $N_k=2$，加权均值是 $(1/2,1/2)^{\mathsf T}$。从加权原始二阶矩扣掉均值外积：$\sum_i r_{ik}x_ix_i^{\mathsf T}/N_k$ 是 $I$；因此协方差为 $I-\begin{bmatrix}1/4&1/4\\1/4&1/4\end{bmatrix}=\begin{bmatrix}3/4&-1/4\\-1/4&3/4\end{bmatrix}$。沿 $(1,1)^{\mathsf T}$ 和 $(1,-1)^{\mathsf T}$ 的特征值分别为 $1/2$ 和 $1$，都为正。

   </details>

4. **二阶信息的边界。** 在原点展开 $f(x,y)=x^2+2xy+y^2-y^4$。给出梯度、Hessian 和二阶 Taylor 多项式，它看起来像一个谷吗？原点是否真是极小点？

   <details><summary>思路与答案</summary>

   原点的梯度为零，$H=\begin{bmatrix}2&2\\2&2\end{bmatrix}$，二阶 Taylor 多项式为 $(x+y)^2$，是非负的，沿 $x=-y$ 是平的。但沿这条线原函数等于 $-y^4<0$（$y\ne0$），沿 $y=0$ 则是 $x^2>0$（$x\ne0$）。原点不是极小点，也不是极大点，决定平坦方向的是高阶项。

   </details>

5. **手算带分支的反传。** 给定 $x=(1,2)^{\mathsf T}$，$W=\begin{bmatrix}1&1\\2&0\end{bmatrix}$，$z=Wx$，令 $p=z_1+z_2$、$q=z_1-z_2$，损失 $L=p^2/2+q^2$。求 $\nabla_z L$、$\nabla_W L$、$\nabla_x L$。

   <details><summary>思路与答案</summary>

   正向得 $z=(3,2)^{\mathsf T}$、$p=5,q=1$。反传到 $p,q$ 的斜率分别是 $5,2$；传回 $z$ 的贡献相加：$\nabla_z L=5(1,1)^{\mathsf T}+2(1,-1)^{\mathsf T}=(7,3)^{\mathsf T}$。权重梯度为 $(7,3)^{\mathsf T}[1,2]=\begin{bmatrix}7&14\\3&6\end{bmatrix}$；输入梯度为 $W^{\mathsf T}(7,3)^{\mathsf T}=(13,7)^{\mathsf T}$。不合并两条分支就会漏掉一部分梯度。

   </details>

参考：《人工智能数学基础》课程讲义，第五章「矩阵微分」。
