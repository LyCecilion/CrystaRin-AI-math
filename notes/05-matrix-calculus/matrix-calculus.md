# 第五章 矩阵微分

把 $1$ 和 $2$ 加起来，得到 $3$。再把第一个数翻倍，得到 $2$。

我们给这两个结果打个分，越低越好。打分的规则是：先算它们的和与差，把和的平方取一半，再加上差的平方。现在和是 $5$，差是 $1$，得分就是 $5^2/2+1^2=13.5$。

现在只改第一步。原来第二个数照原样加进去，我们能不能给它少算一点，比如只算九成？

这次第一步得到 $1+0.9\times2=2.8$，第二步仍得到 $2$。和与差都少了 $0.2$，新分数是

$$
\frac{4.8^2}{2}+0.8^2=11.52+0.64=12.16.
$$

从 $1$ 调到 $0.9$ 的这个乘数叫作**权重**。如果有很多权重可以调，每调一个就从头算一遍，光是那个没变的 $2$ 就得反复算好多次。我们能不能从算过的 $5$ 和 $1$ 看出，改哪个权重对分数的影响更大？

## 偏导数与梯度

### 权重矩阵与单个权重的偏导数

先把所有能调的乘数写出来。第二步只用第一个数，可以看作给第二个数乘了 $0$：

$$
\begin{aligned}
z_1&=1\times1+1\times2=3,\\
z_2&=2\times1+0\times2=2.
\end{aligned}
$$

把每行的两个乘数摘出来，排成一张两行两列的表，叫作**矩阵**。两个输入竖着排成一列，叫作**列向量**。刚才的两行算式就写成

$$
W=\begin{bmatrix}1&1\\2&0\end{bmatrix},\qquad
x=\begin{bmatrix}1\\2\end{bmatrix},\qquad
z=Wx=\begin{bmatrix}3\\2\end{bmatrix}.
$$

这里的乘法是逐行算数量积：拿 $W$ 的一行与 $x$ 对应相乘再相加，得到 $z$ 的一格。于是行号告诉我们算的是哪个结果，列号告诉我们乘的是哪个输入。刚才动的是第一行第二列，记作 $w_{12}$。

我们把最后要压低的分数叫作**损失**，记作 $L$。为了分清哪一步在变，给和与差也起个名字：

$$
p=z_1+z_2,\qquad q=z_1-z_2,\qquad L=\tfrac12 p^2+q^2.
$$

固定 $x$ 和另外三个权重，只把 $w_{12}$ 从 $1$ 改为 $1+h$。它乘的是 $2$，所以 $z_1$ 增加 $2h$，$z_2$ 不动。顺着算下去，$p$ 和 $q$ 各增加 $2h$：

$$
\begin{aligned}
L_{\text{新}}-L_{\text{原}}
&=\frac{(5+2h)^2-5^2}{2}+(1+2h)^2-1^2\\
&=10h+2h^2+4h+4h^2=14h+6h^2.
\end{aligned}
$$

当 $h\ne0$ 时，分数的变化除以权重的变化是 $14+6h$。让 $h$ 趋近于零，得到切线斜率 $14$。有好几个数能变，但求斜率时只让其中一个变，这样求出的导数叫作**偏导数**，写作

$$
\frac{\partial L}{\partial w_{12}}=14.
$$

所以权重减 $0.1$ 时，只看一次项会预计损失减少 $1.4$。实际少了 $1.34$，正好多出一个 $6\times0.1^2=0.06$。偏导数说的是当前位置的斜率，不保证走出一大步以后还是这个斜率。

### 分支上的链式法则

刚才的 $14$ 来自 $10+4$。把平方展开前，有没有办法分别认出这两个数？

先看和这条路。$p$ 变一点，$p^2/2$ 的斜率就是 $p$，当前为 $5$。而 $w_{12}$ 变 $h$，$p$ 就变 $2h$。因此这条路贡献 $5\times2=10$。差这条路上，$q^2$ 的斜率是 $2q=2$，贡献 $2\times2=4$。

这里用了**链式法则**：一个量的变化经过连续几步，每一步把传来的微小变化乘上本步的斜率；若几条路同时影响最终结果，就把贡献相加。相乘的依据是，比如第一步的一次项为 $ah$，第二步把它乘以 $b$，得到 $bah$。相加的依据是，两项的和变了多少，正好是各自的变化之和。

再看一眼，两条路都经过 $z_1$。不妨先算一次 $z_1$ 对损失的影响，以后凡是改到 $z_1$ 的权重都可以用它。$z_1$ 增加一点，和与差同向增加；$z_2$ 增加一点，和增加，差却减少：

$$
\begin{aligned}
\frac{\partial L}{\partial z_1}&=5\times1+2\times1=7,\\
\frac{\partial L}{\partial z_2}&=5\times1+2\times(-1)=3.
\end{aligned}
$$

现在 $w_{12}$ 的斜率只要算 $7\times2=14$。换成 $w_{11}$，仍然只影响 $z_1$，但乘的是第一个输入，所以改算 $7\times1=7$。第二行的两个权重都只影响 $z_2$，用 $3$ 分别乘以两个输入就行了。

### 列梯度与矩阵梯度

损失只有一个数，这样的输出叫作**标量**。把标量对各个变量的偏导放回变量原来的位置，就得到**梯度**，记号 $\nabla$ 读作 nabla。对列向量求导写成一列，对矩阵求导写成同形的表：

$$
\nabla_z L=\begin{bmatrix}7\\3\end{bmatrix},\qquad
\nabla_W L=\begin{bmatrix}7\times1&7\times2\\3\times1&3\times2\end{bmatrix}
=\begin{bmatrix}7&14\\3&6\end{bmatrix}.
$$

这张表中最大的数是 $14$。如果只许动一个权重，且都减少同样微小的量，按一次项估计，我们开头挑的那一格确实能让损失降得最多。

整个结果也可以一次乘出来。把原来的行变成列、列变成行，叫作**转置**，用右上角的 $\mathsf T$ 表示。比如 $x^{\mathsf T}=[1,2]$，所以

$$
\nabla_W L=\begin{bmatrix}7\\3\end{bmatrix}[1,2]
=(\nabla_z L)x^{\mathsf T}.
$$

左边的列每行只有一个数，右边的行每列也只有一个数，算一格时只乘一对数。这种保留所有配对结果的乘法叫作**外积**。反过来算 $x^{\mathsf T}\nabla_z L$ 就成了 $1\times7+2\times3=13$，四格压成了一个数，连哪个权重该配哪个斜率也看不出来了。

一般地，$W\in\mathbb R^{m\times n}$ 表示 $m$ 行 $n$ 列的实矩阵，$x\in\mathbb R^n$ 表示含 $n$ 个实数的列向量。对 $z=Wx$，固定 $x$，假定损失只通过 $z$ 依赖这些权重。第 $i$ 行的计算写成

$$
z_i=w_{i1}x_1+w_{i2}x_2+\cdots+w_{in}x_n
=\sum_{j=1}^{n}w_{ij}x_j.
$$

求和号 $\sum$ 读作大写 sigma。这里固定行号 $i$，让列号 $j$ 从 $1$ 走到 $n$，把每一列的乘积加起来。只有一项含 $w_{ij}$，而且别的行都不用它。因此在损失可微时，**矩阵梯度**的每一格都是

$$
[\nabla_W L]_{ij}=\frac{\partial L}{\partial z_i}x_j,\qquad
\underbrace{\nabla_W L}_{m\times n}
=\underbrace{(\nabla_z L)}_{m\times1}\underbrace{x^{\mathsf T}}_{1\times n}.
$$

比如传到 $z$ 的斜率为 $(2,0,-1)^{\mathsf T}$，输入为 $(1,3,-2,0)^{\mathsf T}$。这里把一排数转置来写一列，省些地方。给三个输出各配四个输入，得到

$$
\nabla_W L=\begin{bmatrix}2&6&-4&0\\0&0&0&0\\-1&-3&2&0\end{bmatrix}.
$$

第二行全为零，是因为第二个输出对损失的一阶影响为零。第四列全为零，却是因为第四个输入本身为零，改它前面的乘数根本改变不了这次计算。第三行第二列则是 $(-1)\times3=-3$。

## 可微性与方向导数

### 多个变量的一阶近似

刚才我们把几条路的影响加了起来。如果同时改动许多格，只知道一次动一格的斜率，真的够用吗？

取一个有两个输入、一个输出的函数 $f(x_1,x_2)=x_1^2+3x_2$。在 $(2,1)$，沿第一轴的斜率是 $2\times2=4$，沿第二轴是 $3$。现在给两个输入分别加 $h,k$，这次不妨把所有项都算出来：

$$
(2+h)^2+3(1+k)-7=4h+3k+h^2.
$$

两格偏导各乘上自己的增量再相加，恰好把一次项全找齐了。把实际增量记为 $\Delta x=(h,k)^{\mathsf T}$，$\Delta$ 读作大写 delta。高中向量的数量积在这里写成一行乘一列，$4h+3k=\nabla_x f(x)^{\mathsf T}\Delta x$。

取 $\Delta x=(0.1,-0.2)^{\mathsf T}$，预测变化是 $0.4-0.6=-0.2$。实际从 $7$ 变成 $2.1^2+3\times0.8=6.81$，变化为 $-0.19$。差的 $0.01$ 来自 $h^2$。若把两个增量都减半，一次项减半，这个误差却只剩四分之一。

对一般的标量函数 $f:\mathbb R^n\to\mathbb R$，列梯度是

$$
\nabla_x f=\left(\frac{\partial f}{\partial x_1},\ldots,\frac{\partial f}{\partial x_n}\right)^{\mathsf T}.
$$

增量有多大，可以用勾股定理量：$\|\Delta x\|_2=\sqrt{\Delta x^{\mathsf T}\Delta x}$，也就是每格平方相加再开方，叫作**欧氏长度**。如果无论怎样趋近，下面近似的误差除以非零的增量长度都趋于零，我们就说 $f$ 在 $x$ **可微**：

$$
f(x+\Delta x)\approx f(x)+\nabla_x f(x)^{\mathsf T}\Delta x.
$$

只沿坐标轴看，可能漏掉什么？规定 $f(0,0)=0$，其他地方 $f(x_1,x_2)=x_1x_2/\sqrt{x_1^2+x_2^2}$。沿两条轴函数恒为零，所以原点两格偏导都是零。按它们预测，斜着走也没有一次变化。可是取 $x_1=x_2=t\ne0$，函数值是 $|t|/\sqrt2$，走的距离是 $\sqrt2|t|$，两者之比一直为 $1/2$。偏导都存在，拼起来却没能给出可靠的一阶近似。

### 梯度与最速上升方向

可微时，想比较往哪个方向走上升最快，得让各个方向走一样远。取长度为 $1$ 的列向量 $v$，沿直线 $x+tv$ 看 $t=0$ 时的斜率。把 $\Delta x=tv$ 放进一次项，读出 $t$ 的系数，就是沿 $v$ 的**方向导数**：

$$
\left.\frac{\mathrm d}{\mathrm dt}f(x+tv)\right|_{t=0}=\nabla_x f(x)^{\mathsf T}v.
$$

数量积等于两向量长度的乘积再乘夹角余弦。梯度非零时，让 $v$ 与梯度同向，余弦达到 $1$，最大斜率就是 $\|\nabla_x f(x)\|_2$。刚才的 $(4,3)^{\mathsf T}$ 长为 $5$，沿 $(4/5,3/5)^{\mathsf T}$ 走就能得到斜率 $5$，比单独沿任一坐标轴都大。

梯度为零时，所有方向的一阶变化率都是零，挑不出唯一的最速上升方向。比如 $x_1^2-x_2^2$ 在原点就是如此，可是沿第一轴走得到 $t^2$，沿第二轴走得到 $-t^2$。看不出一次变化，并不表示附近处处一样高。

### 标量函数的求导法则

有了列梯度，每格都做同样的运算时，我们可以直接对整列写公式。比如可微函数 $f,g$ 都把 $n$ 个数变成一个数。对乘积 $fg$，暂时只改 $x_j$，一元乘积法则给出 $g\,\partial f/\partial x_j+f\,\partial g/\partial x_j$。把 $j$ 换遍，就拼出了下面第二行。常数 $\alpha,\beta$ 分别读作 alpha、beta，$h$ 是可微的一元函数：

$$
\begin{aligned}
\nabla_x(\alpha f+\beta g)&=\alpha\nabla_x f+\beta\nabla_x g,\\
\nabla_x(fg)&=g\nabla_x f+f\nabla_x g,\\
\nabla_x(h\circ g)(x)&=h'(g(x))\nabla_x g(x).
\end{aligned}
$$

$h\circ g$ 表示先算 $g$ 再算 $h$。最后一行能用一个斜率乘整列，是因为所有变化都要经过同一个数 $g(x)$。

例如固定 $a$，在 $a^{\mathsf T}x=\sum_i a_ix_i$ 中，只有 $a_ix_i$ 含 $x_i$，偏导为 $a_i$。这里省去求和上下限，表示加遍该下标的全部取值。把同样的办法用在 $x^{\mathsf T}x=\sum_i x_i^2$ 上，每一格会给出 $2x_i$。于是

$$
\nabla_x(a^{\mathsf T}x)=a,\qquad \nabla_x\|x\|_2^2=2x,\qquad
\nabla_x\left(a^{\mathsf T}x+\tfrac12\|x\|_2^2\right)=a+x.
$$

取 $a=(2,-1)^{\mathsf T}$、$x=(1,3)^{\mathsf T}$，最后一列是 $(3,2)^{\mathsf T}$。若改求长度本身，还差一步开平方。在 $x\ne0$ 时，外层平方根的斜率是 $1/(2\sqrt{x^{\mathsf T}x})$，乘上 $2x$ 就是 $x/\|x\|_2$。在 $(3,4)$ 得到 $(3/5,4/5)^{\mathsf T}$，恰是从原点朝外的单位方向。在原点连沿第一轴的截面都是 $|t|$，左右斜率不同，长度不可微。

### 二次型的梯度

在长度平方里，左边和右边都是 $x$。如果中间再放一张固定的 $n\times n$ 方阵 $A$，能否照样把 $2x$ 改成 $2Ax$？

拿 $f(x)=3x_1^2+2x_1x_2+5x_2^2$ 试一下。先按普通求导算，得到

$$
\nabla_x f=\begin{bmatrix}6x_1+2x_2\\2x_1+10x_2\end{bmatrix},\qquad
\nabla_x f(1,2)=\begin{bmatrix}10\\22\end{bmatrix}.
$$

把交叉项全放到右上角，取 $A=\begin{bmatrix}3&2\\0&5\end{bmatrix}$。先算 $Ax$ 再与 $x$ 点乘，确实是 $x_1(3x_1+2x_2)+x_2(5x_2)=f(x)$。可是 $2Ax$ 在这个点给出 $(14,20)^{\mathsf T}$，两格都错了。

像 $x^{\mathsf T}Ax$ 这样每项都含两个坐标因子的式子叫作**二次型**。展开后是 $\sum_{i,j}a_{ij}x_ix_j$，意思是遍历全部行列组合。找 $x_k$ 出现在哪里，要查两遍：左因子取 $i=k$ 时贡献第 $k$ 行，右因子取 $j=k$ 时贡献第 $k$ 列。

$$
\frac{\partial f}{\partial x_k}=\sum_j a_{kj}x_j+\sum_i a_{ik}x_i,
\qquad \nabla_x(x^{\mathsf T}Ax)=(A+A^{\mathsf T})x.
$$

对角线上的 $a_{kk}x_k^2$ 恰好算两次，得到 $2a_{kk}x_k$。第二个和要拿原来的列当行用，转置就在这里出现。要让公式对所有 $x$ 都能简写为 $2Ax$，必须有 $A=A^{\mathsf T}$，这样的方阵叫作**对称矩阵**。把交叉项平分给两格，改用 $\begin{bmatrix}3&1\\1&5\end{bmatrix}$，这次 $2Ax$ 就给出正确的 $(10,22)^{\mathsf T}$。若取对角线全为 $1$、别处为 $0$ 的**单位矩阵** $I$，$Ix=x$，又回到了长度平方。

还有一种平方，既能看作二次型，也能看作一元复合函数。固定列向量 $b$，先做数量积再平方：

$$
(b^{\mathsf T}x)^2=x^{\mathsf T}(bb^{\mathsf T})x,\qquad
\nabla_x(b^{\mathsf T}x)^2=2bb^{\mathsf T}x=2(b^{\mathsf T}x)b.
$$

中间的表每格是 $b_ib_j$，所以对称。最后一种写法则是平方的斜率乘上内层的梯度。比如取 $b=(2,-1)^{\mathsf T}$、$x=(2,3)^{\mathsf T}$，有 $b^{\mathsf T}x=1$。给这项再加 $\|x\|_2^2/2$，梯度就是 $x+2b=(6,1)^{\mathsf T}$，沿 $(0,1)^{\mathsf T}$ 走的斜率为 $1$。

## Jacobi 矩阵与矩阵链式法则

### 输入增量与输出梯度

开头那笔分数，我们已经算出四个权重的偏导。现在换个问题：固定权重，只改第一个输入，分数又会怎么变？

把第一个输入提高 $h$，$z_1$ 就增加 $h$，$z_2$ 增加 $2h$。我们手里正好有损失对这两格的斜率 $7,3$，所以一阶变化为 $7h+3\times2h=13h$。换成第二个输入，$z_1$ 增加 $h$，$z_2$ 不变，斜率就是 $7$。

要把这两个答案写成一次矩阵乘法，很容易想到拿 $W$ 去乘那一列斜率。试一下：

$$
W\begin{bmatrix}7\\3\end{bmatrix}=\begin{bmatrix}10\\14\end{bmatrix}.
$$

第一格把 $7$ 和 $3$ 都乘了 $1$。可是我们刚才明明算过，第一个输入对 $z_2$ 的影响是 $2$。这个 $2$ 在第一列的下面，不在第一行里。

正着算某一个输出，要沿一行收集各输入的贡献；反过来找某一个输入影响了哪些输出，要顺着一列往下找。把列横过来再乘，才是刚才的算法：

$$
\nabla_x L=W^{\mathsf T}\nabla_z L
=\begin{bmatrix}1&2\\1&0\end{bmatrix}\begin{bmatrix}7\\3\end{bmatrix}
=\begin{bmatrix}13\\7\end{bmatrix}.
$$

这次转置的是 $W$。求权重梯度时，转置的却是 $x$。差别就在于，求 $w_{12}$ 的偏导时只用管第一行，求 $x_2$ 的偏导时要把第二列涉及的每一行都算进去。

### Jacobi 矩阵与梯度矩阵

如果输出不再是输入的简单加权和，我们还找得到这样一张表吗？设 $F$ 把 $n$ 个输入变成 $m$ 个输出，$F(x)=(f_1(x),\ldots,f_m(x))^{\mathsf T}$。先只管 $f_i$，它的一阶变化正是 $\nabla_x f_i^{\mathsf T}\Delta x$。把这些行叠起来，就能一次算出所有输出的变化：

$$
D_xF=\begin{bmatrix}\nabla_x f_1^{\mathsf T}\\\vdots\\\nabla_x f_m^{\mathsf T}\end{bmatrix},\qquad
[D_xF]_{ij}=\frac{\partial f_i}{\partial x_j},\qquad
\underbrace{\Delta F}_{m\times1}\approx\underbrace{D_xF}_{m\times n}\underbrace{\Delta x}_{n\times1}.
$$

这里假定各输出都可微。这张输出占行、输入占列的表叫作 **Jacobi 矩阵**（雅可比矩阵）。比如 $F(x)=Ax$，固定 $A$，第 $i$ 行每一个乘数就是相应的偏导，故 $D_xF=A$。取

$$
A=\begin{bmatrix}2&-1\\0&3\\4&1\end{bmatrix},\qquad
\Delta x=\begin{bmatrix}0.1\\-0.2\end{bmatrix},\qquad
\Delta F=A\Delta x=\begin{bmatrix}0.4\\-0.6\\0.2\end{bmatrix}.
$$

这是**线性变换**，即输入相加或乘常数时，输出也相应地相加或乘这个常数。所以 $A(x+\Delta x)-Ax=A\Delta x$，这次是精确等号。若用 $A^{\mathsf T}$ 乘 $\Delta x$，一行有三个数，一列却只有两个，连配对都做不了。

也可以让每个输出的梯度保持竖直，把它们并排放成**梯度矩阵**：

$$
\nabla_x F=[\nabla_x f_1,\ldots,\nabla_x f_m]=(D_xF)^{\mathsf T}.
$$

这里约定输入在前、输出在后，所以形状是 $n\times m$。有些书对两种布局都用 Jacobi 这个名字，认准行、列各代表谁就能读懂。输出只有一个数时，$D_x f$ 是一行，$\nabla_x f$ 是一列。前面说的「矩阵梯度」是一个标量对一张表求导；这里的「梯度矩阵」却是一组输出各有一列梯度。

比如 $F(x)=(x_2,2x_1+x_2,3x_1)^{\mathsf T}$，只把 $x_2$ 加 $0.2$，头两格各增加 $0.2$，最后一格不变。在下面两张表里，$(1,1,0)$ 这三个系数分别藏在第二列和第二行：

$$
D_xF=\begin{bmatrix}0&1\\2&1\\3&0\end{bmatrix},\qquad
\nabla_xF=\begin{bmatrix}0&2&3\\1&1&0\end{bmatrix}.
$$

### 复合函数的导数与乘法次序

为什么把表转过来，就能从输出端的损失梯度算回输入端？设 $u=F(x)$，损失 $L$ 只通过 $u$ 依赖 $x$，两步都可微。只动第 $j$ 个输入时，$u$ 的每一格都有可能变，像刚才算 $7+3\times2$ 那样加起来：

$$
\frac{\partial L}{\partial x_j}
=\sum_k\frac{\partial u_k}{\partial x_j}\frac{\partial L}{\partial u_k}.
$$

和号里左边的因子沿 $D_xF$ 的第 $j$ 列取，右边沿 $\nabla_u L$ 取。一次算完各列，就得到

$$
\nabla_x L=(D_xF)^{\mathsf T}\nabla_u L.
$$

也可以从「损失的一阶变化只应有一个答案」出发。同一次输入变化，先送到 $u$ 再算损失的一次项，与直接用输入梯度算，应该相等：

$$
(\nabla_u L)^{\mathsf T}(D_xF)\Delta x
=\big((D_xF)^{\mathsf T}\nabla_u L\big)^{\mathsf T}\Delta x.
$$

这里用到 $(AB)^{\mathsf T}=B^{\mathsf T}A^{\mathsf T}$。因为 $AB$ 第 $i$ 行第 $j$ 列是 $A$ 的第 $i$ 行与 $B$ 的第 $j$ 列的数量积。转置后要在第 $j$ 行第 $i$ 列算同一个数，只好取 $B^{\mathsf T}$ 的第 $j$ 行配 $A^{\mathsf T}$ 的第 $i$ 列。对任意 $\Delta x$ 都成立，就能逐格认出输入梯度。这里没有从 $u$ 恢复 $x$，哪怕几个输入给出同一输出，转置照样能用。

例如 $u=(x_1+x_2,x_1-x_2)^{\mathsf T}$，$y=3u_1+u_2$。$x_2$ 经第一条路贡献 $3$，经第二条路贡献 $-1$，所以斜率是 $2$。用两种布局分别写成

$$
D_xy=[3,1]\begin{bmatrix}1&1\\1&-1\end{bmatrix}=[4,2],\qquad
\nabla_xy=\begin{bmatrix}1&1\\1&-1\end{bmatrix}^{\mathsf T}\begin{bmatrix}3\\1\end{bmatrix}=\begin{bmatrix}4\\2\end{bmatrix}.
$$

如果第二步 $y=G(u)$ 也有多个输出，只需把刚才的 $L$ 换成每一个 $y_i$。设输入、中间、输出分别有 $n,p,m$ 格，有

$$
\frac{\partial y_i}{\partial x_j}
=\sum_{k=1}^p\frac{\partial y_i}{\partial u_k}\frac{\partial u_k}{\partial x_j}.
$$

这是外层第 $i$ 行乘内层第 $j$ 列，得到**矩阵链式法则**。第二行是给第一行整体转置：

$$
\begin{aligned}
\underbrace{D_x(G\circ F)}_{m\times n}&=\underbrace{D_uG}_{m\times p}\underbrace{D_xF}_{p\times n},\\
\underbrace{\nabla_x(G\circ F)}_{n\times m}&=\underbrace{\nabla_xF}_{n\times p}\underbrace{\nabla_uG}_{p\times m}.
\end{aligned}
$$

内层导数在 $x$ 算，外层导数要等算出 $u=F(x)$ 才知道在哪儿取。第一行右边放上输入增量，先遇到内层；第二行右边放上最终损失对输出的梯度，先遇到外层。两次乘法消去的都是中间的 $p$ 个位置。

试试中间有三格的情形：$u=(2x_1+x_2,x_2-x_1,x_1)^{\mathsf T}$，$y=(u_1+2u_2,u_2-u_3)^{\mathsf T}$。从两组式子里读出系数：

$$
D_xy=\begin{bmatrix}1&2&0\\0&1&-1\end{bmatrix}
\begin{bmatrix}2&1\\-1&1\\1&0\end{bmatrix}
=\begin{bmatrix}0&3\\-2&1\end{bmatrix},\qquad
\nabla_xy=\begin{bmatrix}0&-2\\3&1\end{bmatrix}.
$$

把 $x_1$ 提高 $0.1$，取第一张乘积表的第一列乘 $0.1$，输出恰好变化 $(0,-0.2)^{\mathsf T}$。第一格的零来自 $2+2\times(-1)$，两条路都变了，合起来却抵消了。

### 线性变换与逐元素函数的复合

两步之间用的是整张表，还是一格只管一格，算起来很不一样。先看 $u=Ax$，$A$ 为固定的 $p\times n$ 矩阵，再让所有输出共同算一个长度平方 $y=u^{\mathsf T}u$。外层偏导有 $p$ 个，要横排成一行：

$$
D_xy=(2u^{\mathsf T})A=2x^{\mathsf T}A^{\mathsf T}A,\qquad
\nabla_xy=2A^{\mathsf T}Ax.
$$

取 $A=[2,-1]$、$x=(1,3)^{\mathsf T}$，得到 $u=-1$，所以 $D_xy=-2[2,-1]=[-4,2]$，列梯度为 $(-4,2)^{\mathsf T}$。直接对 $(2x_1-x_2)^2$ 求导，外层的 $-2$ 也会同时乘到两个系数上。

现在先算 $u=Ax+b$，加上的固定列向量 $b$ 叫作**偏置**，不改变 $D_xu=A$。若 $x$ 有两格，$u$ 有三格，各自取余弦得到 $y_i=\cos u_i$，这时改 $u_1$ 根本不影响 $y_2,y_3$。只有行号与列号相同的位置才可能有非零偏导。这样的方阵叫作**对角矩阵**，用 $\operatorname{diag}$ 依次列出对角元：

$$
D_uy=\operatorname{diag}(-\sin u_1,-\sin u_2,-\sin u_3),\qquad
D_xy=(D_uy)A,\qquad \nabla_xy=A^{\mathsf T}(D_uy).
$$

最后一式用到对角矩阵转置不变。取 $x=(0,0)^{\mathsf T}$，$b=(0,\pi/2,-\pi/2)^{\mathsf T}$，其中 $\pi$ 读作 pi，是圆周率。此时 $u=b$，三个斜率是 $0,-1,1$，就是把 $A$ 的三行分别乘这三个数：

$$
A=\begin{bmatrix}1&2\\-1&3\\4&0\end{bmatrix},\qquad
D_xy=\begin{bmatrix}0&0\\1&-3\\4&0\end{bmatrix},\qquad
\nabla_xy=\begin{bmatrix}0&1&4\\0&-3&0\end{bmatrix}.
$$

读第二列，改变 $x_2$ 只给第二个输出带来非零的一阶变化，斜率为 $-3$。第一个输出虽然也用到了 $x_2$，可余弦在 $0$ 处斜率为零。

### log-sum-exp 的梯度与 softmax 的 Jacobi 矩阵

有时看起来也是每格各算一次函数，最后多做一次除法，格子之间就连起来了。比如把几个分类分数变成总和为 $1$ 的权重。分数可能为负，我们可以先取指数变成正数，再各除以总和：

$$
S=\sum_k e^{x_k},\qquad s_i=\frac{e^{x_i}}{S}.
$$

$e$ 是自然对数的底，故 $S>0$。这个把一列分数变成一列正权重的函数叫作 **softmax**。例如 $x=(\log 2,0)^{\mathsf T}$，这里 $\log$ 表示自然对数。两个指数是 $2,1$，所以 $s=(2/3,1/3)^{\mathsf T}$。

这列数恰好也是另一个函数的梯度。给指数和取自然对数得到 **log-sum-exp 函数** $f(x)=\log S$。改 $x_i$ 只会改变总和里的一项，内层斜率是 $e^{x_i}$，外层是 $1/S$，故 $[\nabla_x f]_i=e^{x_i}/S=s_i$。

再提高 $x_j$，所有权重的分母都会增大。只有第 $j$ 项的分子也在增大。按一元商法则分别算：

$$
\begin{aligned}
\frac{\partial s_i}{\partial x_i}&=\frac{e^{x_i}S-e^{x_i}e^{x_i}}{S^2}=s_i(1-s_i),\\
\frac{\partial s_i}{\partial x_j}&=-\frac{e^{x_i}e^{x_j}}{S^2}=-s_is_j\quad(i\ne j).
\end{aligned}
$$

每格都有 $-s_is_j$，只有对角线上另加 $s_i$，所以仅凭算好的输出就能得到 $D_xs=\operatorname{diag}(s)-ss^{\mathsf T}$。这张表恰巧对称，两种布局看起来相同。刚才那两个分数给出

$$
D_xs=\frac29\begin{bmatrix}1&-1\\-1&1\end{bmatrix}.
$$

提高第一个分数，第一格权重增加，第二格等量减少。若两个分数一起增加相同的量，表乘 $(1,1)^{\mathsf T}$ 得零。其实这次连高次变化也没有：分子、分母同乘一个指数因子，比例原样不动。

## 反向传播

### 计算图与中间梯度的复用

知道了每一步的斜率，算一长串复合函数时，先乘哪两项比较划算？看看这个只有一个输入的预测。取权重 $w=2$、输入 $x=3$、偏置 $b=-1$，先算 $z=wx+b=5$，再平方得到预测 $a=z^2=25$。目标是 $y=21$，取平方误差的一半作损失，$L=(a-y)^2/2=8$。

![由输入、权重、偏置和目标组成的损失计算图](images/gradient-flow.svg)

这样的图叫作**计算图**。顺着黑箭头看，左边三条路都汇入绿色的 $z$，经过同一个平方，再到最右边才用到上方的目标 $y$。假如分别从 $w,x,b$ 走到终点，从 $z$ 往后的斜率就要算三遍。图下方的绿箭头提醒我们，倒过来算，走到 $z$ 时就已经算完了三条路共用的那一段。

从 $\partial L/\partial L=1$ 开始。预测比目标多 $4$，所以 $\partial L/\partial a=a-y=4$。平方这一步的斜率是 $2z=10$，传回 $z$ 就是 $4\times10=40$。接下来只需查 $wx+b$ 中谁乘了谁：

$$
\frac{\partial L}{\partial w}=40x=120,\qquad
\frac{\partial L}{\partial x}=40w=80,\qquad
\frac{\partial L}{\partial b}=40.
$$

目标那条边不经过 $z$，直接有 $\partial L/\partial y=y-a=-4$。训练时一般把目标固定，并不改动它。若把损失换成 $L+a$，预测又有了一条直达终点的路。两条路传回的斜率要先加成 $4+1=5$，再乘 $10$，得到 $50$，不能用后一条覆盖前一条。

这样从最终标量往回算，把各路贡献汇总后再供前面的计算共用，叫作**反向传播**。它只算梯度，不决定参数要改多少。也不用把平方倒过来开方：如果 $z=0$、$y\ne0$，预测处有斜率 $-y$，乘上平方处的 $2z=0$ 后，传给权重的却是零。此时直接改预测会有一阶影响，小幅改权重却只能通过平方产生更高次的变化。

### 前馈网络的逐层求导

把一次「加权、加偏置、再变换」的输出送给下一次，就有了按层向前计算的**前馈网络**。若简单记每一步为 $h_k=F_k(h_{k-1})$，从 $k=1$ 算到 $K$，连续应用链式法则得到

$$
\begin{aligned}
D_{h_0}h_K&=(D_{h_{K-1}}F_K)\cdots(D_{h_1}F_2)(D_{h_0}F_1),\\
\nabla_{h_0}h_K&=(\nabla_{h_0}F_1)(\nabla_{h_1}F_2)\cdots(\nabla_{h_{K-1}}F_K).
\end{aligned}
$$

若只想知道最终损失对输入的梯度，可以把第二行右边接上输出梯度，从最右侧开始，每次拿一张表乘一列。这样每走一步都能留下当前层的一列斜率，连两张大表的乘积都不必算。

具体把输入写作 $x_0$，例如一列像素值。第 $i$ 次变换把 $x_i$ 的 $n_i$ 格变成 $x_{i+1}$ 的 $n_{i+1}$ 格，这里从 $i=0$ 数到 $K-1$。给每个输出准备一行权重和一格偏置：

$$
z_i=W_i x_i+b_i,\qquad x_{i+1}=\sigma_i(z_i),\qquad
W_i\in\mathbb R^{n_{i+1}\times n_i},\qquad b_i,z_i,x_{i+1}\in\mathbb R^{n_{i+1}}.
$$

$z_i$ 是做最后一步变换之前的值，叫作**预激活**。$\sigma_i$（$\sigma$ 读作 sigma）是**激活函数**，这里对每一格单独应用。比如 sigmoid 把实数平滑地压进 $(0,1)$，双曲正切 $\tanh$ 压进 $(-1,1)$，线性整流函数 ReLU 则取 $\max(0,z)$。如果每层都只做线性变换再加偏置，两层合起来仍只是 $W_1W_0x_0+(W_1b_0+b_1)$。中间插入非线性函数才有机会表达这种形式以外的关系。

把一层的参数合记作 $\theta_i=(W_i,b_i)$，$\theta$ 读作 theta，单写 $\theta$ 表示所有层的参数。给定目标列 $y$，这次直接用各格误差的平方和 $L(\theta)=\|y-x_K\|_2^2$，没有除以 $2$。因此记 $g_i=\nabla_{x_i}L$ 时，出发点是 $g_K=2(x_K-y)$。

把这层记作 $F_{i+1}:x_i\mapsto x_{i+1}$，就有 $g_i=(D_{x_i}F_{i+1})^{\mathsf T}g_{i+1}$。但我们还想求权重和偏置的梯度。三者都得经过 $z_i$，不妨在那里停一下，先算出共用的 $e_i=\nabla_{z_i}L$。

和逐格取余弦一样，激活函数的 Jacobi 矩阵只有对角线上可能不为零。乘它的转置只需对应位置相乘，记作 $\odot$，叫作**逐元素积**。然后每个偏置只加到自己那一格，权重和输入则分别沿用开头的外积与转置：

$$
\begin{aligned}
e_i&=g_{i+1}\odot\sigma_i'(z_i) &&(n_{i+1}\times1),\\
\nabla_{b_i}L&=e_i &&(n_{i+1}\times1),\\
\nabla_{W_i}L&=e_i x_i^{\mathsf T} &&(n_{i+1}\times n_i),\\
g_i&=W_i^{\mathsf T}e_i &&(n_i\times1).
\end{aligned}
$$

算到 $g_i$ 就可以接着算前一层，不用从终点重来。这些式子要求所用的激活在当前点可微。ReLU 在零点左斜率为 $0$，右斜率为 $1$，没有通常的导数；计算框架在此常约定取 $0$，那是计算约定。

### 两层网络的权重梯度

试着只盯住第一层右上角的权重。输入和目标分别为 $x_0=(1,1)^{\mathsf T}$、$y=[2]$，后者是只含一格的列向量。第一层用 $\sigma_0(z)=1/(1+e^{-z})$，第二层原样输出，$\sigma_1(z)=z$。参数取

$$
W_0=\begin{bmatrix}1&-1\\-1&1\end{bmatrix},\quad b_0=\begin{bmatrix}0\\0\end{bmatrix},\qquad
W_1=[1,1],\quad b_1=[0].
$$

两行各有一个 $1$ 和一个 $-1$，所以 $z_0=(0,0)^{\mathsf T}$。两格都送进 sigmoid，得到 $x_1=(1/2,1/2)^{\mathsf T}$。第二层将两格相加，$z_1=x_2=[1]$，损失为 $(1-2)^2=1$。

如果只增加 $(W_0)_{12}$ 一点，乘到的是第二个输入 $1$，只有第一格预激活会增加。接下来这点变化能传过去多少？对 sigmoid 用一元求导法则：

$$
\sigma_0'(z)=\frac{e^{-z}}{(1+e^{-z})^2}=\sigma_0(z)(1-\sigma_0(z)),\qquad \sigma_0'(0)=\tfrac14.
$$

第二层给这格的权重是 $1$，最终损失的斜率是 $2(1-2)=-2$。因此顺着这一条路算，答案应该是 $1\times\tfrac14\times1\times(-2)=-1/2$。

现在从末尾算回全部权重。第二层原样输出，$g_2=e_1=[-2]$。取外积得到一行两个权重的斜率，再用转置传回两个输入：

$$
\nabla_{W_1}L=[-2][1/2,1/2]=[-1,-1],\qquad
\nabla_{b_1}L=[-2],\qquad
g_1=W_1^{\mathsf T}e_1=\begin{bmatrix}-2\\-2\end{bmatrix}.
$$

两格都乘上自己的 sigmoid 斜率 $1/4$，得到 $e_0=\nabla_{b_0}L=(-1/2,-1/2)^{\mathsf T}$。于是

$$
\nabla_{W_0}L=\begin{bmatrix}-1/2\\-1/2\end{bmatrix}[1,1]
=\begin{bmatrix}-1/2&-1/2\\-1/2&-1/2\end{bmatrix},\qquad
g_0=W_0^{\mathsf T}e_0=\begin{bmatrix}0\\0\end{bmatrix}.
$$

右上角确实是 $-1/2$。可是输入梯度的第二格是零。若改的是第二个输入，它会同时乘上第一行的 $-1$ 和第二行的 $1$，两条路的贡献相消。若改的是右上角那个 $-1$，第二行根本没动，没有另一条路来抵消它。

## 张量与多下标求导

### 矩阵输入的张量梯度

刚才从 $W_0$ 算到 $z_0$，有四个权重、两个输出。一共八个偏导，最后怎么只算了四个数就够了？先把这八个偏导分别放到两个输出名下，看看哪些数根本用不着存。

为让每一列更好辨认，把输入换成 $x=(2,-3,1)^{\mathsf T}$，权重改用两行三列的 $A$，求 $u=F(A)=Ax$ 对 $A$ 的导数。这次每个输出对应六个偏导。第一格 $u_1=2a_{11}-3a_{12}+a_{13}$，不用第二行；第二格反过来。两张表分别为

$$
\nabla_A u_1=\begin{bmatrix}2&-3&1\\0&0&0\end{bmatrix},\qquad
\nabla_A u_2=\begin{bmatrix}0&0&0\\2&-3&1\end{bmatrix}.
$$

比如给 $a_{22}$ 加 $0.1$，查两张表的同一个位置，第一输出不变，第二输出减 $0.3$。要指定一个偏导，现在得说三个数：权重的行、权重的列、哪一个输出。

在固定坐标下，我们把用 $r$ 个下标定位的数组称为 **$r$ 阶张量**，记作 $\mathcal A=[a_{i_1\cdots i_r}]$。第 $k$ 个下标从 $1$ 取到 $n_k$，形状就是 $n_1\times\cdots\times n_r$。标量、向量、矩阵分别是零阶、一阶、二阶，三阶及以上称为**高阶张量**。刚才两张表合在一起，形状是 $2\times3\times2$，固定最后一个下标得到的一张表叫作一个**切片**。三阶指的是三个下标，和表有几行无关。

仍用梯度的布局，把输入下标放在前面，输出下标放在后面。若 $X$ 是 $p$ 阶，$Y=F(X)$ 是 $q$ 阶，记录所有偏导的**张量梯度**就是 $p+q$ 阶：

$$
[\nabla_X F]_{i_1\cdots i_p j_1\cdots j_q}
=\frac{\partial y_{j_1\cdots j_q}}{\partial x_{i_1\cdots i_p}}.
$$

输出是标量时没有输出下标，梯度与输入同形；两头都是向量，就得到先前的梯度矩阵。只要更高阶的导数存在，还可以把求出的数组再当成输出继续求导。

回到 $A\in\mathbb R^{m\times n}$、$u=Ax$，固定 $x$。$u_k=\sum_{l=1}^n a_{kl}x_l$ 中只有在 $k=i$ 时才用到 $a_{ij}$。用 $\delta_{ki}$（$\delta$ 读作 delta）表示这个判断，相等取 $1$，不等取 $0$，就有

$$
[\nabla_A F]_{ijk}=\frac{\partial u_k}{\partial a_{ij}}=\delta_{ki}x_j.
$$

整个形状是 $m\times n\times m$。第 $k$ 个切片 $[\nabla_A F]_{\cdot\,\cdot\,k}$ 只有第 $k$ 行要填入 $x^{\mathsf T}$，点号表示保留该下标的全部取值。

### 外积、缩并与内积

如果最终只用 $Y=u_1-2u_2$ 打分，每个权重的两份偏导还要分别乘 $1,-2$ 再相加。比如 $a_{22}$ 的斜率是 $0\times1+(-3)\times(-2)=6$。整张表一起算，得到

$$
\nabla_A Y=1\nabla_A u_1-2\nabla_A u_2=\begin{bmatrix}2&-3&1\\-4&6&-2\end{bmatrix}.
$$

中间的输出编号 $k$ 只用来配对，算完就消失了。这个操作可以拆成两个动作，一个保留所有配对，另一个只挑匹配的项加起来。

取 $a=(1,2)^{\mathsf T}$、$b=(3,-1)^{\mathsf T}$，外积 $ab^{\mathsf T}=\begin{bmatrix}3&-1\\6&-2\end{bmatrix}$ 把两个下标都留下。一般的外积也叫**张量积**，这里用 $\otimes$ 表示。把 $p$ 阶和 $q$ 阶数组的元素两两相乘，不求和，就得到 $p+q$ 阶数组：

$$
[\mathcal A\otimes\mathcal B]_{i_1\cdots i_p j_1\cdots j_q}
=a_{i_1\cdots i_p}b_{j_1\cdots j_q}.
$$

若只想算数量积，就挑外积里两个下标相等的项，得到 $3+(-2)=1$。把一个数组里范围相同的两个下标取成相同的值，再对这个共同下标求和，叫作**缩并**。若选的是第 $s,t$ 个下标，可记作 $\mathcal A^{\langle s,t\rangle}$。其他下标固定，让这两个一起从 $1$ 走到 $n$。结果里两个下标都不用再写，阶从 $r$ 降到 $r-2$。

方阵这样做就是把从左上到右下的对角元相加，叫作**迹**，记作 $\operatorname{tr}A=\sum_i a_{ii}$。如果三阶数组 $[b_{ijk}]$ 固定 $k$ 后的两个切片是 $\begin{bmatrix}1&2\\3&4\end{bmatrix}$、$\begin{bmatrix}0&-1\\3&6\end{bmatrix}$，缩并前两个下标，就只剩下标 $k$，得到 $(1+4,0+6)^{\mathsf T}=(5,6)^{\mathsf T}$。

普通矩阵乘法也只是在挑匹配的下标。$m\times n$ 的 $A$ 和 $n\times p$ 的 $B$ 先做外积，第 $(i,j,k,l)$ 格是 $a_{ij}b_{kl}$，形状为 $m\times n\times n\times p$。缩并第二、第三个下标，只保留 $j=k$ 的项，就有

$$
(AB)_{il}=\sum_j a_{ij}b_{jl}.
$$

比如 $A=\begin{bmatrix}1&2\\3&0\end{bmatrix}$，$B=(4,-1)^{\mathsf T}$，得到 $(1\times4+2\times(-1),3\times4+0\times(-1))^{\mathsf T}=(2,12)^{\mathsf T}$。我们从一开始就知道哪几项要配对，不必真的造出四阶数组。

若两张数组同形，还能把外积的两套下标逐对缩并，一直算到只剩一个数。这就是**内积**，即同位置相乘再把所有乘积相加：

$$
\langle\mathcal A,\mathcal B\rangle=\sum_{i_1,\ldots,i_p}a_{i_1\cdots i_p}b_{i_1\cdots i_p}.
$$

一阶时得到刚才的 $a^{\mathsf T}b=1$，二阶时则是两张矩阵逐格配对。

### 张量链式法则

现在可以把网络里省去的那一步补出来。对 $z_i=W_i x_i+b_i$，固定输入和偏置。$\nabla_{W_i}z_i$ 形状为 $n_{i+1}\times n_i\times n_{i+1}$，与 $e_i$ 配对的是末尾那个输出下标 $k$：

$$
[\nabla_{W_i}L]_{ab}=\sum_{k=1}^{n_{i+1}}\delta_{ka}(x_i)_b(e_i)_k=(x_i)_b(e_i)_a.
$$

每一格的和里只剩 $k=a$ 这一项。两层网络的第一层原本有八个偏导，其中四个必定为零，另四个只是重复输入。用 $e_0x_0^{\mathsf T}$ 直接算出四格，和先列出八个偏导再缩并完全一样。对偏置求导也是把 $\nabla_{b_i}z_i$ 与 $e_i$ 配对，只有同下标处为 $1$，所以原样得到 $e_i$。

如果中间量本身是矩阵呢？比如 $X$ 是 $3\times2$，中间 $U=F(X)$ 是 $2\times4$，输出 $Y=G(U)$ 有五格。给定一个输入位置和一个输出位置，要加遍 $U$ 的八格。两张导数表的形状是 $3\times2\times2\times4$ 和 $2\times4\times5$，配掉共同的 $2\times4$，剩下 $3\times2\times5$。

一般地，令 $X,U,Y$ 分别有 $p,q,r$ 个下标。把左边梯度末尾的 $q$ 个下标与右边梯度开头的 $q$ 个逐对缩并，就得到**张量链式法则**：

$$
[\nabla_X Y]_{i_1\cdots i_p j_1\cdots j_r}
=\sum_{k_1,\ldots,k_q}
[\nabla_X F]_{i_1\cdots i_p k_1\cdots k_q}
[\nabla_U G]_{k_1\cdots k_q j_1\cdots j_r}.
$$

有时把右边简写成 $(\nabla_X F)(\nabla_U G)$，表示的正是这些配对求和。三者都是向量时才直接回到熟悉的两个矩阵相乘。

### 列向量内积矩阵的导数

还有一种常见的四下标导数，来自一张表同时出现在乘法的两边。设 $R$ 有 $m$ 行 $n$ 列，想知道每两列的数量积，把它们存成 $K=R^{\mathsf T}R$。输出 $K_{st}=\sum_l r_{ls}r_{lt}$ 受哪一格输入影响？

只动 $r_{ij}$，先要找到求和里第 $i$ 项。若 $j=s$，左因子动，留下右因子 $r_{it}$；若 $j=t$，右因子动，留下 $r_{is}$。两个条件可能同时成立，所以要相加：

$$
[\nabla_R K]_{ijst}=\delta_{sj}r_{it}+\delta_{tj}r_{is}.
$$

形状为 $m\times n\times n\times n$。固定输出 $K_{st}$，就在梯度第 $s$ 列填入原第 $t$ 列，在第 $t$ 列填入原第 $s$ 列，重合则相加。例如 $R$ 是 $4\times2$，整个形状为 $4\times2\times2\times2$；$K_{22}$ 只算第二列的长度平方，梯度第一列全零，第二列是原第二列的两倍。

取一个能写出全部切片的例子：

$$
R=\begin{bmatrix}1&2\\-1&3\end{bmatrix},\qquad
K=\begin{bmatrix}2&-1\\-1&13\end{bmatrix}.
$$

两列的数量积为 $1\times2-1\times3=-1$，交换次序不变。对应的两份梯度也相同：

$$
\nabla_R K_{11}=\begin{bmatrix}2&0\\-2&0\end{bmatrix},\qquad
\nabla_R K_{12}=\nabla_R K_{21}=\begin{bmatrix}2&1\\3&-1\end{bmatrix},\qquad
\nabla_R K_{22}=\begin{bmatrix}0&4\\0&6\end{bmatrix}.
$$

虽然两份相同，整张矩阵的输出里仍有两个位置。如果只存对称表的一半，就等于换了一套坐标，要另看一个存储位置代表几格。

## 矩阵微分与迹

### 全微分与 Frobenius 内积

假如我们只想知道 $K$ 对角线的总和，就没必要求每个 $K_{st}$ 的梯度了。$\operatorname{tr}(R^{\mathsf T}R)$ 是每列长度平方的和，也就是每格平方的和。给 $R$ 同时加上一张小表 $H$，每格 $(r_{ij}+h_{ij})^2$ 的一次项都是 $2r_{ij}h_{ij}$，加起来就是 $2\operatorname{tr}(R^{\mathsf T}H)$。这一个式子已经包含所有输入格子的斜率。

把两张同形矩阵的内积写成迹，有一个好处：可以像对整张表做乘法那样处理它。$A^{\mathsf T}B$ 的第 $j$ 个对角元是两张表第 $j$ 列的数量积，把它们加起来正好遍历所有格子。这个内积叫作 **Frobenius 内积**（Frobenius 读作弗罗贝尼乌斯）：

$$
\langle A,B\rangle_F=\sum_{i,j}a_{ij}b_{ij}=\operatorname{tr}(A^{\mathsf T}B).
$$

设标量 $f$ 对矩阵 $X$ 可微。把实际增量中用来计算一次项的那张表记为 $\mathrm dX=[\mathrm dx_{ij}]$，与 $X$ 同形。把各格产生的一次项全加起来，叫作**全微分**：

$$
\mathrm df=\sum_{i,j}\frac{\partial f}{\partial x_{ij}}\,\mathrm dx_{ij}
=\langle\nabla_X f,\mathrm dX\rangle_F=\operatorname{tr}((\nabla_X f)^{\mathsf T}\mathrm dX).
$$

实际加的是 $H$，就把 $\mathrm dX$ 取成 $H$ 来估计变化。反过来，若对任意增量都能写成 $\mathrm df=\operatorname{tr}(G^{\mathsf T}\mathrm dX)$，梯度一定是 $G$。因为可以只让 $\mathrm dX$ 某一格为 $1$，其他全为零，这样就单独读出了那一格的偏导。先求一次项再认系数的办法叫作 **$\mathrm dX$ 法**。

比如取固定的 $A$ 和变量 $X$：

$$
A=\begin{bmatrix}1&-2&3\\4&0&-1\end{bmatrix},\qquad X=\begin{bmatrix}2&3&1\\0&1&4\end{bmatrix}.
$$

$f(X)=\operatorname{tr}(A^{\mathsf T}X)=2-6+3+0+0-4=-5$。只把 $x_{12}$ 加 $0.1$，函数就减少 $0.2$。从 $\mathrm df=\operatorname{tr}(A^{\mathsf T}\mathrm dX)$ 读到的梯度正是 $A$，第一行第二列是 $-2$。乘积 $A^{\mathsf T}X$ 是 $3\times3$，梯度却和变量一样是 $2\times3$。

即便都是方阵，也不能把迹里紧挨 $\mathrm dX$ 的矩阵原样抄下来。取 $X=\begin{bmatrix}1&2\\3&4\end{bmatrix}$，让 $\mathrm dX$ 只有右上角为 $1$，则

$$
X\mathrm dX=\begin{bmatrix}0&1\\0&3\end{bmatrix},\qquad
\operatorname{tr}(X\mathrm dX)=3.
$$

右上角增量的系数是左下角的 $3$，不是右上角的 $2$。所以从 $\operatorname{tr}(M\mathrm dX)$ 读出的是 $M^{\mathsf T}$。

### 矩阵乘积的微分

矩阵本身也可以作输出。若让 $X,Y$ 同时增加 $H,K$，把乘积展开，得到

$$
(X+H)(Y+K)-XY=HY+XK+HK.
$$

若把两个增量都缩为原来的十分之一，末项就缩为百分之一。**矩阵微分**只取每个输出格子的一次项，所以保留前两项，原来的左右次序一概不动。配合加法和转置，有

$$
\begin{aligned}
\mathrm dA&=0\quad(A\text{ 固定}),\\
\mathrm d(\alpha X+\beta Y)&=\alpha\,\mathrm dX+\beta\,\mathrm dY,\\
\mathrm d(XY)&=(\mathrm dX)Y+X(\mathrm dY),\\
\mathrm d(X^{\mathsf T})&=(\mathrm dX)^{\mathsf T}.
\end{aligned}
$$

这里相加的表同形，相乘时左边的列数等于右边的行数。转置只交换位置，所以增量也只交换位置。两边夹着固定矩阵时，$\mathrm d(AXB)=A(\mathrm dX)B$；若两个因子都依赖同一个参数，两项就都不能丢。

尤其是 $X^2=XX$，能不能把两项合成 $2X\mathrm dX$？取 $X=\operatorname{diag}(1,2)$，$\mathrm dX$ 只有右上角为 $1$。右乘 $X$ 把第二列加倍，左乘 $X$ 把第二行加倍：

$$
(\mathrm dX)X=\begin{bmatrix}0&2\\0&0\end{bmatrix},\qquad
X(\mathrm dX)=\begin{bmatrix}0&1\\0&0\end{bmatrix}.
$$

两项加起来右上角是 $3$，只把第二项翻倍却得到 $2$。矩阵乘法一般不能交换次序。

### 迹的循环置换与矩阵幂

如果只看迹，事情就有些不同。设 $A$ 有 $m$ 行 $n$ 列，$B$ 有 $n$ 行 $m$ 列，两个次序都能取迹。把对角元逐个写开，发现用的竟是同一批乘积：

$$
\operatorname{tr}(AB)=\sum_{i=1}^m\sum_{j=1}^n a_{ij}b_{ji}
=\sum_{j=1}^n\sum_{i=1}^m b_{ji}a_{ij}=\operatorname{tr}(BA).
$$

把 $BC$ 看成一块，就能把 $A$ 从开头挪到末尾，得到**循环置换** $\operatorname{tr}(ABC)=\operatorname{tr}(BCA)=\operatorname{tr}(CAB)$。它不允许随意换成 $ACB$。比如取 $A=\operatorname{diag}(1,0)$，$B$ 只有右上角为 $1$，$C=B^{\mathsf T}$，其余格都为零。$BC$ 只在左上角为 $1$，$CB$ 只在右下角为 $1$，所以两种次序的迹分别为 $1$ 和 $0$。

现在给 $p\times q$ 的 $X$ 左右各乘一张常数表，$A$ 为 $m\times p$，$B$ 为 $q\times m$，乘积 $AXB$ 正好是 $m\times m$。迹只是加法，$\mathrm d\operatorname{tr}X=\operatorname{tr}(\mathrm dX)$ 对方阵成立。为了把增量放在最后，循环挪动一次：

$$
\mathrm d\operatorname{tr}(AXB)=\operatorname{tr}(A(\mathrm dX)B)=\operatorname{tr}(BA\mathrm dX),\qquad
\nabla_X\operatorname{tr}(AXB)=(BA)^{\mathsf T}=A^{\mathsf T}B^{\mathsf T}.
$$

梯度是 $p\times q$。比如 $A=[2,-1]$、$B=(3,4,-2)^{\mathsf T}$，$X$ 是 $2\times3$，梯度为 $\begin{bmatrix}6&8&-4\\-3&-4&2\end{bmatrix}$。单看 $x_{23}$，左边配 $-1$，右边配 $-2$，系数就是 $2$。

再看不能合并的那两项。取迹以后，第一项恰能循环成第二项：

$$
\mathrm d\operatorname{tr}(X^2)=\operatorname{tr}((\mathrm dX)X)+\operatorname{tr}(X\mathrm dX)
=2\operatorname{tr}(X\mathrm dX),\qquad
\nabla_X\operatorname{tr}(X^2)=2X^{\mathsf T}.
$$

只有 $X$ 对称时这里才等于 $2X$。例如 $X=\begin{bmatrix}1&2\\3&4\end{bmatrix}$，$\operatorname{tr}(X^2)=x_{11}^2+2x_{12}x_{21}+x_{22}^2$，右上角偏导是 $2x_{21}=6$，不是 $4$。

对正整数 $k$，依次让 $k$ 个因子中的一个变成增量。约定 $X^0=I$，有

$$
\mathrm d(X^k)=\sum_{j=0}^{k-1}X^j(\mathrm dX)X^{k-1-j},\qquad
\mathrm d\operatorname{tr}(X^k)=k\operatorname{tr}(X^{k-1}\mathrm dX).
$$

第二式把每一项末尾那截移到开头，才有了 $k$ 个完全相同的迹。取 $X=\begin{bmatrix}1&2\\0&3\end{bmatrix}$，$k=3$，梯度为 $3(X^2)^{\mathsf T}=\begin{bmatrix}3&0\\24&27\end{bmatrix}$。这意味着把左下角改成 $t$，一次变化应为 $24t$。直接乘一遍：

$$
\begin{bmatrix}1&2\\t&3\end{bmatrix}^2=\begin{bmatrix}1+2t&8\\4t&9+2t\end{bmatrix}.
$$

再右乘一次带 $t$ 的矩阵，两个对角元分别是 $1+10t$ 和 $27+14t$，迹是 $28+24t$。这次沿这一格走，连更高次的误差都没有。

### 矩阵最小二乘

回到拟合问题。如果不只一条输入，也不只一个预测，怎样一次处理所有误差？让 $A$ 每行记录一个样本的 $p$ 项特征，共 $m$ 行；$X$ 每列存一组待定系数，共 $q$ 列。于是 $AX$ 有 $m$ 行 $q$ 列，与观测表 $B$ 同形。把预测减观测，得到**残差**表 $E=AX-B$。

我们想让所有残差的平方和最小，叫作**最小二乘**。平方和开根号叫作 **Frobenius 范数** $\|E\|_F$，因此目标是 $\|E\|_F^2=\operatorname{tr}(E^{\mathsf T}E)$。固定 $A,B$，就有 $\mathrm dE=A\mathrm dX$。乘积的两边都含 $E$：

$$
\begin{aligned}
\mathrm d\|AX-B\|_F^2
&=\operatorname{tr}((A\mathrm dX)^{\mathsf T}E)+\operatorname{tr}(E^{\mathsf T}A\mathrm dX)\\
&=2\operatorname{tr}(E^{\mathsf T}A\mathrm dX),\\
\nabla_X\|AX-B\|_F^2&=2A^{\mathsf T}(AX-B).
\end{aligned}
$$

两项互为转置，对角元不变，所以迹相同。留下第二项是因为增量已经在末尾。$A^{\mathsf T}$ 把 $m$ 行残差的贡献按特征加回来，恰好得到 $p\times q$ 的系数梯度。

在没有限制的最小点，每格偏导都得是零，否则只沿那一格就能找到降低损失的方向。所以需要 $A^{\mathsf T}E=0$。比如

$$
A=\begin{bmatrix}1\\2\end{bmatrix},\qquad B=\begin{bmatrix}1&0\\3&5\end{bmatrix}.
$$

$X$ 只有一行两列，$A^{\mathsf T}AX=A^{\mathsf T}B$ 变成 $5X=[7,10]$，得到 $X=[7/5,2]$。第一列残差为 $(2/5,-1/5)^{\mathsf T}$，第二列为 $(2,-1)^{\mathsf T}$。它们与 $A$ 的数量积都是零，虽然每一格都没预测准。

这次梯度为零为什么就够了？任意改动 $X\mapsto X+H$，残差就变成 $E+AH$。把平方和完整展开：

$$
\|E+AH\|_F^2-\|E\|_F^2=2\operatorname{tr}(E^{\mathsf T}AH)+\|AH\|_F^2.
$$

第一项因 $E^{\mathsf T}A=(A^{\mathsf T}E)^{\mathsf T}=0$ 消失，第二项不可能为负。因此这个解确实使平方和最小。若 $A$ 的列**线性无关**，即只有把各列的乘数全取零才能加出零向量，那么 $AH=0$ 要求 $H$ 每一列都为零，最优系数唯一。反过来，若存在非零列 $v$ 使 $Av=0$，给任意一列系数加上 $v$ 都不改变预测，解就不会唯一。

## 逆矩阵与行列式的微分

### 逆矩阵的乘积法则

平方和把每个方向上的误差一视同仁。但若一群数据横着散得很宽，竖着挤得很窄，横着偏离中心一步或许很常见，竖着偏离同样远就很少见了。要把散布的宽窄也当成参数来估计，会遇到两种计算：一种要把拉伸撤销，另一种要量出拉伸让面积或体积变成了几倍。先看看这两种量各自怎样随矩阵变化。

把横坐标放大两倍、纵坐标放大三倍，写成 $X=\operatorname{diag}(2,3)$。要撤销它就分别除以 $2,3$，用 $\operatorname{diag}(1/2,1/3)$。一般地，如果方阵 $X$ 有一张表 $X^{-1}$ 满足 $XX^{-1}=X^{-1}X=I$，就说 $X$ **可逆**，这张表是它的**逆矩阵**。

如果现在给 $X$ 右上角添一个 $t$，原来的 $(u,v)$ 会被送到 $(2u+tv,3v)$。要从结果 $(a,b)$ 找回它，须先算 $v=b/3$，再算 $u=a/2-tb/6$。于是

$$
\begin{bmatrix}2&t\\0&3\end{bmatrix}^{-1}=\begin{bmatrix}1/2&-t/6\\0&1/3\end{bmatrix}.
$$

右上角的斜率 $-1/6$ 同时用到了两次除法。矩阵大了，与其把每个坐标都解一遍，不如抓住不变的结果：无论怎样微调，只要可逆，原矩阵乘上相应的逆总是 $I$。对两边取微分：

$$
(\mathrm dX)X^{-1}+X\,\mathrm d(X^{-1})=0.
$$

要把第二项前面的 $X$ 消去，必须从左边乘 $X^{-1}$。于是

$$
\mathrm d(X^{-1})=-X^{-1}(\mathrm dX)X^{-1}.
$$

在刚才的对角矩阵处，$\mathrm dX$ 只有右上角为 $1$，左乘把第一行除以 $2$，右乘把第二列除以 $3$，再变号，正好得到 $-1/6$。若把两份逆都放到左边，就会错成 $-1/4$。

### 行列式的 Jacobi 公式

一张 $2\times2$ 表把两个单位坐标向量送到自己的两列。两列围出的平行四边形的有向面积是 $x_{11}x_{22}-x_{12}x_{21}$，绝对值量面积，符号记录两条边的朝向有没有翻转。这个数叫作**行列式**，写作 $\det X$。上面的例子里它一直是 $6$：把上边横推一点，底和高都没变。

高维方阵的行列式同样记录有向体积的倍数。计算时可沿任意一行展开。划去第 $i$ 行和第 $j$ 列，余下方阵的行列式叫作**余子式**，再乘 $(-1)^{i+j}$ 就是**代数余子式** $C_{ij}$。一阶行列式就是它唯一的元素，空表的行列式约定为 $1$。沿第 $i$ 行的展开式是

$$
\det X=\sum_j x_{ij}C_{ij}.
$$

比如两行时 $C_{11}=x_{22}$，$C_{12}=-x_{21}$，就是刚才的面积公式。现在只改 $x_{ij}$，所有这些系数都已经划掉了第 $i$ 行，一个也不会变。因此 $\partial\det X/\partial x_{ij}=C_{ij}$。

把各格的 $C_{ij}$ 排回原位再转置，叫作**伴随矩阵** $\operatorname{adj}X$。这里的转置恰好让我们能把一次项写成迹，得到行列式的 **Jacobi 公式**：

$$
\mathrm d\det X=\sum_{i,j}C_{ij}\,\mathrm dx_{ij}=\operatorname{tr}((\operatorname{adj}X)\mathrm dX),\qquad
\nabla_X\det X=(\operatorname{adj}X)^{\mathsf T}.
$$

这里的 Jacobi 公式专指行列式的微分，和记录多个输出偏导的 Jacobi 矩阵是两件事。

如果 $X$ 已经求过逆，还要计算一堆小行列式吗？看 $X\operatorname{adj}X$：第 $i$ 行乘第 $i$ 列恰是沿第 $i$ 行展开。第 $i$ 行乘第 $k$ 列，$i\ne k$ 时，则是用第 $i$ 行替换第 $k$ 行再展开。此时两行相同，体积为零。所以 $X\operatorname{adj}X=(\det X)I$。

方阵可逆当且仅当行列式非零：体积塌成零时有方向被压没，无法撤销；非零时上面的乘积直接给出逆 $X^{-1}=\operatorname{adj}X/\det X$，按列展开也给出另一侧的等式。这还说明可逆处的逆由多项式相除得到，在附近确实可微。代回上式得到

$$
\mathrm d\det X=(\det X)\operatorname{tr}(X^{-1}\mathrm dX),\qquad
\nabla_X\det X=(\det X)X^{-\mathsf T},
$$

其中 $X^{-\mathsf T}$ 表示逆的转置。进一步，若 $\det X>0$，自然对数有定义，外层斜率恰好约掉行列式：

$$
\mathrm d\log\det X=\frac{\mathrm d\det X}{\det X}=\operatorname{tr}(X^{-1}\mathrm dX).
$$

不可逆的方阵也叫**奇异矩阵**。例如 $X=\operatorname{diag}(1,0)$，把右下角从 $0$ 改成 $t$，行列式就从 $0$ 变成 $t$。该格偏导明明是 $1$，代数余子式也给出 $1$。若看见 $\det X=0$ 就把带逆的公式算成零，忘记了它里面的 $X^{-1}$ 根本不存在。

## Hessian 矩阵与 Taylor 展开

### 梯度的 Jacobi 矩阵

最小二乘里，我们能把残差平方完全展开，证明梯度为零就已经到了最低处。若目标里还含有逆和对数，没那么容易展开，怎样知道斜率为零的地方究竟是高是低？

先看一条抛物线。$t^2$ 与 $-t^2$ 在零点斜率都为零，往右走一点，第一个斜率变为正，第二个变为负。想分清它们，可以对斜率再求一次导数，分别得到 $2$ 和 $-2$。多个输入时，斜率排成一列，正好可以把它当作一组新的输出。

比如 $f(x)=3x_1^2+2x_1x_2+5x_2^2$ 的两格斜率是 $6x_1+2x_2$ 和 $2x_1+10x_2$。只改 $x_1$，两格斜率变化的系数分别是 $6,2$；只改 $x_2$，则是 $2,10$。把这两列并排，得到

$$
H=\begin{bmatrix}6&2\\2&10\end{bmatrix}.
$$

标量函数列梯度的 Jacobi 矩阵叫作 **Hessian 矩阵**（海森矩阵）：

$$
H(x)=\nabla_x^2 f(x)=D_x(\nabla_x f)(x),\qquad
H_{ij}=\frac{\partial}{\partial x_j}\left(\frac{\partial f}{\partial x_i}\right).
$$

它有 $n$ 行 $n$ 列，行号告诉我们哪一格斜率在变，列号告诉我们哪个输入在动。如果附近的二阶偏导都连续，记作 $f\in C^2$，那么交换两次求偏导的次序不改变结果，$H$ 对称。只在一点算出所有二阶偏导，并不保证这个条件成立。

若 $f(x)=x^{\mathsf T}Ax+b^{\mathsf T}x$，梯度是 $(A+A^{\mathsf T})x+b$。这是线性变换再加固定偏移，叫作**仿射函数**。固定的 $b$ 不改变斜率，故 $H=A+A^{\mathsf T}$；对称的 $A$ 给出 $2A$。

### 二阶 Taylor 近似

回到开头那笔损失，偏导只能告诉我们 $14h$，还缺一个 $6h^2$。怎样从斜率的变化里找回这个系数？一元的 $ct^2$ 求两次导是 $2c$，反过来，知道二阶导数就该除以 $2$ 来配二次项。

多个输入也能沿一条直线看成一元问题。给定 $\Delta x$，令 $\varphi(t)=f(x+t\Delta x)$，$\varphi$ 读作 phi。$t=0$ 是起点，$t=1$ 正好走完这段增量。沿线每个坐标的变化率就是 $\Delta x$ 相应的分量，于是

$$
\varphi'(t)=\nabla_x f(x+t\Delta x)^{\mathsf T}\Delta x.
$$

再求一次导，末尾的 $\Delta x$ 固定，前面那列梯度的变化率是 $H(x+t\Delta x)\Delta x$。因此 $\varphi''(0)=\Delta x^{\mathsf T}H(x)\Delta x$。一行乘方阵再乘一列，给出的仍是一个数。

用起点的值、斜率和二阶导数配一条二次曲线，叫作**二阶 Taylor 近似**（Taylor 读作泰勒）。若 $f$ 在附近为 $C^2$，则

$$
f(x+\Delta x)=f(x)+\nabla_x f(x)^{\mathsf T}\Delta x
+\tfrac12\Delta x^{\mathsf T}H(x)\Delta x+o(\|\Delta x\|_2^2).
$$

最后的 $o(\|\Delta x\|_2^2)$ 表示误差除以增量长度的平方趋于零。为什么能这么估计？一元 Taylor 定理说，用起点切线估计 $\varphi(1)$，差值是途中某点的 $\varphi''$ 的一半。用起点的 $H$ 代替途中那张表，两侧已经各乘一份增量，中间各格的差又因连续而趋于零，所以剩下的误差比长度平方还小。

拿刚才的二次型试一下。起点 $x=(1,2)^{\mathsf T}$ 的函数值是 $27$，梯度是 $(10,22)^{\mathsf T}$。走 $\Delta x=(0.1,-0.2)^{\mathsf T}$，一次项是 $10\times0.1-22\times0.2=-3.4$。二次项是

$$
\tfrac12\Delta x^{\mathsf T}\begin{bmatrix}6&2\\2&10\end{bmatrix}\Delta x
=3(0.1)^2+2(0.1)(-0.2)+5(0.2)^2=0.19.
$$

合起来是 $27-3.4+0.19=23.79$。直接代入 $(1.1,1.8)$ 也给出 $3.63+3.96+16.20=23.79$。这里 $H$ 沿途没变，二阶近似恰好精确。

### 特征方向与驻点的判定

沿单位方向 $v$ 走，二阶变化率就是 $v^{\mathsf T}Hv$。能不能只查坐标轴？看 $f(x)=2x_1^2-4x_1x_2+x_2^2+3x_2$，梯度为 $(4x_1-4x_2,-4x_1+2x_2+3)^{\mathsf T}$，所以

$$
H=\begin{bmatrix}4&-4\\-4&2\end{bmatrix}.
$$

沿两条坐标轴二阶变化率都是正的，分别为 $4,2$。可是沿 $(1,1)^{\mathsf T}/\sqrt2$ 走，交叉项也参与，结果是 $(4-4-4+2)/2=-1$。只看对角元，漏掉了一条向下弯的截线。

我们需要的是一组能消掉交叉项的方向。若非零向量 $q$ 满足 $Hq=\lambda q$，它叫作**特征向量**，倍数 $\lambda$（读作 lambda）叫作**特征值**。实对称矩阵的**正交对角化定理**保证，可以选出 $n$ 个两两垂直、长度为 $1$ 的特征向量 $q_i$。把它们按列放成 $Q$，各列的数量积给出 $Q^{\mathsf T}Q=I$，所以 $Q^{-1}=Q^{\mathsf T}$，这样的方阵叫作**正交矩阵**。

现在看 $Q^{\mathsf T}HQ$ 的第 $(i,j)$ 格：$q_i^{\mathsf T}Hq_j=\lambda_j q_i^{\mathsf T}q_j$。不同方向的数量积是零，同一方向是 $1$。于是

$$
Q^{\mathsf T}HQ=\operatorname{diag}(\lambda_1,\ldots,\lambda_n),\qquad
v^{\mathsf T}Hv=\sum_i\lambda_i c_i^2,\qquad c=Q^{\mathsf T}v.
$$

这里 $c_i$ 是 $v$ 在第 $i$ 个新方向上的投影，$v=Qc$，长度平方仍为 $\sum_i c_i^2$。沿单位特征向量本身走，二阶变化率就是对应的特征值。正值向上弯，负值向下弯，绝对值越大，斜率变得越快。上弯不等于当前就最低，例如 $t^2$ 在 $t=1$ 的二阶导数是 $2$，往左走一点却会下降。

在梯度为零的**驻点**，一次项消失，才轮到二次项决定高低。先看 $f(x)=ax_1^2+bx_2^2$ 的原点，此时 $H=\operatorname{diag}(2a,2b)$，两条轴恰好就是特征方向。

| $a,b$ | 沿两条轴分别走 $t$ 的变化 | 原点的位置 |
| --- | --- | --- |
| $1,2$ | $t^2,2t^2$ | 碗底，最小值 |
| $-1,-2$ | $-t^2,-2t^2$ | 山顶，最大值 |
| $1,-2$ | $t^2,-2t^2$ | 任意近处都有更高和更低的点，是**鞍点** |

一般地，设驻点附近 $f\in C^2$。若所有特征值都为正，则任意非零 $v$ 都有 $v^{\mathsf T}Hv>0$，称 $H$ **正定**。反过来，把 $v$ 逐个取为特征向量，也能从正定推出所有特征值为正。记最小特征值为 $\lambda_{\min}>0$，利用上面各项的平方非负，有

$$
\tfrac12\Delta x^{\mathsf T}H\Delta x\ge\tfrac12\lambda_{\min}\|\Delta x\|_2^2.
$$

只要增量足够小，余项的绝对值除以长度平方就小于 $\lambda_{\min}/2$，不可能吃掉整个正的二次项。因此附近除该点外函数值都更高，这叫作**严格局部最小**。所有特征值为负叫作**负定**，对 $-f$ 用同样的理由可知原函数取得严格局部最大。若既有正值又有负值，分别沿这两条特征方向走就能确认是鞍点，即使另有零特征值也不影响。

若没有正负并存，却有零特征值，就得留意那些二次项消失的方向。比如 $x^2+y^4$ 在原点有 $H=\operatorname{diag}(2,0)$。二阶信息管不到第二轴，原式却告诉我们，两项都非负且只有原点能同时为零，所以原点是唯一的全局最小点。

再把函数换成 $x^2+2xy+y^2-y^4$。原点梯度仍为零，$H=\begin{bmatrix}2&2\\2&2\end{bmatrix}$，二阶多项式是 $(x+y)^2$，看起来也像一道谷。沿谷底 $x=-y$ 走，原函数却是 $-y^4$，只要离开原点就为负；沿 $y=0$ 走又是正的 $x^2$。原点其实是鞍点。甚至只看一元的 $t^4,-t^4,t^3$，零点的一、二阶导数全一样，结论却是最小、最大和两者都不是。

### 高阶导数与多元 Taylor 展开

若二次项管不到某个方向，就想知道三次项、四次项是什么。取 $f(x,y)=x^2+2xy+y^3$，从 $(1,2)$ 走到 $(1+u,2+v)$。其中 $y^3$ 直接展开是 $8+12v+6v^2+v^3$。我们能从偏导里认出末尾的 $v^3$ 吗？

在起点函数值为 $1+4+8=13$，梯度 $(2x+2y,2x+3y^2)^{\mathsf T}$ 取值 $(6,14)^{\mathsf T}$。再求导有

$$
H=\begin{bmatrix}2&2\\2&6y\end{bmatrix},\qquad H(1,2)=\begin{bmatrix}2&2\\2&12\end{bmatrix}.
$$

继续对每一格求导，只有右下角的 $6y$ 对 $y$ 求导能得到非零的 $6$。这说明连续三次都得选第二个方向，于是配上三份 $v$。而 $v^3$ 求三次导会多出 $3\times2\times1$，所以要把 $6v^3$ 再除以 $6$。二次项的两个非对角元则各贡献 $2uv$，合起来除以 $2$。更高阶导数全是零，故

$$
f(x,y)=13+6u+14v+u^2+2uv+6v^2+v^3,\qquad u=x-1,\quad v=y-2.
$$

取 $(x,y)=(2,1)$，$(u,v)=(1,-1)$，得到 $13+6-14+1-2+6-1=9$，和直接算 $4+4+1=9$ 一样。

一般地，每多求一次偏导就得多记一个坐标编号，故标量函数的 $k$ 阶导数 $\nabla^k f(x_0)$ 是 $k$ 阶张量。令 $\Delta=x-x_0$。沿 $x_0+t\Delta$ 每求一次导，链式法则就让我们按坐标编号乘上一格 $\Delta$ 再求和。求 $k$ 次后要配的是 $k$ 份增量的外积 $\Delta^{\otimes k}$，第 $(i_1,\ldots,i_k)$ 格为 $\Delta_{i_1}\cdots\Delta_{i_k}$。所以这条线上 $t=0$ 处的 $k$ 阶导数就是全缩并 $\langle\nabla^k f(x_0),\Delta^{\otimes k}\rangle$。

若附近直到 $N$ 阶的导数都连续，$N\ge1$，沿这条直线用一元 Taylor 定理便有

$$
f(x_0+\Delta)=\underbrace{\sum_{k=0}^N\frac{1}{k!}\langle\nabla^k f(x_0),\Delta^{\otimes k}\rangle}_{T_N(x_0+\Delta)}+o(\|\Delta\|_2^N).
$$

$k!=1\times2\times\cdots\times k$，约定 $0!=1$、$\nabla^0f=f$、$\Delta^{\otimes0}=1$。$T_N$ 是 **Taylor 多项式**。一次项是 $\nabla f(x_0)^{\mathsf T}\Delta$，增量非零时等于单位方向导数乘上走的距离；二次项正是 $\Delta^{\mathsf T}H(x_0)\Delta/2$。

能一直求导，就能一直加下去得到原函数吗？取 $f(0)=0$，在 $t\ne0$ 时令 $f(t)=e^{-1/t^2}$。每次在非零处求导都会得到关于 $1/t$ 的某个多项式乘 $e^{-1/t^2}$。当 $t$ 趋于零，指数衰减比任意次幂增长都快，即使再除以 $t$ 求差商，极限仍为零。这样逐次算下去，零点的所有阶导数都是零。

所以把这些项加到无穷，得到的 **Taylor 级数**处处为零，原函数在非零处却为正。要把求和上限换成 $\infty$ 并写成精确等号，还要保证级数在所考虑的地方确实表示原函数。能在每一点附近这样表示的函数称为**解析函数**。

## 高斯混合模型的协方差估计

### 高斯密度与对数似然

现在回到那片横宽竖窄的数据。纸上有四个点 $(2,0)^{\mathsf T},(-2,0)^{\mathsf T},(0,1)^{\mathsf T},(0,-1)^{\mathsf T}$，中心恰在原点。横坐标离中心的距离平方取平均，是 $(4+4+0+0)/4=2$；纵坐标算出来只有 $1/2$。这样的平均平方偏差叫作**方差**。若把这四个点当作一片更大的数据云里抽到的样本，拿 $2$ 和 $1/2$ 来描述整片云的宽窄，有什么依据？

先给「一片云」选一种具体的数学描述。**高斯分布**用一列数 $\mu_k$ 表示第 $k$ 片云的中心，也叫作**均值**，$\mu$ 读作 mu。另用一张 $d\times d$ 的**协方差矩阵** $\Sigma_k$ 描述 $d$ 个坐标的散布，$\Sigma$ 读作大写 sigma。对角元是各坐标的方差。非对角元看两个坐标偏离中心的量相乘，平均起来是正是负，叫作**协方差**。若横坐标偏大时纵坐标也常偏大，乘积就倾向于正，点云可能是斜着铺开的。

沿方向 $v$ 看投影，偏离中心的量为 $v^{\mathsf T}(x-\mu_k)$。把它平方再取平均，两边各有一份 $v$，中间正是各坐标偏差的乘积平均，所以投影方差为 $v^{\mathsf T}\Sigma_k v$。要有普通的 $d$ 维高斯密度，不能在任何非零方向上压成零宽，故要求 $\Sigma_k$ 对称正定。它的特征值都是正的，逆存在且也对称正定。

在特征方向上，协方差表是对角的，特征值就是沿各轴的方差。行列式在连续两次变换下相乘，因为体积倍数相乘，即 $\det(AB)=\det A\det B$。换到正交坐标再换回来，两个换坐标的倍数抵消，所以行列式是这些方差的乘积，必为正。类似地，由迹的循环置换，$\operatorname{tr}(Q^{\mathsf T}\Sigma_k Q)=\operatorname{tr}(\Sigma_k QQ^{\mathsf T})=\operatorname{tr}\Sigma_k$，迹就是特征值之和。

记 $z=x-\mu_k$。在这样的坐标里，各轴的偏差平方分别除以该轴方差再相加，写回原坐标就是 $z^{\mathsf T}\Sigma_k^{-1}z$。例如 $\Sigma_k=\operatorname{diag}(2,1/2)$，横着离开中心一步，这个量是 $1/2$，竖着一步却是 $2$。高斯模型规定位置 $x$ 处的**概率密度**为

$$
p_k(x)=\frac{1}{(2\pi)^{d/2}\sqrt{\det\Sigma_k}}
\exp\left(-\tfrac12 z^{\mathsf T}\Sigma_k^{-1}z\right).
$$

这里 $\exp(t)=e^t$。密度乘上很小一块区域的体积，近似给出样本落进其中的概率。把云铺宽，偏离中心同样远受到的惩罚变小，但为使总概率仍为 $1$，密度也要摊薄。分母里的 $\sqrt{\det\Sigma_k}$ 正是各轴宽度，也就是方差平方根的乘积。

先假设 $n$ 个独立样本 $x_1,\ldots,x_n$ 都来自这一片云。固定观测值，把密度乘积当作参数的函数，叫作**似然**。选让它最大的参数，叫作**最大似然估计**。自然对数严格递增，不改变最大的位置，又能把乘积变成和。略去不含参数的常数，记 $z_i=x_i-\mu_k$，得到**对数似然** $\ell$（读作 ell）：

$$
\ell(\mu_k,\Sigma_k)=-\frac n2\log\det\Sigma_k-\frac12\sum_{i=1}^n z_i^{\mathsf T}\Sigma_k^{-1}z_i.
$$

### 均值与协方差的梯度

先固定 $\Sigma_k$，看中心该放在哪儿。改中心，所有偏差都往相反方向动，$\mathrm dz_i=-\mathrm d\mu_k$。二次型左右两边各动一次，因为逆是对称的，两项相同，抵消了系数里的 $1/2$：

$$
\mathrm d\ell=\sum_i z_i^{\mathsf T}\Sigma_k^{-1}\mathrm d\mu_k,\qquad
\nabla_{\mu_k}\ell=\Sigma_k^{-1}\sum_i z_i.
$$

要让梯度为零，需 $\sum_i(x_i-\mu_k)=0$，即 $\mu_k=\frac1n\sum_i x_i$。这个平均值对任何固定的正定协方差都最优。因为从平均值再挪动 $u$，偏差变成 $z_i-u$。展开二次和，交叉项含 $\sum_i z_i=0$，只多出 $nu^{\mathsf T}\Sigma_k^{-1}u$。只要 $u\ne0$，多出的量就为正，而它前面的负号会让对数似然变小。

现在固定中心。看 $\Sigma_k$ 的微分，第一项直接用对数行列式公式，第二项的逆一求微分，就多一个负号：

$$
\begin{aligned}
\mathrm d\left(-\tfrac n2\log\det\Sigma_k\right)
&=-\tfrac n2\operatorname{tr}(\Sigma_k^{-1}\mathrm d\Sigma_k),\\
\mathrm d\left(-\tfrac12\sum_i z_i^{\mathsf T}\Sigma_k^{-1}z_i\right)
&=\tfrac12\sum_i z_i^{\mathsf T}\Sigma_k^{-1}(\mathrm d\Sigma_k)\Sigma_k^{-1}z_i.
\end{aligned}
$$

第二行每项只有一个数，加上迹并不改变它的值。把增量右边的 $\Sigma_k^{-1}z_i$ 循环移到最前面，两份偏差恰好靠在了一起，成为 $z_i z_i^{\mathsf T}$。于是第二行等于

$$
\tfrac12\operatorname{tr}\left(\Sigma_k^{-1}\left(\sum_i z_i z_i^{\mathsf T}\right)\Sigma_k^{-1}\mathrm d\Sigma_k\right).
$$

中间那张表除以样本数，记作 $S_k=\frac1n\sum_i z_i z_i^{\mathsf T}$。均值取样本平均时，它就是最大似然估计中用的**样本协方差**。这里的分母 $n$ 来自前面 $n$ 个密度各自的一份对数行列式；若要求反复抽样得到的估计平均起来等于总体协方差，即做**无偏估计**，用样本均值时通常改除以 $n-1$（$n>1$），那是另一个要求。

两项迹里增量前的矩阵都对称，转置不改变它们。因此按 Frobenius 内积读出

$$
\nabla_{\Sigma_k}\ell=-\tfrac n2\Sigma_k^{-1}+\tfrac n2\Sigma_k^{-1}S_k\Sigma_k^{-1}.
$$

协方差只允许对称变化，这张对称梯度表给出的内积正适用于这些增量。若只把上三角存成独立参数，改一个非对角参数时，上下两格同步变，要把两格的贡献加起来。

把梯度置零，约掉 $n/2$，再在左右各乘一份 $\Sigma_k$，就剩 $-\Sigma_k+S_k=0$。拿最初那四个点来算，四个外积之和为 $\operatorname{diag}(8,2)$，所以 $S_k=\operatorname{diag}(2,1/2)$。若先猜 $\Sigma_k=I$，梯度为 $-2I+2S_k=\operatorname{diag}(2,-1)$，确实提示我们把横向方差调大、纵向方差调小。代入 $\Sigma_k=S_k$，两项正好抵消。

### 最大似然解的存在与唯一性

梯度为零只说明找到了驻点。要知道有没有更好的协方差，可以直接比较任意候选 $\Sigma_k$ 和 $S_k$ 给出的分数。先假设 $S_k$ 正定。把 $z_i^{\mathsf T}\Sigma_k^{-1}z_i$ 写成迹，再把 $z_i$ 移到最前面，就能把对数似然写成

$$
\ell=-\tfrac n2\left(\log\det\Sigma_k+\operatorname{tr}(\Sigma_k^{-1}S_k)\right).
$$

在 $\Sigma_k=S_k$ 时，迹是 $\operatorname{tr}I=d$。两种取值相减，需要同时处理 $\det S_k/\det\Sigma_k$ 和 $\operatorname{tr}(\Sigma_k^{-1}S_k)$。如果这两个数恰好是一张对称正定矩阵的行列式与迹，就能把乘积与和都换成同一批正特征值。

直接用 $\Sigma_k^{-1}S_k$ 未必对称。把 $S_k$ 拆成两半，一半移到左边：若 $S_k=Q\operatorname{diag}(s_1,\ldots,s_d)Q^{\mathsf T}$，令 $S_k^{1/2}=Q\operatorname{diag}(\sqrt{s_1},\ldots,\sqrt{s_d})Q^{\mathsf T}$。它自己乘自己就是 $S_k$。取

$$
M=S_k^{1/2}\Sigma_k^{-1}S_k^{1/2}.
$$

对任意非零 $v$，$S_k^{1/2}v$ 仍非零，用它代入 $\Sigma_k^{-1}$ 的二次型得到正数，所以 $M$ 对称正定。由行列式乘法和迹的循环置换，$\det M=\det S_k/\det\Sigma_k$，$\operatorname{tr}M=\operatorname{tr}(\Sigma_k^{-1}S_k)$。设 $M$ 的正特征值为 $t_j$，则

$$
\ell(\mu_k,\Sigma_k)-\ell(\mu_k,S_k)
=\tfrac n2\sum_{j=1}^d(\log t_j-t_j+1).
$$

看一项就够了：$\log t-t+1$ 在 $t>0$ 时导数为 $1/t-1$，在 $1$ 左边为正、右边为负，唯一最大值是 $t=1$ 时的 $0$。所以差值至多为零，且须所有 $t_j=1$ 才相等。此时 $M=I$，两边撤去 $S_k^{1/2}$ 就得到 $\Sigma_k=S_k$。这才说明它是唯一的最大值点。

如果所有二维样本都在横轴上呢？中心化后的第二坐标全是零，$S_k$ 的第二行、第二列也全是零。拿它当协方差既没法求逆，也没有普通的二维密度。试着固定横向方差为正，把纵向方差从一个正数不断缩小。所有样本的纵向偏差都是零，二次项不变；行列式却趋于零，$-\log\det\Sigma_k$ 趋向正无穷。

一般地，$v^{\mathsf T}S_kv=\frac1n\sum_i(v^{\mathsf T}z_i)^2\ge0$。若 $S_k$ 奇异，就存在零特征值，其方向上每个样本的投影偏差都必须为零。沿这个方向把候选协方差的方差压向零，同样可以让似然无限增大，不存在正定的有限最大似然解。

### 混合分量的加权更新

一片云的中心和散布已经找到了。如果数据来自几片相互重叠的云，一个点落在两片云之间，该把它算给谁？

**高斯混合模型**（GMM）给每个高斯分量一个非负比例 $c_k$，所有比例之和为 $1$。先按比例选一片云，再从中取样。若只看到 $x_i$，看不到它来自哪一片，样本密度就是各条可能路径的密度相加：$\sum_k c_kp_k(x_i)$。所以独立样本的观测数据的对数似然是

$$
\sum_i\log\left(\sum_k c_kp_k(x_i)\right).
$$

这里先求和再取对数，不能把对数拆进和号里。比如两片云各占一半，在某点的密度分别是 $1$ 和 $3$，混合密度的对数为 $\log 2$，平均两个对数却只有 $\log\sqrt3$。

一种做法是先用当前参数，看每片云在这个点的密度贡献占总数的几成。混合密度为正时，第 $i$ 个样本属于分量 $k$ 的条件概率为

$$
r_{ik}=\frac{c_kp_k(x_i)}{\sum_j c_jp_j(x_i)}.
$$

刚才两片云分别分到 $1/4$ 和 $3/4$ 份样本。暂时固定这些份额，针对第 $k$ 片云最大化 $\sum_i r_{ik}\log p_k(x_i)$。每个样本原来贡献一次，现在贡献 $r_{ik}$ 次。若有效样本数 $N_k=\sum_i r_{ik}>0$，前面的求导只需在每个样本项前乘上这份权重，把 $n$ 换成 $N_k$：

$$
\mu_k=\frac{\sum_i r_{ik}x_i}{N_k},\qquad
\Sigma_k=\frac{\sum_i r_{ik}(x_i-\mu_k)(x_i-\mu_k)^{\mathsf T}}{N_k}.
$$

若 $N_k=0$，没有分给它的数据，两个除法都没有定义。即使有数据，也要检查所得协方差是否正定。这只是固定归属权重后更新均值和协方差的一步；换了参数，下一次算出的归属也可能变，并没有一次解出整个混合模型的最优参数。

取三个样本 $(0,0)^{\mathsf T},(2,0)^{\mathsf T},(0,2)^{\mathsf T}$，给某一分量的固定权重分别为 $1,1/2,1/2$。它们合计两份，横纵坐标各贡献 $1$，中心就在 $(1/2,1/2)^{\mathsf T}$。要算散布，可以把括号乘开，两项交叉项各减去一次均值外积，最后一项又加回来一次，因此

$$
\Sigma_k=\frac{\sum_i r_{ik}x_i x_i^{\mathsf T}}{N_k}-\mu_k\mu_k^{\mathsf T}
=I-\begin{bmatrix}1/4&1/4\\1/4&1/4\end{bmatrix}
=\begin{bmatrix}3/4&-1/4\\-1/4&3/4\end{bmatrix}.
$$

三个原始点每个都有一个坐标为零，为什么还算出了负的协方差？因为算的是相对中心的偏差。右边那个点在中心的右下方，上面那个点在中心的左上方，它们的两个偏差都一正一负。把这张表乘 $(1,1)^{\mathsf T}$ 得到原向量的一半，乘 $(1,-1)^{\mathsf T}$ 得到原向量本身。两个特征值 $1/2$ 和 $1$ 都为正，云确实有两维宽度，而散得更宽的正是从左上到右下的方向。
