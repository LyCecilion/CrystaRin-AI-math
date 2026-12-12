# 第九章 无约束优化算法

在数轴上从 $3$ 出发，想让 $f(x)=x^2/2$ 变小。这里的切线斜率是 $f'(3)=3$，向右走会升高。那就往左走，试试把斜率前面加个负号，拿 $-3$ 当作这一步的改变量：

$$
x=3-3=0,\qquad f(0)=0.
$$

一步就到了最低点。要是觉得坡很陡，沿同一个方向多走些，把刚才的改变量乘以 $3$ 呢？

$$
x=3-3\times 3=-6,\qquad f(-6)=18.
$$

出发时才 $f(3)=9/2$，走完居然翻了两番。往左走的确能下坡，只是走到 $0$ 以后再往左，坡就变成上坡了。

我们要找的是使**目标函数** $f$ 尽可能小的点。这里没有规定 $x$ 必须在哪一段，也没有别的条件要满足，这叫**无约束优化**。刚才的两次尝试，选的**方向**一样，给这支箭头乘的倍数却不同。这个倍数叫**步长**。

## 梯度下降法

### 固定步长与位置误差

把步长记成 $\alpha$，读作 alpha。假如每次都在当前位置重新求导，把导数取负后乘以步长来更新位置，步长始终不变，能不能逐渐靠近 $0$？

从 $x_0=3$ 开始，第一步得到 $x_1=3-3\alpha$。第二步要用新位置的斜率 $f'(x_1)=x_1$，于是 $x_2=x_1-\alpha x_1$。这样反复用同一条规则算下一个点，叫作**迭代**。从第 $k$ 个点出发，规则就是

$$
x_{k+1}=x_k-\alpha f'(x_k)=(1-\alpha)x_k.
$$

试两种步长。取 $0.01$ 时第一步到 $3\times0.99=2.97$；取 $1.5$ 时第一步就越过了原点，到 $3\times(-0.5)=-1.5$。

| 步数 $k$ | $\alpha=0.01$ 时的位置 | $\alpha=1.5$ 时的位置 |
| --- | --- | --- |
| 0 | $3$ | $3$ |
| 1 | $2.97$ | $-1.5$ |
| 2 | $2.9403$ | $0.75$ |
| 3 | $2.910897$ | $-0.375$ |

右边每步都越过原点，反而更快。离最优点的距离才是我们关心的**位置误差**。左边每次还剩上次的 $99\%$，右边只剩一半。

从任意非零点出发，误差每次都乘 $|1-\alpha|$。要让它趋于零，也就是让位置**收敛**到原点，恰好需要 $|1-\alpha|<1$，即 $0<\alpha<2$。取 $2$ 就在两边等距离地跳，超过 $2$ 则越跳越远。这个范围是从 $f'(x)=x$ 算出来的，换个函数就要重新考虑。

### 梯度与下降方向

如果可以同时调两个数，往左还是往右就不够用了。看这个函数：

$$
f(u,v)=\tfrac12u^2+v^2.
$$

从 $(2,1)$ 出发，先固定 $v$，只动 $u$。这时 $v^2$ 是常数，求导得到 $u$，在起点等于 $2$。反过来只动 $v$，求导得到 $2v$，在起点也等于 $2$。这样每次只让一个坐标变化而求出的导数，叫作**偏导数**。

把两个坐标竖着写成一列，叫作**列向量**。把对应的两个偏导数也按同样的顺序排成一列，就得到**梯度**：

$$
\mathbf x=\begin{pmatrix}u\\v\end{pmatrix},\qquad
\nabla f(\mathbf x)=\begin{pmatrix}u\\2v\end{pmatrix},\qquad
\mathbf g_0=\nabla f(\mathbf x_0)=\begin{pmatrix}2\\2\end{pmatrix}.
$$

这里 $\nabla f$ 读作「$f$ 的梯度」，$\mathbf g_k$ 记第 $k$ 个点的梯度。为节省地方，也把一列写成 $(u,v)^{\mathsf T}$，右上角的 $\mathsf T$ 表示**转置**，把行和列互换。

如果两个坐标一起动呢？选一支箭头 $\mathbf d=(p,q)^{\mathsf T}$，走 $\alpha$ 倍，代入原式：

$$
\begin{aligned}
f(2+\alpha p,1+\alpha q)
&=\tfrac12(2+\alpha p)^2+(1+\alpha q)^2\\
&=3+\alpha(2p+2q)+\alpha^2(p^2/2+q^2).
\end{aligned}
$$

把 $\alpha$ 当作变量，在 $0$ 处求导，最后一项的导数为零。起步斜率恰好是 $2p+2q$，也就是梯度与箭头的数量积。写成矩阵乘法，就是把左边一行与右边一列对应相乘再相加：

$$
\mathbf g_0^{\mathsf T}\mathbf d=
\begin{pmatrix}2&2\end{pmatrix}\begin{pmatrix}p\\q\end{pmatrix}=2p+2q.
$$

这不是二次函数的巧合。函数在当前点**可微**，意思是很小的位移造成的函数值变化，可以用各坐标的变化量乘相应偏导数再相加来近似，误差除以位移长度后趋于零。沿固定方向走 $\alpha\mathbf d$，把变化量除以 $\alpha$ 再让 $\alpha$ 趋于零，留下的就是 $\mathbf g_k^{\mathsf T}\mathbf d$。坐标有 $n$ 个时也一样。

只要这个数小于零，足够小的正步长就一定使函数值降低。这样的箭头给出了一个**下降方向**。比如 $(-1,0)^{\mathsf T}$ 的起步斜率为 $-2$，$(-1,-1)^{\mathsf T}$ 则是 $-4$。后者更陡吗？它本身也更长，照这样比，只要把箭头加长就能赢。

### 最速下降方向与停止条件

公平的办法是先把所有箭头都缩放到长度为 $1$。用 $\lVert\mathbf d\rVert$ 表示普通的欧氏长度，两维时就是 $\sqrt{p^2+q^2}$。对单位向量 $\mathbf d$，若梯度不为零，两者夹角记为 $\theta$（读作 theta），高中学过的数量积公式给出

$$
\mathbf g_k^{\mathsf T}\mathbf d=\lVert\mathbf g_k\rVert\cos\theta.
$$

余弦最小是 $-1$，此时两支箭头正好反向。所以按欧氏距离比较，**最速下降方向**就是负梯度的方向。比完以后不必再坚持箭头长为 $1$，因为可以用步长调节。通常直接取

$$
\mathbf d_k=-\mathbf g_k,\qquad
\mathbf x_{k+1}=\mathbf x_k+\alpha_k\mathbf d_k
=\mathbf x_k-\alpha_k\nabla f(\mathbf x_k).
$$

这就是**梯度下降法**，也叫**最速下降法**。每走一步都要重算梯度。实际移动的距离是 $\alpha_k\lVert\mathbf d_k\rVert$，机器学习里常把 $\alpha_k$ 叫作**学习率**。只要梯度不为零，起步斜率 $-\lVert\mathbf g_k\rVert^2$ 就严格小于零。

梯度为零时，每个方向的起步斜率都是零。这样的点叫作**驻点**。在可微的无约束问题中，附近没有更低点的**局部极小点**一定是驻点，否则往负梯度方向走一小步就能找到更低点。反过来却不行：$x^2$、$-x^2$ 和 $x^3$ 在 $0$ 处的导数都为零，分别对应极小点、极大点和两者都不是的点。

实际计算往往等不到梯度恰好为零。给定容许误差 $\varepsilon>0$（读作 epsilon），每轮先看 $\lVert\mathbf g_k\rVert\le\varepsilon$ 是否成立，成立就停，否则再算方向和步长。这个**停止条件**只检查驻点条件满足得怎样，没检查离最低点有多远。两步位置变化很小也可能只是步长太小。程序还常设迭代次数上限，用完次数和达到精度要分开报告。

## 线搜索

### 精确线搜索与梯度正交

刚才在 $(2,1)$ 算出的负梯度是 $(-2,-2)^{\mathsf T}$。沿它走，两个坐标总是减少同样多，差始终是 $1$。这样无论怎么挑步长，都不可能直接走到 $(0,0)$。

既然这一步只能在这条射线上选点，不妨先找其中最低的那个。把函数值写成步长的函数 $\phi$（读作 phi）：

$$
\phi(\alpha)=f(2-2\alpha,1-2\alpha)
=2(1-\alpha)^2+(1-2\alpha)^2=3-8\alpha+6\alpha^2.
$$

这是开口向上的抛物线，令 $\phi'(\alpha)=12\alpha-8=0$，得到 $\alpha_0=2/3$。代回两个坐标：

$$
\mathbf x_1=\begin{pmatrix}2\\1\end{pmatrix}
+\tfrac23\begin{pmatrix}-2\\-2\end{pmatrix}
=\begin{pmatrix}2/3\\-1/3\end{pmatrix},\qquad
\mathbf g_1=\begin{pmatrix}2/3\\-2/3\end{pmatrix}.
$$

新梯度还不为零，却有 $\mathbf g_1^{\mathsf T}\mathbf d_0=-4/3+4/3=0$。也就是说，新梯度与旧方向垂直，数学上也叫**正交**。沿原来的直线再往前或往后都不会更低，换成 $-\mathbf g_1$ 却还能下降。

固定方向，只选步长，叫作**线搜索**。像刚才那样在整条射线上找最低点，叫作**精确线搜索**：

$$
\phi(\alpha)=f(\mathbf x_k+\alpha\mathbf d_k),\qquad
\alpha_k\in\operatorname*{arg\,min}_{\alpha\ge0}\phi(\alpha).
$$

$\operatorname{arg\,min}$ 收集所有使函数取得最小值的参数，刚才选的是 $2/3$，不是最低的函数值 $1/3$。若最小值在内部 $\alpha_k>0$ 取得，那里沿着这支箭头的斜率就是零：

$$
0=\phi'(\alpha_k)=\nabla f(\mathbf x_{k+1})^{\mathsf T}\mathbf d_k.
$$

一般函数的导数为零只说明有了候选点，还要比较高低。允许 $\alpha=0$ 时，只要最低点存在，就不会选到比起点更高的点；方向选得不好，也可能选中 $0$，原地不动。甚至可能没有最低点：从 $0$ 沿正方向走，$e^{-x}$ 一直变小，却永远取不到 $0$。

### 正定二次函数的精确步长

每换一次方向都要重新展开两个平方吗？观察刚才的 $3-8\alpha+6\alpha^2$。常数是起点高度，一次项系数是起步斜率。只要能直接算出二次项系数，就知道斜率要走多远才会变成零。

对 $u^2/2+v^2$，沿 $(p,q)^{\mathsf T}$ 的二次项系数是 $(p^2+2q^2)/2$。这里的 $1,2$ 同样出现在梯度 $(u,2v)^{\mathsf T}$ 里。把它们放进一张方表，也就是一个**矩阵**：

$$
A=\begin{pmatrix}1&0\\0&2\end{pmatrix},\qquad
A\mathbf d=\begin{pmatrix}1p+0q\\0p+2q\end{pmatrix}=\begin{pmatrix}p\\2q\end{pmatrix},\qquad
\mathbf d^{\mathsf T}A\mathbf d=p^2+2q^2.
$$

矩阵乘一列，就是每一行各和这一列做一次数量积。若把对角线外的两个 $0$ 都换成 $1$，就会多出两个 $pq$。所以这种写法还能容纳两个坐标相乘的交叉项。形如 $\mathbf d^{\mathsf T}A\mathbf d$ 的式子叫作**二次型**。

我们取 $A$ 为**对称矩阵**，即沿主对角线翻折后不变，$A^{\mathsf T}=A$。若对每个非零 $\mathbf d$ 都有 $\mathbf d^{\mathsf T}A\mathbf d>0$，就称它**正定**，记作 $A\succ0$。这恰好保证沿任何方向截出来的抛物线都开口向上。

再允许加上一次项和常数，得到**正定二次函数**：

$$
f(\mathbf x)=\tfrac12\mathbf x^{\mathsf T}A\mathbf x+\mathbf b^{\mathsf T}\mathbf x+c,\qquad A\succ0.
$$

其中 $A,\mathbf b,c$ 固定。把 $\mathbf x_k+\alpha\mathbf d_k$ 放进二次项的左右两边。各取一次 $\alpha$ 就得到二次项；只从一边取 $\alpha$ 有两种取法，因 $A$ 对称，$\mathbf x_k^{\mathsf T}A\mathbf d_k=\mathbf d_k^{\mathsf T}A\mathbf x_k$，两项相加正好抵消前面的 $1/2$。再加上一次项的变化：

$$
\phi(\alpha)=f(\mathbf x_k)+\alpha\mathbf d_k^{\mathsf T}(A\mathbf x_k+\mathbf b)
+\tfrac12\alpha^2\mathbf d_k^{\mathsf T}A\mathbf d_k.
$$

依次让 $\mathbf d_k$ 沿各坐标轴走一个单位，一次项系数就依次给出各个偏导数。所以 $\mathbf g_k=A\mathbf x_k+\mathbf b$。沿非零方向，斜率从 $\mathbf g_k^{\mathsf T}\mathbf d_k$ 开始，每增加一单位步长就增加 $\mathbf d_k^{\mathsf T}A\mathbf d_k$。若初始斜率非负，射线最低点就是起点；若为负，令斜率等于零，得到

$$
\alpha_k=-\frac{\mathbf g_k^{\mathsf T}\mathbf d_k}{\mathbf d_k^{\mathsf T}A\mathbf d_k}.
$$

特别地，取 $\mathbf d_k=-\mathbf g_k\ne\mathbf0$ 时，分子变成梯度长度的平方：

$$
\alpha_k=\frac{\lVert\mathbf g_k\rVert^2}{\mathbf g_k^{\mathsf T}A\mathbf g_k}.
$$

### 最速下降法的折线路径

回到 $u^2/2+v^2$。在 $\mathbf x_1$，两个梯度分量是 $2/3,-2/3$，代入上式，步长为 $(4/9+4/9)/(4/9+8/9)=2/3$，和第一步一样。于是

$$
\mathbf x_2=\begin{pmatrix}2/3\\-1/3\end{pmatrix}
-\tfrac23\begin{pmatrix}2/3\\-2/3\end{pmatrix}
=\begin{pmatrix}2/9\\1/9\end{pmatrix}.
$$

| 步数 $k$ | 到达时用的步长 | $\mathbf x_k^{\mathsf T}$ | $\lVert\mathbf g_k\rVert$ | $f(\mathbf x_k)$ |
| --- | --- | --- | --- | --- |
| 0 | — | $(2,1)$ | $2\sqrt2$ | $3$ |
| 1 | $2/3$ | $(2/3,-1/3)$ | $2\sqrt2/3$ | $1/3$ |
| 2 | $2/3$ | $(2/9,1/9)$ | $2\sqrt2/9$ | $1/27$ |
| 3 | $2/3$ | $(2/27,-1/27)$ | $2\sqrt2/27$ | $1/243$ |

只要两个梯度分量绝对值相同，它们的平方就能从分子分母中约掉，步长总是 $2/(1+2)=2/3$。而用这个步长，$u$ 乘 $1-2/3=1/3$，$v$ 乘 $1-4/3=-1/3$，下一轮梯度分量的绝对值又相同。所以这个规律一直成立：

$$
\mathbf x_k=3^{-k}(2,(-1)^k)^{\mathsf T}.
$$

位置误差每步缩到原来的 $1/3$，像这样误差按固定比例缩小，是**线性收敛**。函数值由坐标平方组成，每步缩到 $1/9$。走多少个有限步都到不了原点。若换成 $A=I$，其中**单位矩阵** $I$ 的主对角线上全是 $1$、其余为 $0$，乘任何向量都不改变它，步长公式就给出 $1$，从非最优点一步便到 $\mathbf x_k-(\mathbf x_k+\mathbf b)=-\mathbf b$。

把纵向再变陡一点，改成 $f(u,v)=(u^2+4v^2)/2$，从 $(4,1)$ 出发。梯度是 $(4,4)^{\mathsf T}$，步长是 $32/80=0.4$，第一步就走到 $(4-1.6,1-1.6)=(2.4,-0.6)$。

![椭圆等高线上最速下降的折线与牛顿法的单步路径](images/descent-steps.svg)

先看椭圆。每一圈的函数值相同，所以叫作**等高线**，往内圈走才会降低。再从 $(4,1)$ 看折线，第一步跨过横轴，新梯度变成 $(2.4,-2.4)^{\mathsf T}$。第二步仍取 $0.4$，又跨回来，到 $(1.44,0.36)$。再走一步，梯度是 $(1.44,1.44)^{\mathsf T}$，终点是 $(0.864,-0.216)$。这次距离每步乘 $0.6$，函数值乘 $0.36$。

图里还有一支直达原点的箭头。它横向走了 $4$，纵向只走了 $1$。起点两个偏导数明明一样大，怎么知道纵向该少走这么多？这正是牛顿法要解决的问题。先看另一件事：如果连沿一条线找最低点都很费劲，值得每一步都找得这么准吗？

### 非精确线搜索与 Armijo 回溯

还用 $\phi(\alpha)=3-8\alpha+6\alpha^2$。起步斜率为 $-8$，沿起点切线估计，走 $\alpha$ 这么一步能降 $8\alpha$。只要求实际下降量达到预计的四分之一，行不行？

试 $\alpha=1$，函数值从 $3$ 降到 $1$，恰好降了 $2$，够了。虽然没有降到最低的 $1/3$，却只算了一次新函数值。这样只检查步长是否足够好，叫作**非精确线搜索**。

一般地，先选下降方向，记 $m_0=\phi'(0)<0$。选一个比例 $0<c_1<1$，要求 $\phi(0)-\phi(\alpha)\ge c_1(-\alpha m_0)$。移项就是 **Armijo 条件**：

$$
\phi(\alpha)\le\phi(0)+c_1\alpha m_0.
$$

若从 $\alpha=2$ 开始，刚才的函数值是 $11$，显然不行。把步长减半，试 $1$ 就通过了。这样从一个正步长开始，没通过就乘固定的缩短因子（如 $1/2$），叫作**回溯线搜索**。通常先试 $1$。

为什么不会一直缩下去？把条件两边减去 $\phi(0)$ 再除以正数 $\alpha$，左边的平均斜率趋于 $m_0$，右边是 $c_1m_0$。因为 $m_0<0$，有 $m_0<c_1m_0$，所以足够短的步子一定通过。它保证本轮能找到下降步，并不保证随便选一串越来越小的步长都能走到最优点。

### Goldstein 条件与 Wolfe 条件

刚才只走 $0.01$，实际下降 $0.0794$，也超过了要求的 $0.02$。可脚下的斜率还剩 $-7.88$，几乎没变。想排除这样的短步，有两种思路。

一种是看平均斜率。若它还特别接近起步斜率，可能刚迈开脚就停了。**Goldstein 条件**选 $0<c<1/2$，把平均斜率夹在 $(1-c)m_0$ 和 $cm_0$ 之间，即

$$
\phi(0)+(1-c)\alpha m_0\le\phi(\alpha)\le\phi(0)+c\alpha m_0.
$$

例如取 $c=1/4$，要求平均斜率介于 $-6$ 和 $-2$。刚才的 $-7.94$ 就通不过左边的限制。

另一种是直接看终点斜率。**Wolfe–Powell 条件**，简称 **Wolfe 条件**，在 Armijo 条件之外再选 $c_1<c_2<1$，要求

$$
\phi'(\alpha)\ge c_2m_0.
$$

取 $c_1=1/4,c_2=1/2$，终点斜率至少得升到 $-4$。如果已经越过谷底，正斜率再大也能通过这一条。**强 Wolfe 条件**保留 Armijo 条件，把斜率要求换成

$$
|\phi'(\alpha)|\le c_2|m_0|.
$$

这时还要检查斜率没超过 $4$。这些判据用几处函数值或斜率代替了求精确最低点。不过训练模型时，有时连算一次起点的完整梯度都很贵。

## 全梯度与随机梯度

### 单样本与小批量更新

假设我们只用一个数 $w$ 做预测。两条记录中，第一条希望预测为 $0$，第二条希望预测为 $2$。用预测误差平方的一半给每条记录打分，分数越低越好。这样的打分函数叫作**损失函数**：

$$
\ell_1(w)=w^2/2,\qquad \ell_2(w)=(w-2)^2/2.
$$

两条记录同样重要，取平均数，配成完全平方：

$$
F(w)=\frac{w^2+(w-2)^2}{4}=\tfrac12(w-1)^2+\tfrac12.
$$

在 $w=1$，两条记录给出的导数分别是 $1$ 和 $-1$，意见正好抵消，平均损失也确实最低。若来不及看完所有记录，每次只随手抽一条就更新呢？

用学习率 $0.1$，抽到第一条就到 $1-0.1\times1=0.9$，抽到第二条就到 $1-0.1\times(-1)=1.1$。无论哪一种，平均损失都从 $0.5$ 升到 $0.505$。两种改法平均起来正好是原地不动，实际抽一次却一定会离开最低点。

有 $N$ 条记录、多个待调参数时，把参数排成一列 $\mathbf w$。固定同一组参数，让下标 $i$ 从 $1$ 变到 $N$，把所有损失相加再除以 $N$。连加用 $\sum$ 表示：

$$
F(\mathbf w)=\frac{\ell_1(\mathbf w)+\ell_2(\mathbf w)+\cdots+\ell_N(\mathbf w)}N
=\frac1N\sum_{i=1}^N\ell_i(\mathbf w).
$$

和的导数等于导数的和，对每个坐标都成立。所以用全体记录算出来的**全梯度**是

$$
\nabla F(\mathbf w)=\frac1N\sum_{i=1}^N\nabla\ell_i(\mathbf w).
$$

用它做一次**全梯度下降**，要先算完 $N$ 份样本梯度。若每次只随机抽一条 $i_k$，叫作**随机梯度下降**（Stochastic Gradient Descent，SGD）。把训练时的学习率记为 $\eta_k$（$\eta$ 读作 eta），更新为

$$
\mathbf w_{k+1}=\mathbf w_k-\eta_k\nabla\ell_{i_k}(\mathbf w_k).
$$

也可以一次抽一批，用这一批梯度的平均值。这叫作**小批量随机梯度下降**。记批内样本编号为 $\mathcal B_k$，批内条数为 $|\mathcal B_k|=m$，只加这一批的项：

$$
\mathbf w_{k+1}=\mathbf w_k-\eta_k\frac1m\sum_{i\in\mathcal B_k}\nabla\ell_i(\mathbf w_k).
$$

在两条记录的例子里，把两条都拿来就不会动。实际训练常取介于 $1$ 和 $N$ 之间的批大小，让多条样本并行计算。按样本梯度的份数算，一步分别要用全梯度的 $1/N$ 或 $m/N$。这不是运行时间的比例，读数据和并行计算都要考虑，达到同样精度的步数也可能不同。

### 梯度估计的期望与方差

多抽几条能让结果稳定多少？假如在同一个位置，三条样本给出的导数分别是 $-2,1,4$。完整导数为 $1$。等概率抽一条，把可能的结果按各自的概率加权平均，叫作**期望**，这里也等于 $1$。

要量出波动大小，不能把偏差直接平均，正负会抵消。把偏差平方后取期望，叫作**方差**。单抽一条的方差是

$$
\frac{(-2-1)^2+(1-1)^2+(4-1)^2}3=6.
$$

若每次等概率抽两条不同的，三种批均值分别为 $-1/2,1,5/2$。期望还是 $1$，方差却只有 $(9/4+0+9/4)/3=3/2$。即使这样也可能抽到负数。比如单抽到 $-2$，用 $0.1$ 更新就向右走 $0.2$，而完整导数为正，局部下坡方向向左。仅凭这些导数也不知道这段路上坡度如何变化，无法保证每步都让完整损失下降。

对于多个参数，逐个坐标算平均就行。若给定当前参数后，仍从全体样本中重新均匀抽一条，就有

$$
\mathbb E[\nabla\ell_{i_k}(\mathbf w_k)\mid\mathbf w_k]=\nabla F(\mathbf w_k).
$$

竖线右边是已知的当前参数，左边是还随抽样变化的量。这个**条件期望**等于要估计的全梯度，叫作**条件无偏**。均匀抽一批的平均梯度也有这一性质。

若每次抽完放回，独立抽 $m$ 次，固定某一坐标，各次偏差的平均值都为零。把偏差和的平方展开，不同次偏差乘积的期望因独立而为零，只剩 $m$ 个平方项。再除以 $m^2$，批均值的方差就只有单抽的 $1/m$。例如刚才有放回抽两次得到 $6/2=3$；均匀无放回抽一批，方差还会小些或相等，因为抽到偏大的数以后，余下数的平均值会往小的一边偏。

实际常把数据打乱，分批依次用完，再重新打乱。这样相邻批并不独立。比如两条记录里第一条已被抽走，下一次就只剩第二条。若当前参数透露了上一批抽到谁，就不能再把下一批的条件期望直接当成全梯度。固定顺序轮换也没有这种保证。

### 随机梯度下降的学习率

两条记录的例子里，即使正好走到了 $1$，只要学习率固定为 $0.1$，下一步仍要偏离 $0.1$。让学习率慢慢变小，抽样带来的扰动也会跟着变小。可如果缩得太快，后面所有步长加起来都很小，又可能还没走到附近就几乎不动了。

一种平衡办法是让步长总和无限增长，平方和却有限：

$$
\sum_{k=0}^{\infty}\eta_k=\infty,\qquad
\sum_{k=0}^{\infty}\eta_k^2<\infty.
$$

这里是看前若干项的和随项数增加怎样变化。比如 $\eta_k=1/(k+1)$，把 $1/2$ 单放一组，$1/3,1/4$ 放一组，接着每组项数翻倍，每组至少贡献 $1/2$。平方以后，先把首项 $1$ 单独放在一边。从 $1/(2^j+1)^2$ 加到 $1/(2^{j+1})^2$ 为一组（$j=0,1,2,\ldots$），共 $2^j$ 项，和不超过 $1/2^j$，这些上界相加是 $1+1/2+1/4+\cdots=2$。

光看步长还不够。一组常用的充分条件是：目标**强凸**，即沿任意单位方向，函数都至少比切线预测多出某个统一的正常数乘位移的平方；梯度变化的长度至多是两点距离的固定倍数；给定此前的抽样和当前位置后，随机梯度仍无偏，各坐标的条件方差有统一上界。在这些条件下配合上面的确定性学习率，可以得到以概率 $1$ 收敛到唯一最优点的结论。固定学习率遇到持续的抽样波动，往往只能在附近徘徊。若目标本身有多个高低不同的谷底，无偏也不意味着会到最低的那个。

## 牛顿法

### 斜率的变化与 Hessian 矩阵

回到等高线图。即使没有抽样误差，知道 $(4,1)$ 处的完整梯度是 $(4,4)^{\mathsf T}$，沿负梯度走仍会来回折返。少算了什么？

沿横向，偏导数是 $u$，往左走 $1$，它只从 $4$ 变成 $3$。沿纵向，偏导数是 $4v$，往下走 $1$，它已经从 $4$ 变成 $0$。要让两个偏导数同时变为零，位移 $(p,q)^{\mathsf T}$ 应该满足

$$
4+p=0,\qquad 4+4q=0.
$$

于是 $p=-4,q=-1$。这就是图里那支直达原点的箭头。两个方向起初一样陡，斜率变化的快慢却差了四倍。

斜率随位置的变化率，就是把导数再求一次导数，叫作**二阶导数**。这里用它衡量函数朝哪个方向弯、弯得多快，简称**曲率**。有两个坐标时，每个偏导数都可能随两个坐标变化。把梯度的每个分量分别对 $u,v$ 再求导，排成一行，得到 **Hessian 矩阵**，记作 $G_k=\nabla^2 f(\mathbf x_k)$。例如

$$
\nabla f=\begin{pmatrix}u\\4v\end{pmatrix}
\quad\Longrightarrow\quad G_k=\begin{pmatrix}1&0\\0&4\end{pmatrix}.
$$

第一行告诉我们横向偏导数怎么变，第二行告诉我们纵向偏导数怎么变。乘一列位移，得到一列梯度变化。若有 $n$ 个变量，表就有 $n$ 行 $n$ 列。以下讨论二阶偏导数连续的函数，这时先对哪个变量求导不影响混合二阶导数，因而 $G_k$ 对称。

### 二次近似与牛顿方程

一般函数走远了，斜率的变化率本身也会变。先假设在脚下这一小段路上，它保持当前值。只有一个变量时，起点斜率为 $g$，斜率变化率为 $G$，走了 $s$ 以后就预计斜率为 $g+Gs$。什么函数求导能得到它？一次项写 $gs$，二次项写 $Gs^2/2$，再补上出发时的高度就行了。

有多个坐标时，沿位移 $\mathbf s$ 的起步斜率是 $\mathbf g_k^{\mathsf T}\mathbf s$，梯度的预计变化是 $G_k\mathbf s$，再与 $\mathbf s$ 做数量积就得到沿这条线的斜率变化率。于是用下面的**二阶 Taylor 近似**代替附近的目标：

$$
f(\mathbf x_k+\mathbf s)\approx q_k(\mathbf s)
=f(\mathbf x_k)+\mathbf g_k^{\mathsf T}\mathbf s+\tfrac12\mathbf s^{\mathsf T}G_k\mathbf s.
$$

这个二次函数和原函数在起点的高度、各方向斜率及二阶导数都相同。对位移求梯度得到 $\mathbf g_k+G_k\mathbf s$。想让预计的新梯度为零，把这一步要走的位移记作 $\mathbf d_k$，得到**牛顿方程**

$$
G_k\mathbf d_k=-\mathbf g_k.
$$

若矩阵的作用可以撤销，就称它**可逆**，撤销操作记作 $G_k^{-1}$，满足 $G_k^{-1}G_k=G_kG_k^{-1}=I$。这时方程有唯一解，称为**牛顿方向** $\mathbf d_k=-G_k^{-1}\mathbf g_k$。程序通常直接解这组方程，不专门把逆矩阵算出来。

**纯牛顿法**每轮先检查梯度长度，未达标就解方程，取步长 $1$，即 $\mathbf x_{k+1}=\mathbf x_k+\mathbf d_k$，到新点重新计算。可方程只要求预计的梯度为零，凭什么说这是模型的最低点？

若 $G_k\succ0$，沿任何非零方向截取模型，得到的都是开口向上的抛物线，模型的驻点就是唯一最低点。此时矩阵也一定可逆：若某个非零向量被乘成零，它的二次型就等于零，和正定矛盾。因此方阵的列间没有多余的列，方程有唯一解。梯度不为零时，解也非零，把 $-\mathbf g_k=G_k\mathbf d_k$ 代回起步斜率：

$$
\mathbf g_k^{\mathsf T}\mathbf d_k=-\mathbf d_k^{\mathsf T}G_k\mathbf d_k<0.
$$

只知道可逆就不够。取 $f(x)=-x^2/2$，在 $1$ 处，通常的一阶导数和二阶导数都是 $-1$，方程 $-d=1$ 有唯一解 $d=-1$。起步斜率却是 $(-1)(-1)=1$，整步走到的是极大点 $0$。

### 正定二次函数的一步求解

若目标本来就是正定二次函数，刚才的近似式每一项都准确，$G_k=A$。牛顿方程变成

$$
A\mathbf d_k=-(A\mathbf x_k+\mathbf b),\qquad
A(\mathbf x_k+\mathbf d_k)+\mathbf b=\mathbf0.
$$

右式说的正是新点的真实梯度为零。从这里再往任意非零方向移动 $\mathbf s$，函数值只会增加 $\mathbf s^{\mathsf T}A\mathbf s/2>0$，所以一步就到整个空间中的唯一最低点，也叫**全局最优点**。

两个坐标互相影响时也能这样算。取

$$
f(u,v)=u^2+v^2+uv+2u-3v,\qquad \mathbf x_0=(0,0)^{\mathsf T}.
$$

对 $u$ 求导，$uv$ 贡献 $v$；对 $v$ 求导，它贡献 $u$。因此

$$
\nabla f=\begin{pmatrix}2u+v+2\\u+2v-3\end{pmatrix},\qquad
G_k=\begin{pmatrix}2&1\\1&2\end{pmatrix}.
$$

任取非零位移，$2p^2+2pq+2q^2=p^2+q^2+(p+q)^2>0$，确实正定。在起点解 $2p+q=-2$ 与 $p+2q=3$，第二式乘 $2$ 再减第一式给出 $3q=8$，回代得 $p=-7/3$。新点 $(-7/3,8/3)$ 的两个偏导数分别为 $(-14+8)/3+2=0$ 和 $(-7+16)/3-3=0$。

### 非二次函数的整步误差

把交叉项换成三次项，看看牛顿法预测得还准不准。取

$$
f(u,v)=4u^2+v^2-u^2v=(4-v)u^2+v^2.
$$

在原点附近，$4-v>0$，只要离开原点一点点，函数值就严格大于 $0$，所以原点是**严格局部极小点**。但走到 $v=5$ 这条线上，函数变成 $25-u^2$，想要多低都能办到。这个问题没有全局最低点。

先把每轮要用的导数算好。固定 $v$ 对 $u$ 求导，得到 $2(4-v)u$；固定 $u$ 对 $v$ 求导，得到 $2v-u^2$。再逐行求导：

$$
\nabla f=\begin{pmatrix}(8-2v)u\\2v-u^2\end{pmatrix},\qquad
\nabla^2 f=\begin{pmatrix}8-2v&-2u\\-2u&2\end{pmatrix}.
$$

从 $(1,1)$ 出发，梯度为 $(6,1)^{\mathsf T}$。Hessian 对应的二次型为 $6p^2-4pq+2q^2=4p^2+2(p-q)^2$，正定。牛顿方程是

$$
6p-2q=-6,\qquad -2p+2q=-1.
$$

相加得到 $4p=-7$，于是 $p=-7/4,q=-9/4$。起步斜率 $6p+q=-51/4$，的确向下。走完整步呢？

$$
f(1,1)=4,\qquad f(-3/4,-5/4)=\tfrac{21}4\cdot\tfrac9{16}+\tfrac{25}{16}=4.515625.
$$

差在哪里？把 $-(1+p)^2(1+q)$ 展开，二次模型唯一漏掉的项是 $-p^2q$。它在这一步等于 $441/64$，比模型预计下降的 $51/8$ 还大。正定只保证起步方向向下，不保证整步走完还比原来低。

继续在 $(-3/4,-5/4)$ 重新求导、解方程，得到第二步位移 $(0.595,1.085)^{\mathsf T}$。以下用 $\varepsilon=10^{-3}$，各轮计算与停止判断都用舍入前的数，表中只列近似值。

| $k$ | $\mathbf x_k^{\mathsf T}$ | $f(\mathbf x_k)$ | $\mathbf g_k^{\mathsf T}$ | $\lVert\mathbf g_k\rVert$ |
| --- | --- | --- | --- | --- |
| 0 | $(1,1)$ | $4$ | $(6,1)$ | $6.08276$ |
| 1 | $(-0.75,-1.25)$ | $4.515625$ | $(-7.875,-3.0625)$ | $8.44953$ |
| 2 | $(-0.155,-0.165)$ | $0.127289$ | $(-1.29115,-0.354025)$ | $1.33881$ |
| 3 | $(-0.00572644,-0.01112490)$ | $2.5530\times10^{-4}$ | $(-0.045939,-0.022283)$ | $0.051058$ |
| 4 | $(-1.5859,-1.6305)\times10^{-5}$ | $1.2719\times10^{-9}$ | $(-1.2687,-0.3261)\times10^{-4}$ | $1.3100\times10^{-4}$ |

第四步后梯度长度才小于 $10^{-3}$。这时很接近原点，尚未恰好到达。原点的 Hessian 对角线上为 $8,2$，其余为 $0$，两个方向都向上弯。

### 梯度趋于零而函数值不变的鞍点

只换个起点，从 $(3,4)$ 出发。暂时不解方程，先试着左右走几步：

$$
f(2,4)=16,\qquad f(3,4)=16,\qquad f(5,4)=16.
$$

因为 $v=4$ 恰好让 $u^2$ 前面的系数变成零，整条水平线上都有 $f(u,4)=16$。但这不等于这里的地面处处是平的。站在 $(3,4)$ 往上试一小步，令 $v=4+t$：

$$
f(3,4+t)=-9t+(4+t)^2=16-t+t^2.
$$

只要 $0<t<1$，就比 $16$ 低。也就是说，横向没有坡度，纵向却有下坡路。把 $u$ 换回任意值，就能看出纵向坡度还会随横向位置改变：

$$
f(u,4+t)=16+(8-u^2)t+t^2,\qquad
\nabla f(u,4)=\begin{pmatrix}0\\8-u^2\end{pmatrix}.
$$

若沿负梯度走，第一步应当向上。牛顿法会怎么走？把 $v=4$ 代入牛顿方程，仍用 $p,q$ 表示横向、纵向的位移：

$$
\begin{pmatrix}0&-2u\\-2u&2\end{pmatrix}
\begin{pmatrix}p\\q\end{pmatrix}=
\begin{pmatrix}0\\u^2-8\end{pmatrix}.
$$

先只看第一行。横向斜率现在已经是零，模型认为往纵向走 $q$ 会让它改变 $-2uq$。要让它继续为零，只要 $u\ne0$，就必须有 $q=0$。所以牛顿法居然放弃了眼前的下坡路，沿着高度不变的水平线走。

第二行变成 $-2up=u^2-8$。在起点 $u=3$，这就是 $-6p=1$，故 $p=-1/6$。走完横坐标变成 $17/6$，纵坐标仍是 $4$。高度没变，纵向斜率却从 $-1$ 变成了

$$
8-\left(\tfrac{17}{6}\right)^2=\tfrac{288-289}{36}=-\tfrac1{36}.
$$

下一轮仍能用同样的两行方程。把位移加回旧横坐标，得到一条只涉及横坐标的规则：

$$
u_{k+1}=u_k+\frac{8-u_k^2}{2u_k}
=\frac12\left(u_k+\frac8{u_k}\right).
$$

从正数出发，右边一直为正，所以每次除法都合法，纵坐标也就一直留在 $4$。第二步给出 $(17/6+48/17)/2=577/204$。

| $k$ | 横坐标 $u_k$ | 纵坐标 | 横向斜率 | 纵向斜率 $8-u_k^2$ | 函数值 |
| --- | --- | --- | --- | --- | --- |
| 0 | $3$ | $4$ | $0$ | $-1$ | $16$ |
| 1 | $17/6$ | $4$ | $0$ | $-1/36$ | $16$ |
| 2 | $577/204$ | $4$ | $0$ | $-1/41616$ | $16$ |

第二步后，梯度长度已经是 $1/41616<10^{-3}$，程序会停。**变小的是站在这里往纵向走时的坡度，实际走的却一直是横向。** 所以梯度越来越小和函数值丝毫不变完全可以同时发生。

如果不停，横坐标会去哪儿？要把纵向斜率也消掉，需要 $u^2=8$。取正根 $r=2\sqrt2$，把更新式减去 $r$，利用 $r^2=8$ 配方：

$$
u_{k+1}-r=\frac{u_k^2-2ru_k+r^2}{2u_k}=\frac{(u_k-r)^2}{2u_k}.
$$

从 $3>r$ 开始，每次误差仍为正，又因为 $(u_k-r)/(2u_k)<1/2$，每次误差都不到上次的一半。于是横坐标趋于 $r$，梯度趋于零。

在 $(r,4)$，横着走高度不变，竖着走高度变成 $16+t^2$。难道这就是局部最低点？还得试斜着走。让横纵坐标同时加上 $t$：

$$
f(r+t,4+t)=16+\bigl(8-(r+t)^2\bigr)t+t^2
=16+(1-2r)t^2-t^3.
$$

只要 $t>0$，这个值就低于 $16$。不论把范围缩得多小，竖着走都有更高点，斜着走都有更低点。这样的驻点叫作**鞍点**。

Hessian 也记录了这件事。在这里它是 $\begin{pmatrix}0&-2r\\-2r&2\end{pmatrix}$，对应的二次型沿 $(0,1)$ 为 $2$，沿 $(1,1)$ 为 $2-4r<0$。二次型有正有负，称矩阵**不定**。若用二阶方阵的**行列式**来判别，即主对角线两数之积减去另一条对角线两数之积，这里得到 $0\times2-(-2r)^2=-32$。

这也说明为什么牛顿方程照样能解。二阶方阵行列式非零就可逆，消元时两行不会相互抵消。对称矩阵还可以选互相垂直的坐标轴，使矩阵沿每根轴只把向量乘上一个数，这个数叫作**特征值**。两维时这两个数的乘积就是行列式，所以这里一正一负。方程的解唯一，找到的却是沿一根轴向上弯、沿另一根轴向下弯的地形。

### 奇异 Hessian 与牛顿方程无解

再换到 $(2,0)$，连第一步都可能走不出去。此时方程是

$$
\begin{pmatrix}8&-4\\-4&2\end{pmatrix}\begin{pmatrix}p\\q\end{pmatrix}
=\begin{pmatrix}-16\\4\end{pmatrix}.
$$

左边第二行是第一行的 $-1/2$，右边第二个数就该是 $8$，可它是 $4$。两行要求互相矛盾，方程无解。若把右边的 $4$ 换成 $8$，两行又只剩同一个要求，会有无穷多解。像这样不可逆的矩阵叫作**奇异矩阵**。奇异说明无法唯一确定牛顿步，究竟是无解还是多解，还得看右端。

### 牛顿法的局部二阶收敛

从 $(1,1)$ 出发的头一步走过了头，后几步却越来越准。为什么靠近解以后，用脚下的曲率预测下一步就特别有效？

假设 $\mathbf x^\star$ 处梯度为零、Hessian 正定。记从当前点直达解的位移为 $\mathbf h=\mathbf x^\star-\mathbf x_k$。如果知道它，当然不用迭代。现在只拿它来比较两件事：走 $\mathbf h$ 后真实梯度为零，走牛顿步 $\mathbf d_k$ 后预计梯度为零。给第一件事补上预测误差 $\mathbf r_k$：

$$
\begin{aligned}
\mathbf0&=\mathbf g_k+G_k\mathbf h+\mathbf r_k,\\
\mathbf0&=\mathbf g_k+G_k\mathbf d_k.
\end{aligned}
$$

相减得 $G_k(\mathbf d_k-\mathbf h)=\mathbf r_k$。左边括号里的差正好是新位置减去解。只要 $G_k$ 可逆，就有

$$
\mathbf x_{k+1}-\mathbf x^\star=G_k^{-1}\mathbf r_k.
$$

要从这里看出误差有多小，需要两条估计。

先看右边的 $\mathbf r_k$。假设附近的 Hessian 满足 **Lipschitz 条件**：在任意两点，同一单位向量分别乘两处的 Hessian，所得向量之差的长度不超过两点距离乘一个固定常数 $L$。沿 $\mathbf h$ 走到比例 $t$ 时，离起点 $t\lVert\mathbf h\rVert$，所以实际 Hessian 与起点的差作用到 $\mathbf h$ 上，长度至多为 $Lt\lVert\mathbf h\rVert^2$。

这正是用 $t$ 作变量时，真实梯度变化率和预计变化率的差的上界。从 $0$ 走到 $1$，把各小段的变化率误差乘小段宽度再累加，总误差不会超过这个上界图像下的三角形面积，即 $L\lVert\mathbf h\rVert^2/2$。

再看 $G_k^{-1}$。解处正定，沿所有单位方向的二次型有一个正的最小值。由于 Hessian 连续，足够靠近解时还能保住这个最小值的一半，记为 $m>0$。所以对任意非零 $\mathbf z$，

$$
m\lVert\mathbf z\rVert^2\le\mathbf z^{\mathsf T}G_k\mathbf z
\le\lVert\mathbf z\rVert\,\lVert G_k\mathbf z\rVert.
$$

最后一步只用了数量积中余弦不超过 $1$。这说明 $G_k$ 可逆，反过来解方程时长度至多放大到 $1/m$ 倍。合起来，若 $\mathbf x_0$ 足够近，每一步都留在这片区域里，就有

$$
\lVert\mathbf x_{k+1}-\mathbf x^\star\rVert
\le C\lVert\mathbf x_k-\mathbf x^\star\rVert^2,\qquad C=L/(2m).
$$

例如 $C=1$，误差从 $0.1$ 起，下一步至多 $0.01$，再下一步至多 $0.0001$。一般只要起始误差足够小，使 $C$ 乘误差小于 $1$，这个估计本身就保证下一步更近。这叫作**局部二阶收敛**，说的是误差至多按平方的量级缩小，不是说两步一定到达，也没有解释离解很远时怎么办。

## 阻尼牛顿法

### 牛顿方向上的线搜索

从 $(1,1)$ 出发时，已知方向 $(-7/4,-9/4)^{\mathsf T}$ 起步向下，问题出在整步太长。先试半步，落点为 $(1/8,-1/8)$，函数值只有 $41/512$，已经比原来的 $4$ 低得多。

这就有了**阻尼牛顿法**：每轮检查梯度长度，像纯牛顿法一样解 $G_k\mathbf d_k=-\mathbf g_k$，但走多少由原函数上的线搜索决定，更新成 $\mathbf x_{k+1}=\mathbf x_k+\alpha_k\mathbf d_k$。可以做 Armijo 回溯；如果线上最低点存在，计算也不贵，还可以精确地找它。

刚才的半步离最佳步长有多远？沿这个方向代入 $f(u,v)=(4-v)u^2+v^2$：

$$
\begin{aligned}
\phi(\alpha)&=(3+9\alpha/4)(1-7\alpha/4)^2+(1-9\alpha/4)^2\\
&=4-\tfrac{51}4\alpha+\tfrac{51}8\alpha^2+\tfrac{441}{64}\alpha^3.
\end{aligned}
$$

令导数为零，两边乘 $64$，得到 $1323\alpha^2+816\alpha-816=0$。在非负半轴上导数从负变正，只经过一次零点，正根 $\alpha_0\approx0.53534243$ 就是整条射线的最优步长。新点约为 $(0.06315075,-0.20452047)$，函数值约为 $0.0585963$，比半步还低些。

下一轮解出的方向约为 $(-0.060106,0.202719)^{\mathsf T}$，纵向改成往上了。这回沿射线一直走会怎样？对任意方向 $(p,q)^{\mathsf T}$，唯一的三次项来自 $-(u+\alpha p)^2(v+\alpha q)$，系数是 $-p^2q$。现在它为负，$\alpha$ 越来越大时函数值趋于负无穷。整条射线上已经没有最低点可找。

既然想找原点附近的谷底，改为每轮只在 $0\le\alpha\le1$ 内精确搜索。第一步的正根本来就在区间内，不受影响。这里限制的是本次试探的范围，并没有给原来的 $u,v$ 添加约束。

如何判断取内部的点还是端点？二次模型给出了常数、一次项和二次项，再补上刚才的三次项，求导得到

$$
\phi'(\alpha)=\mathbf g_k^{\mathsf T}\mathbf d_k
+\alpha\mathbf d_k^{\mathsf T}G_k\mathbf d_k-3\alpha^2p^2q.
$$

第二、三轮的起步斜率都为负，导数最先出现的正根分别约为 $1.01976$ 和 $1.00062$。整个区间都还在下降，故都取右端点 $1$。仍然用未舍入的值迭代和判断停止，表中为近似值。

| $k$ | 到达时用的步长 | $\mathbf x_k^{\mathsf T}$ | $f(\mathbf x_k)$ | $\lVert\mathbf g_k\rVert$ |
| --- | --- | --- | --- | --- |
| 0 | — | $(1,1)$ | $4$ | $6.08276$ |
| 1 | $0.53534243$ | $(0.06315075,-0.20452047)$ | $0.0585963$ | $0.672751$ |
| 2 | $1$ | $(0.00304478,-0.00180173)$ | $4.03457\times10^{-5}$ | $0.0246355$ |
| 3 | $1$ | $(1.3673,-4.6312)\times10^{-6}$ | $2.8926\times10^{-11}$ | $1.4333\times10^{-5}$ |

第三步就通过了 $10^{-3}$ 的检查，比纯牛顿法少走一步。不过找步长也要计算，换个目标也未必能少走。

### 上坡方向的修正

如果起步就向上，缩短步长还能补救吗？试试 $f(x)=x^4/4-x^2/2$，从 $x=1/2$ 出发：

$$
f'(1/2)=1/8-1/2=-3/8,\qquad f''(1/2)=3/4-1=-1/4.
$$

牛顿方向 $d=-f'/f''=-3/2$，起步斜率 $f'd=9/16>0$。整步倒是碰巧到达 $-1$，函数值从 $-7/64$ 降到 $-1/4$。但这不能作为回溯的依据：所有足够小的正步长都使函数值上升，而且实际平均斜率趋于 $9/16$，比 Armijo 允许的 $c_1\times9/16$ 大。

这时可以直接改走负梯度 $3/8$，起步斜率就是 $-9/64$。也可以把 $G_k$ 改成 $G_k+\lambda I$，其中 $\lambda$ 读作 lambda，取足够大的正数。这会给任意方向的二次型增加 $\lambda\lVert\mathbf d\rVert^2$，直到所有方向都向上弯。这样也能处理奇异矩阵。改的是选择方向用的局部模型，线搜索时仍然评价原来的函数，没有给原目标加惩罚。

### 曲率有统一上下界时的收敛性

在什么条件下，我们不必先猜到最低点附近的位置？假设 $f$ 在整个空间二阶连续可微，任意位置的 Hessian $G$ 都满足

$$
m\lVert\mathbf z\rVert^2\le \mathbf z^{\mathsf T}G\mathbf z
\le M\lVert\mathbf z\rVert^2,\qquad 0<m\le M<\infty.
$$

这里 $m,M$ 固定，$\mathbf z$ 任取。换成特征值的说法，就是每处 Hessian 的所有特征值都在 $[m,M]$ 内。因为对称矩阵能选一组互相垂直的单位坐标轴，在这组轴上二次型就是各坐标平方分别乘相应特征值再相加。比如图中那个碗可以取 $m=1,M=4$。

下界保证沿任意直线斜率都持续增加，函数值至少像开口向上的抛物线一样增长。具体说，从任意一点出发走 $\mathbf s$，实际值比切线预测多出的量介于 $m\lVert\mathbf s\rVert^2/2$ 和 $M\lVert\mathbf s\rVert^2/2$ 之间。这和前面三角形面积的算法一样：走到比例 $t$ 时，斜率的增量夹在 $tm\lVert\mathbf s\rVert^2$ 和 $tM\lVert\mathbf s\rVert^2$ 之间。

因此距离足够远时，二次项一定压过一次项，函数值比起点高。只需在一个包含边界的有限大球里找最低点，连续函数在这样的集合上能取到最小值。又因为从驻点往任何方向走都严格升高，最低点只能有一个。

现在从任意非驻点解牛顿方程。为看清回溯会不会把步长压得越来越小，记 $D=-\mathbf g_k^{\mathsf T}\mathbf d_k$，它是起步时每单位步长预计能降的量。由牛顿方程，

$$
D=\mathbf d_k^{\mathsf T}G_k\mathbf d_k\ge m\lVert\mathbf d_k\rVert^2,\qquad
D=\mathbf g_k^{\mathsf T}G_k^{-1}\mathbf g_k\ge\lVert\mathbf g_k\rVert^2/M.
$$

第二个不等式用了逆矩阵沿同一组轴乘的是原特征值的倒数，最小也有 $1/M$。第一个不等式控制步长，第二个控制每步下降量。

把位移 $\alpha\mathbf d_k$ 放进函数值的上界：

$$
\phi(\alpha)\le\phi(0)-\alpha D+\tfrac12M\alpha^2\lVert\mathbf d_k\rVert^2
\le\phi(0)-\alpha D\left(1-\frac{M\alpha}{2m}\right).
$$

只要括号里不小于 $c_1$，Armijo 条件就满足。因此 $0<\alpha\le 2m(1-c_1)/M$ 一定通过。从 $1$ 开始每次减半，最迟在第一次落入这个范围时就停，所以接受的步长至少是 $\min\{1,m(1-c_1)/M\}$。这个正下界与轮数无关。

于是每轮至少下降 $c_1\alpha_kD$，也就至少下降某个固定正数乘 $\lVert\mathbf g_k\rVert^2$。若有无穷多轮梯度长度都超过某个正数，函数值就会降到任何下界以下，矛盾。所以梯度趋于零。沿最优点指向当前位置的单位方向看，斜率从零起，每走一单位至少增长 $m$，故 $\lVert\mathbf g_k\rVert\ge m\lVert\mathbf x_k-\mathbf x^\star\rVert$，位置也趋于最优点。

这里的**全局收敛**是从任意起点到唯一全局最优点。一般非凸问题里，这个词有时仅指从任意起点逼近驻点，两者不能混用。由于 $\lVert\mathbf d_k\rVert\le\lVert\mathbf g_k\rVert/m$，牛顿步也趋于零。若解附近还满足前面的 Hessian Lipschitz 条件，单位步时二次模型预计下降 $D-D/2=D/2$，漏掉的量至多是步子长度的三次方乘常数。由于 $D\ge m\lVert\mathbf d_k\rVert^2$，步子越小，误差占 $D$ 的比例越接近零。于是 $c_1<1/2$ 时最终会接受单位步，恢复局部二阶收敛。

## 拟牛顿法

### 位移、梯度差与拟牛顿方程

阻尼改变了步长，计算 Hessian 和解方程的工作却一次没少。若有 $n$ 个参数，一张大多数位置都非零的**密集矩阵**需要存 $n^2$ 个数。用常规消元法解方程，消去一个变量要改动剩下的整片表格，做下去运算量是 $O(n^3)$。这里 $O$ 表示随维度增长的数量级上界，不是实际的运行秒数，计算各阶导数的时间还要另算。

能不能只算梯度，也知道一点斜率变化的快慢？比如刚才图里的纵坐标从 $1$ 变到 $-0.6$，纵向偏导数从 $4$ 变到 $-2.4$。若已知它只依赖纵坐标且变化率恒定，就能从两次读数算出变化率 $(-2.4-4)/(-0.6-1)=4$。即使事先不知道这个关系，走过的一步仍然提供了一对数据：

$$
\mathbf s_k=\mathbf x_{k+1}-\mathbf x_k,\qquad
\mathbf y_k=\mathbf g_{k+1}-\mathbf g_k.
$$

前者是位移，后者是梯度差。若 $\mathbf g=A\mathbf x+\mathbf b$，两处相减，常数消去，恰有 $\mathbf y_k=A\mathbf s_k$。一般函数中，站在新点回看旧点，位移是 $-\mathbf s_k$，所以

$$
\mathbf g_k\approx\mathbf g_{k+1}-G_{k+1}\mathbf s_k,\qquad
G_{k+1}\mathbf s_k\approx\mathbf y_k.
$$

**拟牛顿法**不直接算真实的 Hessian，而是设法修改手中的矩阵，至少让它能准确复现刚才这一对数据。若用 $B$ 近似 Hessian，它要把位移变成梯度差；若用 $H$ 近似 Hessian 的逆，它要做反过来的事。这就是**拟牛顿方程**，也叫**割线方程**：

$$
B_{k+1}\mathbf s_k=\mathbf y_k,\qquad H_{k+1}\mathbf y_k=\mathbf s_k.
$$

两矩阵互逆时，这两式等价。通常直接保存 $H_k$，每轮梯度未达标就取 $\mathbf d_k=-H_k\mathbf g_k$，线搜索、更新点，拿到新梯度后再用两个差更新矩阵。取 $H_0=I$，第一步方向就是负梯度，若步长规则也一样，第一步落点和最速下降完全相同。只要 $H_k\succ0$，非零梯度处就有 $\mathbf g_k^{\mathsf T}\mathbf d_k=-\mathbf g_k^{\mathsf T}H_k\mathbf g_k<0$。

只知道一对数据，能把矩阵反推出来吗？假如 $H(1,0)^{\mathsf T}=(2,1)^{\mathsf T}$，乘积只取出了第一列。即使要求对称，也只能写出

$$
H=\begin{pmatrix}2&1\\1&?\end{pmatrix}.
$$

右下角还没定。一般对称矩阵有 $n+(n-1)+\cdots+1=n(n+1)/2$ 个独立位置，一对数据只给 $n$ 条方程，$n>1$ 时不够。因此有好几种改法，区别就在于还希望保留哪些性质。

### 对称秩一校正

只看一轮，把 $\mathbf s_k,\mathbf y_k$ 简写成 $\mathbf s,\mathbf y$。先看旧矩阵答错了多少：$\mathbf r=\mathbf s-H_k\mathbf y$。我们想加一张对称的表，让它乘 $\mathbf y$ 后正好给出 $\mathbf r$。

把一列和一行相乘得到的表叫作**外积**。例如

$$
\begin{pmatrix}2\\1\end{pmatrix}\begin{pmatrix}3&4\end{pmatrix}
=\begin{pmatrix}6&8\\3&4\end{pmatrix}.
$$

这张表乘任意一列 $(p,q)^{\mathsf T}$，结果都是 $(3p+4q)(2,1)^{\mathsf T}$。所有输出都在同一条直线上。矩阵输出能张成的空间维数叫作**秩**，所以外积 $\mathbf u\mathbf v^{\mathsf T}$ 的秩至多为 $1$，两项相加至多为 $2$。说「秩一校正」「秩二校正」，指的是改变量，不是改完的矩阵。

要让输出沿着 $\mathbf r$，又要对称，不妨试 $\gamma\mathbf r\mathbf r^{\mathsf T}$，$\gamma$ 读作 gamma。乘上 $\mathbf y$ 后得到 $\gamma(\mathbf r^{\mathsf T}\mathbf y)\mathbf r$。若 $\mathbf r=\mathbf0$，原先就答对了；否则要让前面的倍数等于 $1$。在 $\mathbf r^{\mathsf T}\mathbf y\ne0$ 时，得到**对称秩一校正**（SR1）：

$$
H_{k+1}=H_k+\frac{\mathbf r\mathbf r^{\mathsf T}}{\mathbf r^{\mathsf T}\mathbf y},\qquad
\mathbf r=\mathbf s-H_k\mathbf y.
$$

若 $H_k=I$，$\mathbf y=(1,0)^{\mathsf T}$，$\mathbf s=(1,1)^{\mathsf T}$，差额 $(0,1)^{\mathsf T}$ 与输入正交，这种对称秩一改法就无解。因为任何非零改动 $\gamma\mathbf u\mathbf u^{\mathsf T}$ 要输出这份差额，$\mathbf u$ 必须沿它，却又会把输入乘成零。分母即使不为零，太接近零也会放大误差。

只把 $\mathbf s$ 换成 $(1/2,1)^{\mathsf T}$ 呢？此时 $\mathbf r=(-1/2,1)^{\mathsf T}$，分母为 $-1/2$，新矩阵右下角变成 $1+1/(-1/2)=-1$。沿竖直方向的二次型已经为负。即使 $\mathbf s^{\mathsf T}\mathbf y=1/2>0$，SR1 也不保证保持正定。

### DFP 校正与曲率条件

如果想保住正定，先看拟牛顿方程对数据本身有什么要求。若 $H_{k+1}\succ0$ 且 $\mathbf y\ne\mathbf0$，就必须有

$$
a=\mathbf s^{\mathsf T}\mathbf y=\mathbf y^{\mathsf T}H_{k+1}\mathbf y>0.
$$

这叫作**曲率条件**。在正定二次函数上，非零位移自动满足 $a=\mathbf s^{\mathsf T}A\mathbf s>0$。一般函数上，沿下降方向走正步长 $\alpha$，由于 $\mathbf s=\alpha\mathbf d_k$，两端梯度和方向的数量积就是两端的斜率，所以 Wolfe 条件给出

$$
a=\alpha\bigl(\phi'(\alpha)-\phi'(0)\bigr)
\ge\alpha(c_2-1)\phi'(0)>0.
$$

只检查 Armijo 不够。比如沿 $\phi(\alpha)=-\alpha$ 走，下降量全部兑现，斜率却一点没变，$a=0$。实践中可以选带曲率检查的线搜索，也可以跳过或修改不合适的校正。

现在假设 $H_k\succ0$ 且 $a>0$。既然一项改动难以兼顾，不妨分成两项。记旧答案 $\mathbf v=H_k\mathbf y$，则 $b=\mathbf y^{\mathsf T}H_k\mathbf y=\mathbf v^{\mathsf T}\mathbf y>0$。我们想先抹掉旧答案，再填入新答案。让两张对称的表分别乘 $\mathbf y$ 试试：

$$
\frac{\mathbf v\mathbf v^{\mathsf T}}b\mathbf y=\mathbf v,\qquad
\frac{\mathbf s\mathbf s^{\mathsf T}}a\mathbf y=\mathbf s.
$$

从原矩阵减去第一张，加上第二张，就是 **DFP 校正**（Davidon–Fletcher–Powell）：

$$
H_{k+1}^{\mathrm{DFP}}=H_k-\frac{H_k\mathbf y\mathbf y^{\mathsf T}H_k}{\mathbf y^{\mathsf T}H_k\mathbf y}
+\frac{\mathbf s\mathbf s^{\mathsf T}}{\mathbf s^{\mathsf T}\mathbf y}.
$$

减掉一项，会不会又把某个方向的二次型减成负数？任取非零 $\mathbf z$，只算前两项，试着配成平方。取 $t=(\mathbf z^{\mathsf T}H_k\mathbf y)/b$，则

$$
\mathbf z^{\mathsf T}H_k\mathbf z-
\frac{(\mathbf z^{\mathsf T}H_k\mathbf y)^2}{b}
=(\mathbf z-t\mathbf y)^{\mathsf T}H_k(\mathbf z-t\mathbf y)\ge0.
$$

这就是用 $H_k$ 加权的柯西–施瓦茨不等式。只有 $\mathbf z=t\mathbf y$ 时才取零，这时 $t\ne0$，最后一项贡献 $(\mathbf s^{\mathsf T}\mathbf z)^2/a=t^2a>0$。其余方向上前两项已经为正，最后一项又非负，所以新矩阵仍正定。

### BFGS 校正与逆矩阵更新

刚才在 $H$ 上把梯度差变回位移。要是直接在 $B$ 上把位移变成梯度差呢？仍然先消去旧答案 $B_k\mathbf s$，再加上 $\mathbf y$。设 $B_k=H_k^{-1}\succ0$，$a>0$，非零位移使 $\mathbf s^{\mathsf T}B_k\mathbf s>0$。交换输入输出，就得到 **BFGS 校正**（Broyden–Fletcher–Goldfarb–Shanno）：

$$
B_{k+1}^{\mathrm{BFGS}}=B_k-
\frac{B_k\mathbf s\mathbf s^{\mathsf T}B_k}{\mathbf s^{\mathsf T}B_k\mathbf s}
+\frac{\mathbf y\mathbf y^{\mathsf T}}a.
$$

若每轮再求一次逆，岂不又要解方程？我们想直接写出它的逆 $H_{k+1}$。还是要让 $H_{k+1}\mathbf y=\mathbf s$。最后一项用 $\mathbf s\mathbf s^{\mathsf T}/a$ 就能给出所需输出，余下部分只要把 $\mathbf y$ 变成零。注意 $\mathbf y\mathbf s^{\mathsf T}\mathbf y/a=\mathbf y$，所以可以在 $H_k$ 右边乘 $I-\mathbf y\mathbf s^{\mathsf T}/a$。为保持对称，左边再乘它的转置。记

$$
P=I-\frac{\mathbf s\mathbf y^{\mathsf T}}a,\qquad
H_{k+1}^{\mathrm{BFGS}}=P H_kP^{\mathsf T}+\frac{\mathbf s\mathbf s^{\mathsf T}}a.
$$

满足割线方程的矩阵有很多，得验证这一个真能撤销刚才的 $B_{k+1}$。以下省去 BFGS 上标。利用 $B_{k+1}\mathbf s=\mathbf y$，乘开第一对因子，恰好减掉 $B_{k+1}$ 里的加项：

$$
B_{k+1}P=B_{k+1}-\frac{\mathbf y\mathbf y^{\mathsf T}}a
=B_k-\frac{B_k\mathbf s\mathbf s^{\mathsf T}B_k}{\mathbf s^{\mathsf T}B_k\mathbf s}.
$$

再右乘 $H_k$，由于 $B_kH_k=I$，得到 $I-B_k\mathbf s\mathbf s^{\mathsf T}/(\mathbf s^{\mathsf T}B_k\mathbf s)$。还差一个 $P^{\mathsf T}$，而 $P\mathbf s=\mathbf0$，所以 $\mathbf s^{\mathsf T}P^{\mathsf T}=\mathbf0^{\mathsf T}$，减项整个消失。最后

$$
B_{k+1}H_{k+1}=P^{\mathsf T}+\frac{\mathbf y\mathbf s^{\mathsf T}}a=I.
$$

正定也能直接看出来。对任意非零 $\mathbf z$，若 $\mathbf s^{\mathsf T}\mathbf z\ne0$，最后一项给出正数，第一项非负。若 $\mathbf s^{\mathsf T}\mathbf z=0$，则 $P^{\mathsf T}\mathbf z=\mathbf z$，第一项给出 $\mathbf z^{\mathsf T}H_k\mathbf z>0$。

这两种更新有**对偶关系**：把逆形式 DFP 里的 $(H_k,\mathbf s,\mathbf y)$ 换成 $(B_k,\mathbf y,\mathbf s)$，就得到 Hessian 形式的 BFGS。对逆形式 BFGS 做同样交换，就得到 Hessian 形式的 DFP：

$$
B_{k+1}^{\mathrm{DFP}}=
\Bigl(I-\frac{\mathbf y\mathbf s^{\mathsf T}}a\Bigr)B_k
\Bigl(I-\frac{\mathbf s\mathbf y^{\mathsf T}}a\Bigr)+\frac{\mathbf y\mathbf y^{\mathsf T}}a.
$$

### 同一对数据上的 BFGS 与 DFP

改法不同，下一步会往不同的地方走吗？用同一个二次函数比较：

$$
f(u,v)=\tfrac32u^2+\tfrac12v^2-uv-2u,\qquad
\mathbf x_0=(0,0)^{\mathsf T},\qquad H_0=I.
$$

梯度是 $(3u-v-2,v-u)^{\mathsf T}$，Hessian 为 $A=\begin{pmatrix}3&-1\\-1&1\end{pmatrix}$。二次型 $3p^2-2pq+q^2=2p^2+(p-q)^2$ 对非零方向为正。

初始梯度为 $(-2,0)^{\mathsf T}$，两种方法都取 $\mathbf d_0=(2,0)^{\mathsf T}$。沿这条线 $\phi(\alpha)=6\alpha^2-4\alpha$，令 $12\alpha-4=0$ 得 $\alpha_0=1/3$，于是 $\mathbf x_1=(2/3,0)^{\mathsf T}$，$\mathbf g_1=(0,-2/3)^{\mathsf T}$。两种方法拿到的数据完全相同：

$$
\mathbf s_0=\begin{pmatrix}2/3\\0\end{pmatrix},\qquad
\mathbf y_0=\begin{pmatrix}2\\-2/3\end{pmatrix},\qquad a=4/3.
$$

先算 BFGS。外积 $\mathbf s_0\mathbf y_0^{\mathsf T}/a$ 的第一行是 $(1,-1/3)$，第二行全为零。拿 $I$ 减去它就是 $P$。因为 $H_0=I$，只需把 $P$ 和它的转置相乘，再补上最后一项：

$$
H_1^{\mathrm{BFGS}}=
\begin{pmatrix}0&1/3\\0&1\end{pmatrix}
\begin{pmatrix}0&0\\1/3&1\end{pmatrix}+
\begin{pmatrix}1/3&0\\0&0\end{pmatrix}
=\begin{pmatrix}4/9&1/3\\1/3&1\end{pmatrix}.
$$

检查一下，乘 $\mathbf y_0$ 得到 $(8/9-2/9,2/3-2/3)^{\mathsf T}=\mathbf s_0$。可真正的逆是 $A^{-1}=\tfrac12\begin{pmatrix}1&1\\1&3\end{pmatrix}$，与 $H_1$ 不同。答对一列输入，确实还没学会整个矩阵。

再算 DFP。因为 $\mathbf y_0^{\mathsf T}\mathbf y_0=4+4/9=40/9$，用 $\mathbf y_0$ 的外积除以这个数，得到要减去的那张表：

$$
H_1^{\mathrm{DFP}}=I-
\begin{pmatrix}9/10&-3/10\\-3/10&1/10\end{pmatrix}+
\begin{pmatrix}1/3&0\\0&0\end{pmatrix}
=\begin{pmatrix}13/30&3/10\\3/10&9/10\end{pmatrix}.
$$

现在负梯度只指向上方，要算 $-H_1\mathbf g_1$，取矩阵第二列乘 $2/3$ 就行：

| 方法 | 第二支方向 $\mathbf d_1^{\mathsf T}$ | $(A\mathbf d_1)^{\mathsf T}$ |
| --- | --- | --- |
| BFGS | $(2/9,2/3)$ | $(0,4/9)$ |
| DFP | $(1/5,3/5)$ | $(0,2/5)$ |

两支箭头都向右偏了一点，而且纵向都是横向的三倍。长度不同，却在同一条射线上。对 BFGS，起步斜率是 $-4/9$，$\mathbf d_1^{\mathsf T}A\mathbf d_1=8/27$，精确步长为 $(4/9)/(8/27)=3/2$。步长大于 $1$ 并不奇怪，箭头本身就可以缩放。对 DFP，同样算得 $(2/5)/(6/25)=5/3$。两者的实际位移都是 $(1/3,1)^{\mathsf T}$，都走到 $(1,1)$，梯度为零，最小值为 $-1$。

表里还有一个巧合：$A\mathbf d_1$ 的第一个分量都是零。这意味着走第二步时，梯度的第一分量根本没变，第一步刚刚消掉的横向斜率一直保持为零。

### Broyden 族与有限内存更新

两张矩阵都把 $\mathbf y$ 变成 $\mathbf s$，取它们的平均当然也行。更一般地，给 BFGS 一个权重 $\varphi$（也读作 phi，这里是数，不是剖面函数），余下的给 DFP，就得到 **Broyden 族**：

$$
H_{k+1}^{(\varphi)}=(1-\varphi)H_{k+1}^{\mathrm{DFP}}+
\varphi H_{k+1}^{\mathrm{BFGS}}.
$$

取 $0$ 是 DFP，取 $1$ 是 BFGS。若 $H_k\succ0,a>0$，在 $0\le\varphi\le1$ 时，这样的非负加权平均叫作**凸组合**。每个非零向量对应的两个二次型值都为正，加权后仍为正。

在适当条件下，把权重放到区间外还能得到 SR1。为看出它藏在哪里，仍记 $\mathbf v=H_k\mathbf y$，$b=\mathbf y^{\mathsf T}H_k\mathbf y$。展开 $PH_kP^{\mathsf T}$，两边各取一次减项会产生 $b\mathbf s\mathbf s^{\mathsf T}/a^2$。减去 DFP 后，公共项消掉，剩下

$$
\begin{aligned}
H_{k+1}^{\mathrm{BFGS}}-H_{k+1}^{\mathrm{DFP}}
&=\frac{b\mathbf s\mathbf s^{\mathsf T}}{a^2}
-\frac{\mathbf s\mathbf v^{\mathsf T}+\mathbf v\mathbf s^{\mathsf T}}a
+\frac{\mathbf v\mathbf v^{\mathsf T}}b\\
&=b\left(\frac{\mathbf s}a-\frac{\mathbf v}b\right)
\left(\frac{\mathbf s}a-\frac{\mathbf v}b\right)^{\mathsf T}.
\end{aligned}
$$

SR1 的分母是 $(\mathbf s-\mathbf v)^{\mathsf T}\mathbf y=a-b$。若 $a,b,a-b$ 都非零，想让交叉项的系数从 $-\varphi/a$ 变成 $-1/(a-b)$，就取 $\varphi=a/(a-b)$。这时在 DFP 上加 $\varphi$ 倍的差，两个平方项系数分别是 $1/a+\varphi b/a^2$ 和 $(\varphi-1)/b$，都等于 $1/(a-b)$。合起来恰是 $H_k+(\mathbf s-\mathbf v)(\mathbf s-\mathbf v)^{\mathsf T}/(a-b)$。当 $a,b>0$ 且不相等，这个权重不在 $[0,1]$ 内，难怪正定保证不能照搬。

上面的展开还省了计算。逆形式 BFGS 虽写成三张表相乘，实际只要先算 $H_k\mathbf y$，再做几个外积和加减，不必做密集的矩阵乘矩阵。密集 DFP、BFGS 每轮更新的运算量和存储量都是 $O(n^2)$。配合合适的非精确线搜索，BFGS 往往比 DFP 稳健，用得也更广，但并非任意初值和步长都行。

若连 $n^2$ 个数也放不下，**有限内存 BFGS**（L-BFGS）只存最近若干对位移和梯度差。需要 $H_k\mathbf g_k$ 时，沿着嵌套的更新式先从最新一层往里算右侧因子，再从里往外算左侧因子并补上各层加项。每个因子乘向量都只用数量积和向量加减，不必存下整张矩阵。

对完整的拟牛顿更新，在解附近 Hessian 正定且变化足够平缓、初值与矩阵近似合适、步长最终接受单位步等条件下，可以达到**超线性收敛**，即相邻位置误差之比趋于零。这并没有要求新误差能被旧误差的平方乘常数控制。刚才两维问题只走两步就精确到达，还有一个更特殊的原因：第二步没有破坏第一步已经达到的最优性。

## 共轭方向法

### 普通正交与共轭

刚才第一步走完，梯度是 $(0,-2/3)^{\mathsf T}$。假如不改矩阵，直接沿负梯度竖直向上，横坐标明明没动，为什么还会破坏横向的最优性？

看横向偏导数 $3u-v-2$。从 $(2/3,0)$ 只增加 $v$，它立刻变成负数。若想保持它为零，横向也得动，恰好要让 $3p-q=0$。这解释了为什么 BFGS 和 DFP 的两支箭头都选了 $q=3p$。

用矩阵再看一次。对正定二次函数，每走一步，梯度的变化精确等于 $\alpha_k A\mathbf d_k$。所以沿旧方向 $\mathbf d_i$ 的斜率变成

$$
\mathbf d_i^{\mathsf T}\mathbf g_{k+1}=
\mathbf d_i^{\mathsf T}\mathbf g_k+\alpha_k\mathbf d_i^{\mathsf T}A\mathbf d_k.
$$

第一项好不容易通过线搜索变成了零，要让它继续为零，非零步长下就得让 $\mathbf d_i^{\mathsf T}A\mathbf d_k=0$。两个非零向量满足这个等式，称它们**关于 $A$ 共轭**，也叫 **$A$-正交**。刚才若直接沿负梯度走，$A(-\mathbf g_1)=(-2/3,2/3)^{\mathsf T}$，和 $\mathbf d_0=(2,0)^{\mathsf T}$ 做数量积得到 $-4/3$；而表中两个 $A\mathbf d_1$ 与 $\mathbf d_0$ 的数量积都为零。

只有在 $A=I$ 等特殊情形下才可以把普通正交直接当作共轭。例如让 $A$ 的对角线为 $1,4$，其余为零。取 $\mathbf p=(2,1)^{\mathsf T}$ 和 $\mathbf q=(2,-1)^{\mathsf T}$，普通数量积是 $3$，带上 $A$ 却是 $4-4=0$。反过来，$\mathbf p$ 与 $(1,-2)^{\mathsf T}$ 普通正交，带上 $A$ 却得到 $2-8=-6$。

换个碗，看这两种选择走完以后差多远。取

$$
A=\begin{pmatrix}2&1\\1&2\end{pmatrix},\qquad f(\mathbf x)=\tfrac12\mathbf x^{\mathsf T}A\mathbf x,\qquad
\mathbf x_0=(2,-1)^{\mathsf T}.
$$

初始梯度是 $(3,0)^{\mathsf T}$，沿 $\mathbf d_0=(-1,0)^{\mathsf T}$ 精确搜索，起步斜率为 $-3$，二阶导数为 $2$，所以走 $3/2$，到 $(1/2,-1)$，新梯度为 $(0,-3/2)^{\mathsf T}$。

接下来如果只要求普通正交，就沿 $(0,1)^{\mathsf T}$ 走。步长为 $(3/2)/2=3/4$，到达 $(1/2,-1/4)$，梯度为 $(3/4,0)^{\mathsf T}$。纵向问题解决了，横向问题又回来了。

若仍让纵向分量取 $1$，横向分量改成 $p$，要使 $A(p,1)^{\mathsf T}$ 的第一分量为零，只需 $2p+1=0$。于是取 $\mathbf d_1=(-1/2,1)^{\mathsf T}$，$A\mathbf d_1=(0,3/2)^{\mathsf T}$，步长为 $(3/2)/(3/2)=1$。这次到达原点，梯度两个分量同时为零。

### 共轭方向的线性无关性

平面上若选了两支不平行的箭头，给它们各乘一个合适的实数再相加，就能拼出任意位移，而且拼法唯一。推广到 $n$ 维，一组向量若只有把系数全取零才能拼出零向量，就叫作**线性无关**。这意味着没有哪一支可以用其余箭头拼出来。$n$ 维中有 $n$ 支这样的箭头，就构成一组**基**，能唯一地表示任何向量。

所以即使不知道最优点 $\mathbf x^\star$ 在哪儿，也知道它一定能写成

$$
\mathbf x^\star=\mathbf x_0+\sum_{i=0}^{n-1}\alpha_i\mathbf d_i.
$$

普通的基只保证有这样一组系数，并不保证在第一条线上搜到的就是最终需要的 $\alpha_0$。两两共轭的箭头则有希望把这些系数一个一个定下来，因为后面的搜索不再改变前面方向的斜率。

先确认这样的箭头没有重复占用同一组方向。若非零向量 $\mathbf p_1,\ldots,\mathbf p_m$ 两两共轭，设 $\mathbf z=\sum_{i=1}^m t_i\mathbf p_i=\mathbf0$，把这个和放进二次型的两边。不同下标的交叉项都为零，只剩

$$
0=\mathbf z^{\mathsf T}A\mathbf z=\sum_{i=1}^m t_i^2\mathbf p_i^{\mathsf T}A\mathbf p_i.
$$

由于 $A\succ0$，每个平方前的系数都严格为正。要使和为零，所有 $t_i$ 只能都是零，线性无关就证出来了。

### 扩展子空间定理与有限步终止

**共轭方向法**从一个起点出发，每轮选一支和此前所有方向都共轭的非零箭头，沿它精确搜索，再更新位置和梯度。若箭头事先选好了，它未必指向下坡。可以沿整条直线搜索，允许系数为负；也可以先看起步斜率，若为正就把箭头反过来，再沿射线搜索。斜率已经是零时，这个方向的最优系数就是零。

刚搜完的方向上，斜率因精确搜索变成零。以前搜过的方向上，斜率又因共轭性保持为零。所以第 $k$ 轮之后，

$$
\mathbf g_{k+1}^{\mathsf T}\mathbf d_i=0\qquad(0\le i\le k).
$$

不光这几支箭头管用。把它们各乘任意实数再相加，得到的任何位移 $\mathbf z$ 也满足 $\mathbf g_{k+1}^{\mathsf T}\mathbf z=0$。从新点走这样一段非零位移，目标值的变化正好是

$$
f(\mathbf x_{k+1}+\mathbf z)-f(\mathbf x_{k+1})
=\mathbf g_{k+1}^{\mathsf T}\mathbf z+\tfrac12\mathbf z^{\mathsf T}A\mathbf z
=\tfrac12\mathbf z^{\mathsf T}A\mathbf z>0.
$$

这几支箭头能拼成的全部位移构成一个**子空间**。从 $\mathbf x_0$ 出发加上这些位移，得到的点集是

$$
\left\{\mathbf x_0+\sum_{i=0}^k t_i\mathbf d_i:\ t_0,\ldots,t_k\in\mathbb R\right\}.
$$

其中任一点与 $\mathbf x_{k+1}$ 的差仍能用同一组箭头拼出。因此 $\mathbf x_{k+1}$ 是这整个集合里的唯一最低点。每加入一个新方向，能到达的范围就扩大一维，而我们只做了一次一维搜索，就找到了扩大后整个范围的最低点。这就是**扩展子空间定理**。

用到 $n$ 支箭头时，它们构成整个空间的一组基，范围已经不能再扩大。所以在正定二次目标、精确线搜索、没有舍入误差的**精确算术**下，至多 $n$ 步就到达最优点。若第一步梯度已为零，就不必凑齐另外 $n-1$ 支箭头。实际计算通常在梯度长度达到容许误差时就停，那不等于数学上的精确到达。

### DFP 与 BFGS 的有限步性质

现在能解释为什么用 DFP 或 BFGS 也能保住旧方向上的最优性。仍假定正定二次目标、精确算术和精确线搜索，并取 $H_0\succ0$。每次尚未到达解时，方向是下降方向，步长为正。第一轮校正后，矩阵记住了 $H_1\mathbf y_0=\mathbf s_0$。

假设第 $k$ 轮开始时，之前各步的关系 $H_k\mathbf y_i=\mathbf s_i$ 都还在，旧方向两两共轭，梯度与它们都正交。由于 $\mathbf y_i=A\mathbf s_i$，$\mathbf s_i=\alpha_i\mathbf d_i$，约去正步长得到 $H_k A\mathbf d_i=\mathbf d_i$。这时新方向 $\mathbf d_k=-H_k\mathbf g_k$ 自动满足

$$
\mathbf d_i^{\mathsf T}A\mathbf d_k
=-(H_k A\mathbf d_i)^{\mathsf T}\mathbf g_k
=-\mathbf d_i^{\mathsf T}\mathbf g_k=0.
$$

第一步等号把因子挪到了数量积另一边，利用了 $A,H_k$ 都对称。新方向既然和旧方向共轭，走完后就保住了旧斜率为零的性质。

还得确认改完矩阵不会忘掉旧方程。记新位移和梯度差为 $\mathbf s,\mathbf y$，共轭性给出 $\mathbf s^{\mathsf T}\mathbf y_i=\mathbf y^{\mathsf T}\mathbf s_i=0$。对 DFP，两个改动乘 $\mathbf y_i$ 时，一个含 $\mathbf s^{\mathsf T}\mathbf y_i$，另一个含 $\mathbf y^{\mathsf T}H_k\mathbf y_i=\mathbf y^{\mathsf T}\mathbf s_i$，都为零。对 BFGS，$P^{\mathsf T}\mathbf y_i=\mathbf y_i$，再乘 $H_k$ 得到 $\mathbf s_i$，左侧的 $P$ 也不改变它，最后的加项乘 $\mathbf y_i$ 仍为零。

于是旧方程全保留，又多记住一条新方程。这样一轮接一轮，两种更新都产生共轭方向，因此也都至多 $n$ 步到达。这里每轮要用一张矩阵才能选出下一支箭头。能不能干脆只改箭头？

## 共轭梯度法

### 负梯度的方向修正

再看刚才两种拟牛顿法走过的第一步。手里有 $\mathbf d_0=(2,0)^{\mathsf T}$，新负梯度是 $(0,2/3)^{\mathsf T}$。我们知道第二步向上走的同时还要向右挪，正好可以从旧方向借一点。把借来的比例记为 $\beta$，读作 beta：

$$
\mathbf d_1=-\mathbf g_1+\beta\mathbf d_0=(2\beta,2/3)^{\mathsf T}.
$$

要保住横向斜率，需 $3\times2\beta-2/3=0$，于是 $\beta=1/9$。这就给出了和 BFGS 相同的 $(2/9,2/3)^{\mathsf T}$，却没有计算 $H_1$。

这就是**共轭梯度法**（Conjugate Gradient，CG）的想法。第一步取 $\mathbf d_0=-\mathbf g_0$。第二步把 $\mathbf d_1=-\mathbf g_1+\beta\mathbf d_0$ 代入 $\mathbf d_0^{\mathsf T}A\mathbf d_1=0$。因 $A$ 正定、旧方向非零，可以解出

$$
\beta=\frac{\mathbf d_0^{\mathsf T}A\mathbf g_1}{\mathbf d_0^{\mathsf T}A\mathbf d_0}.
$$

走到第 $k$ 轮，照这个办法，似乎每个旧方向都要借一点：

$$
\mathbf d_k=-\mathbf g_k+\sum_{i=0}^{k-1}\beta_{k,i}\mathbf d_i.
$$

怎么单独确定其中一个系数？把两边左乘 $\mathbf d_i^{\mathsf T}A$。左边希望是零，右边求和中除了第 $i$ 项之外，全因旧方向两两共轭而消失。因此

$$
\beta_{k,i}=\frac{\mathbf d_i^{\mathsf T}A\mathbf g_k}{\mathbf d_i^{\mathsf T}A\mathbf d_i}.
$$

另一方面，精确搜索和共轭性保证 $\mathbf g_k$ 与所有旧方向普通正交。拿它和新方向做数量积，所有借来的部分都没有贡献，得到 $\mathbf g_k^{\mathsf T}\mathbf d_k=-\lVert\mathbf g_k\rVert^2$。只要梯度还不为零，新方向就非零，而且朝下。

### 最近一步的递推与 FR、PRP 系数

假如每轮都要保留所有旧方向，算到后面，存储量又快赶上一张大矩阵了。好在上面的和里只有最后一项可能不为零。

先看梯度之间的关系。把方向构造式移项，$\mathbf g_i$ 可以用 $\mathbf d_0,\ldots,\mathbf d_i$ 拼出来。比如 $\mathbf g_0=-\mathbf d_0$，$\mathbf g_1=\beta_{1,0}\mathbf d_0-\mathbf d_1$。后来的 $\mathbf g_k$ 和所有这些旧方向垂直，自然也和它们拼出的每个旧梯度垂直，即

$$
\mathbf g_k^{\mathsf T}\mathbf g_i=0\qquad(i<k).
$$

再看修正系数的分子。二次函数上有 $\mathbf g_{i+1}-\mathbf g_i=\alpha_i A\mathbf d_i$。利用 $A$ 对称，且此前下降步的 $\alpha_i>0$，可写成

$$
\mathbf d_i^{\mathsf T}A\mathbf g_k
=(A\mathbf d_i)^{\mathsf T}\mathbf g_k
=\frac{(\mathbf g_{i+1}-\mathbf g_i)^{\mathsf T}\mathbf g_k}{\alpha_i}.
$$

只要 $i\le k-2$，括号里两个都是旧梯度，和新梯度相乘都给零。唯独 $i=k-1$ 时，括号里出现了 $\mathbf g_k$ 自己。于是只需要保留上一步方向：

$$
\mathbf d_k=-\mathbf g_k+\beta_{k-1}\mathbf d_{k-1}.
$$

把最后一个系数的分子分母同时乘 $\alpha_{k-1}$。分子变成梯度差与新梯度的数量积；分母由精确步长公式变成 $-\mathbf g_{k-1}^{\mathsf T}\mathbf d_{k-1}=\lVert\mathbf g_{k-1}\rVert^2$。保留梯度差，或再用一次梯度正交，就得到两种常用写法：

$$
\begin{aligned}
\beta_{k-1}^{\mathrm{PRP}}&=\frac{\mathbf g_k^{\mathsf T}(\mathbf g_k-\mathbf g_{k-1})}{\lVert\mathbf g_{k-1}\rVert^2}
&&\text{（Polak–Ribière–Polyak）},\\
\beta_{k-1}^{\mathrm{FR}}&=\frac{\lVert\mathbf g_k\rVert^2}{\lVert\mathbf g_{k-1}\rVert^2}
&&\text{（Fletcher–Reeves）}.
\end{aligned}
$$

两式相同，用到的是正定二次函数、精确线搜索和精确算术下的**梯度普通正交**。而让过去的最优性保留下来的，是**搜索方向关于 $A$ 共轭**。

### 线性共轭梯度法与方程残差

用这个递推实际走一遍。仍取 $f(u,v)=3u^2/2+v^2/2-uv-2u$，从原点沿 $\mathbf d_0=(2,0)^{\mathsf T}$ 走 $1/3$，到 $(2/3,0)$。用 FR 算上一轮究竟该借多少：

$$
\beta_0=\frac{4/9}{4}=\tfrac19,\qquad
\mathbf d_1=\begin{pmatrix}0\\2/3\end{pmatrix}+
\tfrac19\begin{pmatrix}2\\0\end{pmatrix}
=\begin{pmatrix}2/9\\2/3\end{pmatrix}.
$$

求下一步时，先算 $A\mathbf d_1=(0,4/9)^{\mathsf T}$。它与 $\mathbf d_0$ 的数量积为零，确实保住了横向斜率。与 $\mathbf d_1$ 的数量积为 $8/27$，因此步长为 $(4/9)/(8/27)=3/2$。位置到达 $(1,1)$，新梯度为 $(0,-2/3)^{\mathsf T}+(3/2)(0,4/9)^{\mathsf T}=\mathbf0$，最小值为 $-1$。和 BFGS 两步都一样，这里却只用上一支方向和梯度算出了修正量。

一般地，每轮先检查梯度是否达标，否则初次用负梯度，之后用上面的递推。步长和梯度更新可以共用同一份 $A\mathbf d_k$：

$$
\alpha_k=\frac{\lVert\mathbf g_k\rVert^2}{\mathbf d_k^{\mathsf T}A\mathbf d_k},\qquad
\mathbf x_{k+1}=\mathbf x_k+\alpha_k\mathbf d_k,\qquad
\mathbf g_{k+1}=\mathbf g_k+\alpha_k A\mathbf d_k.
$$

这叫作**线性共轭梯度法**，因为最小化正定二次函数等价于解线性方程 $A\mathbf x=-\mathbf b$。把右端减去当前左端，得到方程还差多少才成立，叫作**残差**。这里恰好是 $-\mathbf b-A\mathbf x_k=-\mathbf g_k$。

每轮只需算一次 $A\mathbf d_k$。若 $A$ 密集，这一步需要 $O(n^2)$ 次运算，保存矩阵也要 $O(n^2)$ 空间。若大部分元素为零，即矩阵**稀疏**，乘法时只需处理非零项。若有办法直接算出 $A$ 对向量的作用，甚至不用把 $A$ 整张存下来。实际舍入会让本该为零的数量积略微偏离零，共轭性会逐渐丢失，所以常按残差或梯度长度停止，不能硬等第 $n$ 步精确归零。

### 非线性共轭梯度法与重启

如果 Hessian 随位置变化，找不到同一张 $A$ 让每步梯度差都等于 $\alpha_k A\mathbf d_k$，还能用刚才的递推吗？FR 和 PRP 的最终式子都只用梯度，完全可以照算，配合线搜索，这就是**非线性共轭梯度法**。方向更新本身只做几次向量运算，运算和额外存储都是 $O(n)$，但重新求梯度和线搜索的工作另算。

递推可以沿用，先前消掉的那一项却未必还是零。甚至仍用二次函数，仅仅不做精确线搜索，两种系数都可能不同。比如 $f(x)=x^2/2$，从 $2$ 沿 $-2$ 只走半步，到 $1$。新旧梯度是 $1$ 和 $2$，乘积不为零，因而

$$
\beta_0^{\mathrm{FR}}=\frac{1^2}{2^2}=\tfrac14,\qquad
\beta_0^{\mathrm{PRP}}=\frac{1(1-2)}{2^2}=-\tfrac14.
$$

一个想继续借用旧方向，一个想减掉一部分。PRP 直接考虑梯度差，在许多问题上表现不错，但这里已经没有一个严格共轭的系数让两者去比谁算得更准。算出来的新方向甚至可能上坡。

例如仍从 $2$ 出发，这次沿 $-2$ 走 $3/4$，到 $1/2$。PRP 给出 $\beta_0=(1/2)(1/2-2)/4=-3/16$，方向为 $-1/2+3/8=-1/8$，还在下坡。若想避免负系数把旧方向反过来用，可以取 **PRP+**：$\max(0,\beta^{\mathrm{PRP}})$。此时修正量为零，方向就回到当前负梯度 $-1/2$。这种从当前位置重新用负梯度起步的做法叫作**重启**。

只截掉负系数仍不够。把同一个例子的第一步改成 $3/2$，从 $2$ 越过原点到 $-1$。PRP 系数为 $(-1)(-1-2)/4=3/4$，虽然为正，新方向却是 $1+(3/4)(-2)=-1/2$。现在已经在原点左边，再往左恰好上坡。检查 $\mathbf g_k^{\mathsf T}\mathbf d_k<0$ 就能发现问题：这里乘积为 $1/2$，应重启，改用 $+1$ 向右走。也可以定期重启，避免旧方向的误差一直累积。

FR 有一种常见的下降保证：从负梯度开始，配合强 Wolfe 线搜索并取 $c_2<1/2$。要看这个限制从哪里来，把每轮起步斜率与负梯度的起步斜率相比，记 $R_k=-\mathbf g_k^{\mathsf T}\mathbf d_k/\lVert\mathbf g_k\rVert^2$，只讨论梯度非零的轮次。第一轮 $R_0=1$。代入 FR 系数，当前梯度长度的平方正好约掉：

$$
R_k=1-\frac{\mathbf g_k^{\mathsf T}\mathbf d_{k-1}}{\lVert\mathbf g_{k-1}\rVert^2}.
$$

分子是上一轮的终点斜率。强 Wolfe 条件把它的绝对值限制在上一轮起步斜率绝对值的 $c_2$ 倍以内。因此若 $0<R_{k-1}\le1/(1-c_2)$，就有

$$
0<\frac{1-2c_2}{1-c_2}\le R_k\le 1+\frac{c_2}{1-c_2}=\frac1{1-c_2}.
$$

第一轮满足这个范围，以后每轮就都满足。$R_k>0$ 说明起步斜率始终为负。至于这些下降步能不能把梯度带到零附近，还需要目标有下界、梯度变化足够平缓等条件。仅仅保住下坡方向，不能让一般函数也在 $n$ 步内到达最低点，或保证它按某个固定比例收敛。
