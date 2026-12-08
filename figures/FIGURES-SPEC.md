# 画图规范

## 工作方式

你负责 `figures/parts/` 下的若干 `.tex` 文件。每个文件**恰好一个** `tikzpicture`，产出笔记的一幅插图。

每个 parts 文件的格式（第一行 `%out` 标记必不可少，它决定导出位置）：

```tex
%out 01-matrix-basics/<图片名>
\begin{tikzpicture}
...
\end{tikzpicture}
```

**绝对不要**写 `\documentclass`、`\usetikzlibrary`、`\tikzset`（导言级）、`\begin{document}`——这些都由共享导言 `figures/preamble.tex` 提供。导言里已经定义好的样式：

- 通用：`box`（矩形结点）、`selected node`（强调结点）、`arr`（ink 色带箭头连线）、`note`（小号灰蓝注解文字）
- 矩阵：`mat`（带方括号的数字矩阵，用 `\matrix (A) [mat] at (x,y) {2&3\\1&4\\};`）、`matname`（矩阵下方的说明文字）、`hlt`（accent 色圆角高亮框，配合 `fit` 使用）
- 坐标与向量：`axis`（细坐标轴）、`gridlines`（浅灰网格）、`vec`（ink 色向量箭头）、`imgvec`（accent 色向量箭头，表示「像」）
- 图形：`ghost`（muted 虚线，用来画原像）、`shape`（ink 细实线）、`imgshape`（accent 实线加淡青填充，用来画像）、`paneltitle`（面板标题）
- 颜色：`ink`、`muted`、`accent`；也可用 `teal!12`、`blue!4`、`gray!25` 等标准混合色

**你的专属样式**：在每个文件里、`\begin{tikzpicture}` 之后用 `\tikzset` 局部定义即可（各文件互不影响）。

### 两个必须知道的坑

1. 导言开启了 `show background rectangle`，白色背景矩形画在 background layer 的**最后**。因此放在 `on background layer` 上的任何内容都会被它盖掉——高亮框不要放背景层。
2. `hlt` 只有边框、没有填充，就是为了能画在矩阵**之后**而不遮住数字。不要给它加 `fill`，也不要用半透明填充盖在数字上。

**范例**：先读 `figures/parts/01-multiply-rowcol.tex`，它演示了矩阵、高亮框、注解和箭头的写法，并且已经通过编译。

## 验证

写完每个文件后，必须自己试编译确认无误：

```sh
cd figures && work=$(mktemp -d)
{ cat preamble.tex; echo '\begin{document}'; cat parts/你的文件.tex; echo '\end{document}'; } > "$work/t.tex"
pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$work" "$work/t.tex"
```

报错就修到通过为止。想看效果可以再导出 SVG 并转成 PNG 亲眼检查：

```sh
pdftocairo -svg "$work/t.pdf" "$work/t.svg" && rsvg-convert -z 2 "$work/t.svg" -o /tmp/check.png
```

**不要**运行 `export.sh`、**不要**改动 `preamble.tex`、`parts-order.txt` 或其他人的 parts 文件。

## 通用绘图约定

- **图内一律用英文或数学记号**（导言默认字体不支持中文）：例如 `row 2 of $A$`、`$\lambda=3$`、`area $=2$`。中文说明写在笔记正文和图题里。
- 原像（单位正方形、单位圆、原向量）用 `ghost` 或 `shape` 的虚线；像用 `imgshape` / `imgvec`，让「变换前后」一眼可分。
- 多面板图用 `paneltitle` 给每个面板一个短标题（如 `$S$: stretch`），面板之间留出 ≥1cm 空白，避免重叠。
- 坐标轴用 `axis`，网格用 `gridlines`；需要表示「被压扁」时把像画成一条线段并明确标出。
- 尺寸控制在宽 ≤ 14cm、高 ≤ 8cm；文字用 `note` 或 `matname`，不要用正文大小。
- 一幅图只讲一件事；数值必须与**本轮改写约定**（任务卡里给出的记号约定）完全一致（矩阵元素、向量分量、面积、特征值都不能改）。
- 每幅图的内容要求见**本轮改写约定**的「插图清单」；图名与 `%out` 必须与清单一致，笔记正文按清单里的文件名引用。约定怎么写见 `REWRITE_GUIDE.md` 第 3 节。
