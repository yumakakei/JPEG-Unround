<!--
SPDX-FileCopyrightText: 2026 Yuma Kakei <yumasansansan@gmail.com>
SPDX-License-Identifier: GPL-3.0-or-later

This file is part of JPEG-Unround. The SPDX lines name its copyright holder
and its license, in the machine-readable form of the REUSE specification: the
GNU General Public License, version 3 or any later version
(LICENSES/GPL-3.0-or-later.txt).
-->

# The mathematics of JPEG-Unround

This is the one statement of the model and of the algorithms, which the implementations follow. Each section says in which module of the reference implementation, in Rust, it is implemented (`crates/jpeg-unround/src/`, the crate `jpeg-unround`); the Python package (`python/`) calls that implementation through its C interface. Section 9 bounds how far two implementations may differ, which the conformance cases (`conformance/`) check.

Every value this document gives as a default, of the model, of the steps of the solvers and of when they stop, is an option of the implementations: the defaults are what is used when nothing else is given.

## Arithmetic

What is rational is computed exactly, and is the same to the last bit in every implementation: the levels and the steps; the counts of 2.1 and the integers made of them ($`D`$ needs up to about 80 bits: Rust's 128-bit integers); the intervals without slack, $`(q - \tfrac12) Q`$, which binary64 holds exactly for levels and steps of 16 bits, and those of rounded samples (11); the coefficients of the series of 2.2, computed in rationals; the levels of samples of 8 and 16 bits (10); and, for pictures of integers, the sums and means of the metrics. A rational enters floating point once, rounded to the nearest double, but for the upper ends of the intervals of rounded samples, which are open: the greatest double below them is taken (11). With a slack $`s`$, the ends are $`((q - \tfrac12) - s) Q`$ and $`((q + \tfrac12) + s) Q`$, with the level shift $`\ell`$ added to those of DC last (1.1); they are computed in floating point.

What needs floating point (the basis of the DCT, square roots, logarithms and exponentials, and the iterations) is computed in binary64 at least; binary32 is not used. A constant is the double nearest to its value, as the cosines of 1.1 are. The tests take their tolerances from bounds of rounding error, and check what holds exactly in exact arithmetic.

In floating point, speed comes first. Where the processor has a fused multiply–add, an implementation may fuse a product with the sum or difference that takes it, and round once where the two operations would round twice. The bounds of rounding error hold all the same: they are derived in the standard model, each operation exact to a factor $`1 + \delta`$ with $`|\delta| \le 2^{-53}`$ in binary64, and a fused product is the case $`\delta = 0`$. What is computed in floating point may therefore differ in its last bits between implementations, builds and processors; what is rational is computed exactly first, and is the same everywhere. A computation that relies on what holds only without rounding, such as $`x^2 - y^2 \ge 0`$ where $`|x| \ge |y|`$, is written so that no fusing breaks it.

A sum of many terms, such as the values of a record (6), is taken in an order that depends only on the order of its terms. The terms of a row go to eight lanes, term $`8k + l`$ to lane $`l`$, each lane adding its terms one after another, the last terms of the row as one more eight padded with 0; then the lanes are added one after another. The sums of the rows are added in blocks of 128, one after another within a block, and the blocks in a tree. A term of a row of $`n`$ goes through at most $`\lceil n/8 \rceil + 7`$ additions, so that the rounding of the row's sum is at most $`\gamma_{\lceil n/8 \rceil + 7}`$ times the sum of the magnitudes of its terms, $`\gamma_m = m u / (1 - m u)`$ with $`u = 2^{-53}`$ (Higham, 3.1). The lanes are what the processor's vectors add at once.

The result can be written in binary64, and is then the last iterate's canvas itself, cut to the picture, to the last bit: no operation stands between the computation and the file. The canvas holds the samples in their own units, 0 to $`2^b - 1`$ for a file of $`b`$ bits (0 to 255 for 8-bit files, 0 to 4095 for 12-bit ones, 0 to 65535 for 16-bit PNG files), not level-shifted (1.1) and not normalized, and the file is a TIFF with 64-bit IEEE floating-point samples. The defaults of the model and of the solvers are stated for 8-bit samples; a file of other bits takes them scaled as their units say (4.1, 6.5), by $`\psi = (2^b - 1) / 255`$, so that a file whose samples and steps are $`\psi`$ times an 8-bit file's is reconstructed as $`\psi`$ times that file's result. Output of 8 or 16 bits is made from it by an ordered dither, or rounded (10).

## 1. What a JPEG file says about a component

### 1.1 Samples, blocks and the DCT

*Implemented in `dct`; the intervals and the projection in `model`.*

A component is decoded on its **canvas**: the whole blocks that its coefficients cover, $`H = 8\,B_y`$ rows of $`W = 8\,B_x`$ samples. The picture is the top-left $`h \times w`$ of it. The encoder filled the samples beyond the picture itself (libjpeg repeats the last row and column); here they are free variables, which the regularizer alone decides, and they are cut off at the end. The unknown is the canvas $`x \in \mathbb{R}^{H \times W}`$ of the samples themselves.

JPEG transforms the samples level-shifted by half their range, $`D(x - 2^{b-1})`$, where $`b`$ is the file's sample precision: 8 bits or 12, a shift of 128 or 2048. The shift is constant over a block, and so moves only its DC coefficient, by exactly $`\ell = 8 \cdot 2^{b-1}`$, 1024 or 16384 ($`C_{0,n} = \sqrt{1/8}`$). It is added to the DC interval and the DC centre below, which are exact rationals; the samples are never shifted, and the canvas is the result as it is.

$`D`$ is the orthonormal two-dimensional DCT-II of every 8×8 block. Within a block, with $`C_{k,n} = \gamma_k \cos\bigl(\pi (2n+1) k / 16\bigr)`$, $`\gamma_0 = \sqrt{1/8}`$ and $`\gamma_k = \sqrt{2/8}`$ for $`k \gt 0`$,

```math
(D x)_{v,u} = \sum_{m,n} C_{v,m}\, C_{u,n}\, x_{m,n},
```

where $`v`$ is the vertical frequency and $`u`$ the horizontal one (natural order). This is the DCT of the JPEG standard, $`F(u,v) = \tfrac14 C(u) C(v) \sum\sum f \cos\cos`$, and `scipy.fft.dctn(block, norm="ortho")`. $`D`$ is orthogonal: $`D^\top D = D D^\top = I`$, and $`D^\top`$ is the inverse DCT.

Every entry of $`C`$ is the double nearest to its exact value. The cosines are taken from the nine constants $`\cos(\pi j / 16)`$, $`j = 0, \dots, 8`$, written to 25 digits, with $`(2n+1)k`$ reduced modulo 32 in integers: over a period, $`[0, 8]`$ as it is, $`(8, 16]`$ and $`(16, 24]`$ negated, $`(24, 32)`$ mirrored. Halving is exact and $`\sqrt{1/8}`$ is correctly rounded. A library cosine of $`\pi (2n+1) k / 16`$ would not give the nearest double: the angle is rounded before the cosine is taken, which near $`\pi/2`$ magnifies that rounding several times. All three implementations use the same constants, and so the same basis to the last bit.

The 8-point transforms go by their even and odd halves. Forward, the sums $`s_j = x_j + x_{7-j}`$ and the differences $`d_j = x_j - x_{7-j}`$, $`j \lt 4`$, give the even frequencies $`y_{2i} = \sum_{j \lt 4} C_{2i,j}\, s_j`$ and the odd ones $`y_{2i+1} = \sum_{j \lt 4} C_{2i+1,j}\, d_j`$; inversely, the even part $`e_n = \sum_{i \lt 4} C_{2i,n}\, c_{2i}`$ and the odd part $`o_n = \sum_{i \lt 4} C_{2i+1,n}\, c_{2i+1}`$, $`n \lt 4`$, give $`x_n = e_n + o_n`$ and $`x_{7-n} = e_n - o_n`$. Each sum of four products is taken from its first term on, each product fused with the sum that takes it where the processor can (Arithmetic). A block is transformed down its columns and then along its rows, and back along its rows and then down its columns. Each output of an 8-point transform is then within $`e_1 = (1 + u)^2 (1 + \gamma_4) - 1 \approx 6u`$ of its exact value, times $`\sum_n |C_{k,n}|\, |x_n|`$ (the sum or difference rounded once, the four products and sums, and the entries of $`C`$ each within $`u`$), and each coefficient of a block within $`e_1 (2 + e_1) \approx 12u`$ times the entry of $`|C|\, |X|\, |C|^\top`$; the inverse likewise, with $`|C|^\top |Z|\, |C|`$.

The file holds, for every coefficient $`k`$ (a block and a frequency), an integer $`q_k`$, and for every frequency the step $`Q_k`$ of the component's quantization table. The encoder chose $`q_k`$ as the nearest integer to $`(D y)_k / Q_k`$, where $`y`$ is the canvas that it was given.

### 1.2 The quantization constraint set

The coefficient of the level-shifted canvas lies within half a step of $`q_k Q_k`$. With a slack $`s \ge 0`$, in steps, the interval of coefficient $`k`$ of the canvas is

```math
a_k = (q_k - \tfrac12 - s)\,Q_k + \ell\,[k \text{ is DC}], \qquad
b_k = (q_k + \tfrac12 + s)\,Q_k + \ell\,[k \text{ is DC}],
```

the level shift of 1.1 in the DC interval, and the **quantization constraint set** (QCS) is $`\mathcal{C} = \{x : a \le D x \le b\}`$. Because $`D`$ is orthogonal and the box is a product of intervals, the projection onto $`\mathcal{C}`$ is

```math
P_{\mathcal{C}}(x) = D^\top \mathrm{clip}(D x, a, b).
```

Every output of JPEG-Unround lies in $`\mathcal{C}`$: the coefficients of the floating-point result are within their intervals, to $`10^{-4} Q_k`$, checked in binary64. The slack is 0 unless it is asked for.

A slack can have a cost (4.1): the widened interval stays hard, and a coefficient that leaves the file's own interval, $`[(q_k - \tfrac12) Q_k, (q_k + \tfrac12) Q_k]`$ with $`\ell`$ on DC, costs a price per step of the way. The result then leaves that interval only where the regularizer gains more than the price; it lies within the widened one, as with any slack. By default there is no cost.

Where the original lies (measured in `experiments/results/phase0.md`): a file of libjpeg's encoder has the original within its intervals, apart from the encoder's own rounding. The encoder rounds its YCbCr samples to 8 bits, and in a flat block that rounding moves every sample alike, so the DC coefficient can move by up to $`8 \times \tfrac12 = 4`$. mozjpeg's trellis quantization chooses levels up to about two steps from the nearest, and its overshoot deringing encodes white samples pushed beyond 255.

### 1.3 Several components on one canvas

A file has one component (greyscale), three (Y, Cb and Cr, or R, G and B where the file says so) or four (C, M, Y and K, or Y, Cb, Cr and K, as 8 says). Component $`c`$ has the sampling factors $`h_c`$ across and $`v_c`$ down, and $`h_{\max}`$ and $`v_{\max}`$ are the largest of them. Each of its samples stands for a cell of

```math
r_c^{\mathrm v} \times r_c^{\mathrm h} = \frac{v_{\max}}{v_c} \times \frac{h_{\max}}{h_c}
```

samples of the picture, and only files where these are integers are taken: 4:4:4, 4:2:2, 4:2:0, 4:4:0 and 4:1:1 are; the others are refused. A cell has $`n_c = r_c^{\mathrm v} r_c^{\mathrm h}`$ samples.

The unknowns of all the components lie on one canvas, at the resolution of the picture. With one component, the canvas is its blocks, as in 1.1. With several, it is the picture of $`h`$ rows and $`w`$ columns rounded up to whole MCUs,

```math
H = 8 v_{\max} \bigl\lceil h / (8 v_{\max}) \bigr\rceil, \qquad
W = 8 h_{\max} \bigl\lceil w / (8 h_{\max}) \bigr\rceil,
```

and each component $`c`$ is a canvas $`x_c`$ of $`H \times W`$ samples. The means of its cells are the component's samples, and the first $`b_c^{\mathrm v} = \lceil h / (8 r_c^{\mathrm v}) \rceil`$ rows and $`b_c^{\mathrm h} = \lceil w / (8 r_c^{\mathrm h}) \rceil`$ columns of blocks of them are its blocks, as libjpeg counts them. The file's other blocks of the component, which complete its MCUs, carry nothing that a decoder shows, and are left out. With

```math
(S_c x)_{i,j} = \frac{1}{n_c} \sum_{a < r_c^{\mathrm v}} \sum_{b < r_c^{\mathrm h}}
x_{r_c^{\mathrm v} i + a,\ r_c^{\mathrm h} j + b},
```

$`E_c`$ the restriction to the component's blocks and $`D`$ the DCT of 1.1, the coefficients of the component are $`A_c x_c`$, where $`A_c = D E_c S_c`$. The blocks lie within the canvas: with $`m = h / (8 v_{\max})`$, $`r_c^{\mathrm v} \lceil h / (8 r_c^{\mathrm v}) \rceil = r_c^{\mathrm v} \lceil v_c m \rceil \le v_{\max} \lceil m \rceil`$, so that $`8 r_c^{\mathrm v} b_c^{\mathrm v} \le H`$; and across alike.

The rows of $`S_c`$ have $`n_c`$ entries $`1/n_c`$ each, and no two share a column, so $`S_c S_c^\top = I / n_c`$; with $`E_c E_c^\top = I`$ and $`D D^\top = I`$,

```math
A_c A_c^\top = \nu_c I, \qquad \nu_c = 1 / n_c.
```

$`\nu_c^{-1} A_c^\top`$ takes coefficients to the canvas: their inverse DCT, each sample repeated over its cell, and 0 beyond the blocks. $`\Pi_c = \nu_c^{-1} A_c^\top A_c`$ is the orthogonal projection onto the canvases that are constant on every cell of the blocks and 0 beyond them: it replaces each cell of the blocks by its mean, and the samples beyond the blocks by 0. What it leaves, $`x_c - \Pi_c x_c`$ (the deviations of the samples from the means of their cells, and the samples beyond the blocks), no interval constrains: those samples are free. The samples beyond the blocks all lie beyond the picture. With one component, and with several whose canvas is their blocks (4:4:4), $`n_c = 1`$, nothing lies beyond the blocks, $`A_c = D`$ and $`\Pi_c = I`$: nothing is free.

The encoder averaged its samples over the cells and rounded the means to integers, having filled the picture out to whole MCUs by repeating its last row and column (some of the rows after averaging). A canvas that holds the encoder's samples within the picture, and elsewhere values that give the cells the means the encoder coded, is in the set up to that rounding, as a greyscale picture is (1.2).

## 2. A Laplace model of the AC coefficients

*Implemented in `laplace`.*

### 2.1 The scale, from the quantized coefficients

For a component and an AC frequency, the coefficients of all its blocks are taken as draws from the Laplace distribution $`p(c) = \frac{1}{2\beta} e^{-|c|/\beta}`$. The file shows only the bin of each: with step $`Q`$, the bin of $`q = 0`$ has probability $`1 - e^{-Q/(2\beta)}`$, and the bin of $`q \ne 0`$ $`\tfrac12 e^{-(|q| - 1/2) Q/\beta}\,(1 - e^{-Q/\beta})`$.

Write $`t = e^{-Q/(2\beta)} \in (0, 1)`$. With $`n_0`$ the number of zeros, $`n_1`$ the number of non-zeros and $`S = \sum_{q \ne 0} (2|q| - 1)`$, the log-likelihood is, up to a constant,

```math
L(t) = n_0 \log(1 - t) + S \log t + n_1 \log(1 - t^2).
```

Setting $`L'(t) = 0`$ and multiplying by $`t(1 - t)(1 + t) \gt 0`$ gives the quadratic $`A t^2 + n_0 t - S = 0`$ with $`A = n_0 + S + 2 n_1`$. Its root in $`[0, 1)`$, written so that nothing cancels, is the maximum-likelihood estimate:

```math
t^\ast = \frac{2S}{n_0 + \sqrt{n_0^2 + 4 A S}}, \qquad
\beta^\ast = \frac{Q}{2 \log(1/t^\ast)}.
```

It is the maximum: the numerator $`S - n_0 t - A t^2`$ of $`L'`$ falls on $`(0, 1)`$ and is positive at 0 and negative at 1, and $`t^\ast \lt 1`$ whenever there is a coefficient. When every coefficient is 0, $`S = 0`$, $`t^\ast = 0`$ and $`\beta^\ast = 0`$: the distribution has collapsed onto 0.

When $`\beta \gg Q`$, $`t^\ast`$ is close to 1 and $`\log(1/t^\ast)`$ would lose digits to cancellation. From $`t^\ast \ge \tfrac12`$ on, it is taken as $`-\mathrm{log1p}(-(1 - t^\ast))`$ with

```math
1 - t^\ast = \frac{8 S (n_0 + n_1)}{\bigl(\sqrt{D} + 2S - n_0\bigr)\bigl(n_0 + \sqrt{D}\bigr)}, \qquad
D = n_0^2 + 4 A S,
```

which follows from multiplying $`\sqrt{D} - (2S - n_0)`$ by its conjugate, since $`D - (2S - n_0)^2 = 8 S (n_0 + n_1)`$. Every term is positive there ($`t^\ast \ge \tfrac12`$ gives $`S \ge n_0 / 2`$), so nothing cancels, and the scale is within a few units in the last place of $`\beta^\ast`$.

### 2.2 The mean of a bin

Given its bin $`[l, l + Q]`$ with $`l \ge 0`$, a coefficient's conditional mean under the model is the mean of an exponential distribution cut to the bin:

```math
\mathbb{E}[c \mid l \le c \le l + Q]
= l + \beta - \frac{Q}{e^{Q/\beta} - 1}.
```

Bins below 0 mirror it, and the bin of 0, being symmetric, has mean 0. So the **MMSE centre** of a coefficient is its interval's centre moved towards 0 by a fraction of the step that depends on $`\rho = Q/\beta`$ alone:

```math
\hat c_k = \mathrm{sign}(q_k)\,\bigl(|q_k| Q_k - \delta_k\bigr), \qquad
\frac{\delta}{Q} = \frac12 - \frac1\rho + \frac{1}{e^\rho - 1}
\in \bigl[0, \tfrac12\bigr),
```

and $`\hat c_k = 0`$ for $`q_k = 0`$. As $`\beta \to \infty`$ (a flat distribution) $`\delta \to 0`$, the centre of the interval; as $`\beta \to 0`$, $`\delta \to Q/2`$, its end nearer 0. A scale of 0 gives $`\delta = Q/2`$.

For small $`\rho`$ the three terms nearly cancel. Below $`\rho = 1`$, $`\delta / Q`$ is its Taylor series,

```math
\frac{\delta}{Q} = \sum_{k \ge 1} \frac{B_{2k}}{(2k)!}\, \rho^{2k-1}
= \frac{\rho}{12} - \frac{\rho^3}{720} + \frac{\rho^5}{30240} - \dots,
```

with $`B_{2k}`$ the Bernoulli numbers, which converges for $`\rho \lt 2\pi`$. Eleven terms leave less than $`2 \times 10^{-19}`$ below 1; the coefficients are computed exactly in rational numbers and rounded once. From 1 on, the closed form is used, with $`1/(e^\rho - 1) = e^{-\rho}/(1 - e^{-\rho})`$; its terms are then at most 1. Either way $`\delta / Q`$ is within a few units of $`2^{-53}`$.

In floating point, too, every centre lies within its interval: $`|q| - \delta/Q`$ rounds to within $`[|q| - \tfrac12, |q|]`$, whose ends are exact, and so does its product with $`Q`$ to within the interval.

The MAP estimate under the same model would be the end of the interval nearest 0, which is worse in mean square: the centres are the conditional means.

The DC coefficient does not follow a Laplace distribution. Its centre is the centre of its interval, $`q_0 Q_0 + \ell`$.

By default the data term (4.1) takes the middles of the intervals, $`q_k Q_k`$ (with $`\ell`$ added on DC), as its centres instead. They are exact, and their decoder is the plain one, without rounding.

### 2.3 The MMSE decoder

$`x = D^\top \hat c`$, with the DC centres as above, is a decoder of its own: the coefficients' conditional means. It costs one inverse DCT and lies in $`\mathcal{C}`$. The method `mmse` is this decoder, whatever centres the data term takes; the decoder of the data term's centres, the plain one by default, is where the solvers start (5).

## 3. Finite differences

*Implemented in `operators`.*

### 3.1 Gradient and divergence

On an $`H \times W`$ grid, with $`i`$ the row and $`j`$ the column, the gradient uses forward differences with Neumann boundaries (the difference out of the grid is 0):

```math
(\partial_x x)_{i,j} = \begin{cases} x_{i,j+1} - x_{i,j} & j < W - 1 \\ 0 & j = W - 1 \end{cases}
\qquad
\nabla x = (\partial_x x, \partial_y x),
```

and $`\partial_y`$ likewise down the columns. The divergence is its negative adjoint, $`\mathrm{div} = -\nabla^\top`$, which is the backward difference

```math
(\delta_x f)_{i,j} = f_{i,j}\,[j < W - 1] - f_{i,j-1}\,[j > 0], \qquad
\mathrm{div}(p_1, p_2) = \delta_x p_1 + \delta_y p_2,
```

where $`[\cdot]`$ is 1 when its condition holds and 0 otherwise. So $`\langle \nabla x, p \rangle = -\langle x, \mathrm{div}\, p \rangle`$.

### 3.2 The symmetrized gradient

Symmetric 2×2 tensor fields $`r = (r_{11}, r_{22}, r_{12})`$ have the inner product that counts the off-diagonal entry twice, as the full matrix does:

```math
\langle r, s \rangle = \sum_{i,j} r_{11} s_{11} + r_{22} s_{22} + 2\, r_{12} s_{12},
\qquad |r|_F = \sqrt{r_{11}^2 + r_{22}^2 + 2 r_{12}^2}.
```

The symmetrized gradient of a vector field $`w = (w_1, w_2)`$ uses the backward differences of 3.1, and its negative adjoint, the divergence of a tensor field, the forward differences:

```math
\mathcal{E} w = \bigl(\delta_x w_1,\ \delta_y w_2,\ \tfrac12 (\delta_y w_1 + \delta_x w_2)\bigr), \qquad
\mathrm{div}_2 r = (\partial_x r_{11} + \partial_y r_{12},\ \partial_x r_{12} + \partial_y r_{22}).
```

Then $`\langle \mathcal{E} w, r \rangle = -\langle w, \mathrm{div}_2 r \rangle`$, because $`\delta_x = -\partial_x^\top`$. This is the discretization of Bredies, Kunisch and Pock. The norm of a tensor, and the projection of a tensor field onto a ball, are $`|\cdot|_F`$ of that inner product, off-diagonal counted twice.

### 3.3 Norms

$`\|\partial_x\|^2 \lt 4`$, so $`\|\nabla\|^2 \lt 8`$. Also $`|\mathcal{E} w|_F^2 \le |\delta w_1|^2 + |\delta w_2|^2`$ pixel by pixel, so $`\|\mathcal{E}\|^2 \lt 8`$. The operator of TGV, $`K(x, w) = (\nabla x - w, \mathcal{E} w)`$, is bounded by the matrix $`\begin{pmatrix} \sqrt8 & 1 \\ 0 & \sqrt8 \end{pmatrix}`$, so

```math
\|K\|^2 \le \tfrac12 \bigl(17 + \sqrt{33}\bigr) \approx 11.37 < 12.
```

## 4. The models

*Implemented in `model` for one component, and in `frames` for several (4.4).*

### 4.1 The data term and the constraint

With $`c = D x`$, $`\mu \ge 0`$, the weights $`\omega_k = 1 / Q_k^p`$ on AC coefficients and $`\omega_k = \omega_{\mathrm{DC}} / Q_k^p`$ on DC with $`\omega_{\mathrm{DC}} \ge 0`$ and $`p \ge 0`$, and the centres $`\hat c_k`$ (those of 2.2, or the middles of the intervals),

```math
G(x) = \frac{\mu}{2} \sum_k \omega_k (c_k - \hat c_k)^2 + \iota_{[a, b]}(c),
```

where $`\iota`$ is 0 on its set and $`+\infty`$ off it. $`G`$ is separable in the coefficients, and so are its proximal map and its conjugate.

By default $`\mu`$ follows the quantization of the component, $`\mu = \mu_s \bar Q^{\,r}`$, where $`\bar Q`$ is the mean of its 64 steps, with $`\mu_s = 9`$ and $`r = 0.9`$; in the chroma of a file in YCbCr or YCCK (Cb and Cr, 8) the scale is $`\chi \mu_s`$, with $`\chi = 0.3`$. A $`\mu`$ that is given is taken as it is, in every component. Of a file of $`b`$ bits the rule takes the steps in the units of 8-bit samples and gives $`\mu`$ in the file's own, $`\psi^{\,p - 1} \mu_s (\bar Q / \psi)^r`$ with $`\psi = (2^b - 1) / 255`$ (Arithmetic), which is computed as $`\mu = \mu_s\, \psi^{\,p - 1 - r}\, \bar Q^{\,r}`$; of 8 bits $`\psi = 1`$ and the rule is the one above. The data term is then $`\psi`$ times that of an 8-bit file whose samples and steps are $`1 / \psi`$ of this one's, as TV and TGV are: each term of $`\omega_k (c_k - \hat c_k)^2`$ scales as $`\psi^{2 - p}`$. By default, too, $`p = 2`$, $`\omega_{\mathrm{DC}} = 1`$ (DC weighted as AC), the centres are the middles of the intervals, there is no slack, and flat blocks weigh a tenth of the others (below).

These defaults gained most over the standard decoder on the tuning images (`experiments/results/phase2-weights.md`). The middles gained more than the MMSE centres but on the photographs at the quality 90; each file's best $`\mu`$ grows with the steps, about as $`9 \bar Q^{0.9}`$; DC weighted gained 0.02 to 0.36 dB, and the chroma's $`\mu`$ lowered up to 0.47 dB. With them TV gains, in the median by quality, 1.2 to 4.3 dB of the 8-bit PSNR over the standard decoder on the synthetic images and 0.5 to 1.5 dB on the photographs, where the former defaults ($`\mu = 10^{-3}`$, the MMSE centres, DC unweighted) gained 0.4 to 1.3 dB on the synthetic greyscale images and lost 0.5 to 0.9 dB on the photographs in grey. The SSIM prefers a smaller $`\mu`$ at low qualities.

$`\bar Q`$ is exact (an integer sum over 64), and with $`r = 1`$ and $`p = 2`$, where the power of $`\psi`$ is 0 and the factor exactly 1, nothing more rounds but the products, $`(\chi \mu_s) \bar Q`$ in the chroma, in that order: $`\mu`$ then agrees between implementations to the last bit. With another power $`\bar Q^{\,r}`$, and of other bits than 8 $`\psi^{\,p - 1 - r}`$, rounds as the platform's `pow` does, and $`\mu`$ may differ in its last bits.

**Flat blocks.** A block is flat where at most $`n_{\mathrm{flat}}`$ of its 63 AC levels are not 0, $`0 \le n_{\mathrm{flat}} \le 63`$ (by default $`n_{\mathrm{flat}} = 0`$, every AC level 0), and, where a bound $`d_{\mathrm{flat}}`$ is given (by default 1), its DC level differs from those of the blocks above, below, left and right of it in its component by at most $`d_{\mathrm{flat}}`$. The weights of a flat block's coefficients, DC among them, are $`\varphi \ge 0`$ times those above: with $`\varphi_b = \varphi`$ in a flat block $`b`$ and 1 in the others, coefficient $`k`$ of block $`b`$ weighs

```math
m_{b,k} = \varphi_b\, \mu \omega_k,
```

and the proximal map and the conjugate below are those of each coefficient with its own $`m_{b,k}`$ in place of $`\mu \omega_k`$. By default $`\varphi = 0.1`$, with $`d_{\mathrm{flat}} = 1`$ (the measurement below); $`\varphi = 1`$ changes nothing. Whether a block is flat is a count of its levels, exact, and $`\varphi (\mu \omega_k)`$ rounds once, and not at all where $`\varphi = 1`$.

Within a smooth gradient the blocks are flat, and the data term pulls each of their coefficients to the middle of its interval: the AC ones to 0, and the block's mean to the middle of its DC interval, which is the standard decoder's staircase of flat blocks. The ramp that TGV prefers needs small AC coefficients within their bins of 0, and block means away from those middles; the data term resists both, the more the larger $`\mu`$, and the $`\mu`$ that serves textures and photographs best keeps the staircase of a gradient visible (`--mu-scale 1` instead of 9 removes it, but smooths textures). A flat block holds no detail for the pull to keep, so a $`\varphi \lt 1`$ weakens it only where it does that harm.

On the tuning files (`experiments/flat_blocks.py`, `experiments/results/flat-blocks.md`: the synthetic images in grey and in colour, 4:2:0, and twelve photographs in colour, at the qualities 10, 30 and 70, by TGV with the other defaults and the stop of 6.5 of that time), a factor of every flat block without a bound of DC lost up to 0.4 dB of the 8-bit PSNR on charts in colour: in 4:2:0 almost every block of the chroma is flat, and the chroma spread over the edges. With $`d_{\mathrm{flat}} = 1`$, which leaves out the flat blocks beside an edge, no set lost (over the files of a set and a quality, the 10th percentile of the differences was at least $`-0.02`$ dB, the median at least $`-0.01`$ dB, and the SSIM's median rose), and the gradients gained: 0.10 to 1.17 dB (median 0.30 dB) with $`\varphi = 0.3`$ and 0.12 to 1.91 dB (median 0.51 dB) with $`\varphi = 0.1`$, the staircase of the chroma's blocks along their edges all but gone with the latter; the photographs gained a median 0.11 and 0.15 dB at the quality 10. The solvers took, in the median of a quality, up to 1.14 and 1.37 times the iterations on the synthetic images in colour, and as many on the photographs. The default is the factor that gained most on the gradients of those that lost nowhere, as was decided before the measurement.

**Proximal map.** For $`\tau \gt 0`$ and $`e = D v`$, $`\mathrm{prox}_{\tau G}(v) = D^\top \zeta`$ with (in a flat block, $`\varphi \mu \omega_k`$ in place of $`\mu \omega_k`$)

```math
\zeta_k = \mathrm{clip}\left(\frac{e_k + \tau \mu \omega_k \hat c_k}{1 + \tau \mu \omega_k},\ a_k,\ b_k\right),
```

since a strictly convex quadratic of one variable, restricted to an interval, is least at the clipped unconstrained minimizer.

**Conjugate.** For $`\xi`$ and $`s = D \xi`$, $`G^\ast(\xi) = \sum_k g_k^\ast(s_k)`$ with, where $`m_k = \mu \omega_k \gt 0`$,

```math
g_k^\ast(s) = s\, c^\ast - \frac{m_k}{2} (c^\ast - \hat c_k)^2, \qquad
c^\ast = \mathrm{clip}(\hat c_k + s / m_k,\ a_k,\ b_k),
```

and where $`m_k = 0`$ (DC with $`\omega_{\mathrm{DC}} = 0`$, or $`\mu = 0`$), $`g_k^\ast(s) = \max(s\, a_k,\ s\, b_k)`$. Both are finite everywhere, because the intervals are bounded.

**A slack with a cost.** With a slack $`s \gt 0`$ and a price $`\beta \gt 0`$ per step (1.2), $`G`$ adds $`\sum_k \lambda_k\, \mathrm{dist}(c_k, [a^\circ_k, b^\circ_k])`$, $`\lambda_k = \beta / Q_k`$, where $`[a^\circ_k, b^\circ_k]`$ is the file's own interval and $`[a_k, b_k]`$ the widened one. Beyond $`b^\circ_k`$ the objective of the proximal map is the quadratic above plus the linear $`\tau \lambda_k (c - b^\circ_k)`$, so with $`z_k`$ the quadratic's minimizer and $`d_k = 1 + \tau m_k`$,

```math
\zeta_k = \mathrm{clip}\bigl(\max(b^\circ_k,\ z_k - \tau \lambda_k / d_k),\ a_k,\ b_k\bigr)
\text{ where } z_k > b^\circ_k,
```

alike below $`a^\circ_k`$ with $`\min(a^\circ_k,\ z_k + \tau \lambda_k / d_k)`$, and $`\zeta_k = z_k`$ within $`[a^\circ_k, b^\circ_k]`$. The conjugate's maximizer is $`\hat c_k + s / m_k`$ where that lies within $`[a^\circ_k, b^\circ_k]`$; above, $`\hat c_k + (s - \lambda_k) / m_k`$ but not below $`b^\circ_k`$ nor above $`b_k`$; alike below; and where $`m_k = 0`$, $`b_k`$ for $`s \gt \lambda_k`$, $`b^\circ_k`$ for $`0 \lt s \le \lambda_k`$, and alike for $`s \lt 0`$. $`g_k^\ast(s)`$ is the objective there, $`s c^\ast - \frac{m_k}{2} (c^\ast - \hat c_k)^2 - \lambda_k \mathrm{dist}(c^\ast, [a^\circ_k, b^\circ_k])`$.

### 4.2 Total variation

```math
\min_x\ P(x) = \alpha \|\nabla x\|_{2,1} + G(x), \qquad
\|p\|_{2,1} = \sum_{i,j} |p_{i,j}|_2.
```

Without the data term ($`\mu = 0`$) $`\alpha`$ only scales the objective, and the minimizer is the least total variation within $`\mathcal{C}`$.

### 4.3 Total generalized variation of second order

```math
\min_{x, w}\ P(x, w) = \alpha_1 \|\nabla x - w\|_{2,1} + \alpha_0 \|\mathcal{E} w\|_{F,1} + G(x), \qquad
\|r\|_{F,1} = \sum_{i,j} |r_{i,j}|_F.
```

This is TGV² itself, an infimal convolution over $`w`$: where the picture is a ramp, $`w`$ takes up its gradient, and only changes of the ramp cost.

### 4.4 Several components

$`G(x) = \sum_c G_c(x_c)`$ with $`G_c = g_c \circ A_c`$ (1.3), where $`g_c`$ is the $`G`$ of 4.1 in the coefficients of component $`c`$: its intervals, its weights, and its centres, whose Laplace scales (2.1) are those of its own coefficients.

**Proximal map.** For a linear map $`A`$ with $`A A^\top = \nu I`$, the minimizer of $`g(Ax) + \frac{1}{2\tau} \|x - v\|^2`$ differs from $`v`$ only within the range of $`A^\top`$: with $`x = v + A^\top u`$, $`Ax = Av + \nu u`$ and $`\|x - v\|^2 = \|Ax - Av\|^2 / \nu`$, so that $`Ax`$ minimizes $`g(z) + \frac{1}{2 \nu \tau} \|z - Av\|^2`$. Hence

```math
\mathrm{prox}_{\tau G_c}(v) = v + \nu_c^{-1} A_c^\top \bigl(\zeta - A_c v\bigr), \qquad
\zeta = \mathrm{prox}_{\nu_c \tau\, g_c}(A_c v):
```

the component's coefficients take the proximal map of 4.1 with the step $`\nu_c \tau`$, and the canvas moves by the change, repeated over the cells; the free samples stay as they are. $`A_c v`$ is the DCT of the means $`\bar v`$ of $`v`$'s cells, and the result is computed as $`v`$ plus $`D^\top \zeta - \bar v`$ repeated over the cells (0 beyond the blocks); where $`n_c = 1`$, as $`D^\top \zeta`$ on the blocks, as in 4.1, and $`v`$ beyond them. The projection onto $`\mathcal{C}`$ is the same with $`\zeta = \mathrm{clip}(A_c v, a_c, b_c)`$.

**Conjugate.** $`G_c^\ast(\xi)`$ is finite only where $`\xi = \Pi_c \xi`$: along a free direction $`f`$ ($`A_c f = 0`$) with $`\langle \xi, f \rangle \gt 0`$, $`\langle \xi, x + t f \rangle - G_c(x + t f)`$ grows without bound. Where $`\xi = \Pi_c \xi`$, $`\langle \xi, x \rangle = \nu_c^{-1} \langle A_c \xi, A_c x \rangle`$ and $`A_c`$ is onto, so

```math
G_c^\ast(\xi) = g_c^\ast\bigl(\nu_c^{-1} A_c \xi\bigr),
```

where $`\nu_c^{-1} A_c \xi`$ is the DCT of the sums of $`\xi`$ over the cells of the blocks. 6.6 bounds what lies elsewhere.

**Channels.** The regularizers take the channels together, pixel by pixel, or each on its own, and weight the differences of channel $`c`$ by $`\gamma_c \gt 0`$. Coupled,

```math
\mathrm{TV}(x) = \alpha \sum_{i,j} \Bigl( \sum_c \gamma_c^2\, |(\nabla x_c)_{i,j}|^2 \Bigr)^{1/2},
```

```math
\mathrm{TGV}(x) = \min_w\ \alpha_1 \sum_{i,j} \Bigl( \sum_c \gamma_c^2\, |(\nabla x_c - w_c)_{i,j}|^2 \Bigr)^{1/2}
+ \alpha_0 \sum_{i,j} \Bigl( \sum_c \gamma_c^2\, |(\mathcal{E} w_c)_{i,j}|_F^2 \Bigr)^{1/2};
```

each on its own, the sum over the channels of $`\gamma_c`$ times the TV or TGV of 4.2 and 4.3 of $`x_c`$ (for TGV, each channel with its own $`w_c`$). Both are $`F(Kz)`$: $`K`$ is the operator of 4.2 or 4.3 on every channel, times $`\gamma_c`$, and $`F`$ sums over the pixels the Euclidean norm of all the channels' entries (those of a tensor with the off-diagonal twice), coupled, or of each channel's alone. The dual balls are those of the same norms, pixel by pixel, and $`\|K\|^2`$ is at most $`\max_c \gamma_c^2`$ times the bound of 3.3. Coupled, an edge that the channels share costs less than the same edges apart ($`\sqrt{a^2 + b^2} \le a + b`$), which keeps the chroma's edges where the luma's are (Bresson and Chan). With one channel and $`\gamma = 1`$, both are those of 4.2 and 4.3. By default the channels are coupled, and every $`\gamma_c`$ is 1. On the colour tuning files, coupled, the 8-bit PSNR of TV's results was 0.6 dB higher in the median than apart (by 0.02 to 2.6 dB, file by file), and that of TGV's 0.3 dB (on 12 files, one of them 0.1 dB lower; `experiments/results/phase2-colour.md`).

## 5. The primal–dual hybrid gradient method

*Implemented in `pdhg`.*

Both models are $`\min_z F(K z) + G(z)`$ with $`F`$ a norm, and so the saddle-point problem $`\min_z \max_y \langle K z, y \rangle + G(z) - F^\ast(y)`$, where $`F^\ast`$ is the indicator of the dual ball of the norm. The method of Chambolle and Pock, in the form of Condat with a relaxation $`\rho`$, is

```math
\tilde z = \mathrm{prox}_{\tau G}\bigl(z^n - \tau K^\top y^n\bigr), \quad
\tilde y = \mathrm{prox}_{\sigma F^\ast}\bigl(y^n + \sigma K (2 \tilde z - z^n)\bigr), \quad
(z^{n+1}, y^{n+1}) = \rho\, (\tilde z, \tilde y) + (1 - \rho)\, (z^n, y^n).
```

With $`\sigma \tau \|K\|^2 \lt 1`$ and $`0 \lt \rho \lt 2`$ the iterates converge to a saddle point (Condat, Theorem 3.1, with no smooth term). With $`\rho = 1`$ this is Chambolle and Pock's Algorithm 1, with the dual one step ahead: from $`y^0 = 0`$ and an $`x^0`$ that $`\mathrm{prox}_{\tau G}`$ leaves as it is (the default start, whose coefficients are the centres), its $`\tilde z`$ at step $`n + 1`$ is their $`z`$ at step $`n`$.

The proximal map of the indicator of a ball is the projection onto it, pixel by pixel: $`y \mapsto y / \max(1, |y| / \alpha)`$.

**Total variation.** $`K = \nabla`$, $`y = p`$, $`K^\top p = -\mathrm{div}\, p`$:

```math
\tilde x = \mathrm{prox}_{\tau G}\bigl(x + \tau \mathrm{div}\, p\bigr), \qquad
\tilde p = \mathrm{proj}_{\alpha}\bigl(p + \sigma \nabla (2 \tilde x - x)\bigr),
```

then $`x \leftarrow \rho \tilde x + (1 - \rho) x`$ and $`p \leftarrow \rho \tilde p + (1 - \rho) p`$.

**TGV.** $`z = (x, w)`$, $`y = (p, r)`$, $`K^\top (p, r) = (-\mathrm{div}\, p,\ -p - \mathrm{div}_2 r)`$, and $`G`$ does not depend on $`w`$, whose proximal map is the identity:

```math
\begin{aligned}
\tilde x &= \mathrm{prox}_{\tau G}\bigl(x + \tau \mathrm{div}\, p\bigr), &
\tilde w &= w + \tau (p + \mathrm{div}_2 r), \\
\tilde p &= \mathrm{proj}_{\alpha_1}\bigl(p + \sigma (\nabla \bar x - \bar w)\bigr), &
\tilde r &= \mathrm{proj}_{\alpha_0, F}\bigl(r + \sigma \mathcal{E} \bar w\bigr),
\end{aligned}
```

with $`\bar x = 2 \tilde x - x`$ and $`\bar w = 2 \tilde w - w`$, then each of $`x, w, p, r`$ moves to $`\rho`$ times its tilde plus $`1 - \rho`$ times itself.

**Several channels.** $`x = (x_c)`$, and so are $`w`$, $`p`$ and $`r`$. Every difference of channel $`c`$ is multiplied by $`\gamma_c`$ (4.4): $`\mathrm{div}\, p_c`$ in the step of $`x_c`$ becomes $`\gamma_c\, \mathrm{div}\, p_c`$, $`\nabla \bar x_c`$ in that of $`p_c`$ becomes $`\gamma_c \nabla \bar x_c`$, and for TGV so do $`p_c + \mathrm{div}_2 r_c`$, $`\nabla \bar x_c - \bar w_c`$ and $`\mathcal{E} \bar w_c`$. The proximal map of $`G`$ is that of 4.4, channel by channel, and the projections are onto the balls of 4.4: over all the channels at a pixel where they are coupled.

**Steps.** With $`L^2`$ a bound of $`\|K\|^2`$, a ratio $`\kappa = \tau / \sigma`$ and a product $`\vartheta`$ in $`(0, 1)`$, the steps are $`\tau = \sqrt{\vartheta \kappa} / L`$ and $`\sigma = \sqrt{\vartheta / \kappa} / L`$, so that $`\sigma \tau L^2 = \vartheta`$. By default $`L^2`$ is the bound of 3.3 times $`\max_c \gamma_c^2`$ (8 for TV, 11.37 for TGV, where every $`\gamma_c`$ is 1) and $`\vartheta = 0.99`$; with an $`L^2`$ below $`\|K\|^2`$ the condition above need not hold, nor the convergence.

**The ratio.** For the averages $`Z^N, Y^N`$ of the first $`N`$ iterates, Theorem 1 of Chambolle and Pock bounds the gap at a saddle point $`(z^\ast, y^\ast)`$:

```math
\mathcal{L}(Z^N, y^\ast) - \mathcal{L}(z^\ast, Y^N) \le \frac{1}{N}
\Bigl(\frac{\|z^\ast - z^0\|^2}{2\tau} + \frac{\|y^\ast - y^0\|^2}{2\sigma}\Bigr)
= \frac{L}{2N\sqrt{\vartheta}} \Bigl(\frac{\|z^\ast - z^0\|^2}{\sqrt{\kappa}}
+ \|y^\ast - y^0\|^2 \sqrt{\kappa}\Bigr),
```

with $`\mathcal{L}(z, y) = \langle K z, y \rangle + G(z) - F^\ast(y)`$. The bound is least at

```math
\kappa^\ast = \frac{\|z^\ast - z^0\|^2}{\|y^\ast - y^0\|^2}:
```

the ratio is that of squared distances, of the primal start from the solution (in grey levels, and grey levels per sample for $`w`$) over the dual one's (in units of $`\alpha`$). Neither is known before solving, and the bound is far from tight: on the tuning images, under the former data term (6.5), $`\kappa^\ast`$ taken from the last points of long runs was 2 to 540 for TV and 150 to 2900 for TGV, while the ratios that brought the gap down fastest were 10 to 30 for TV and 3 to 10 for TGV; under that of 4.1 they are 3 to 10 for both, the smaller for the smaller gaps. The default ratio (6.5) is the one measured to stop soonest.

**Start.** By default $`x`$ is the decoder of the data term's centres (2.3; the plain decoder with the middles; with several components, $`\nu_c^{-1} A_c^\top \hat c_c`$ for each, the inverse DCT of its centres repeated over its cells, and $`2^{b-1}`$ beyond its blocks, 128 of 8 bits), $`w = \nabla x`$, and the dual variables are 0. Any start can be given instead: its coefficients are clipped to their intervals, and its $`p`$ and $`r`$ projected onto their balls. (Starting $`w`$ at 0 puts it 3 to 10 times nearer the solution's $`w`$, which is small across the jumps of the picture, and divides the bound's $`\kappa^\ast`$ by 10 to 100. On two tuning files the gap then fell no faster with the ratios 300 to 3000, and with the default ratio 3 at most 15 per cent sooner on one file and no sooner on the other.)

Every $`\tilde x`$ is an output of $`\mathrm{prox}_{\tau G}`$, and so lies in $`\mathcal{C}`$, and every $`\tilde p`$ (and $`\tilde r`$) in its ball. With $`\rho \gt 1`$ the relaxed $`x`$ and $`p`$ need not: what is recorded, what the gap is taken at, and the result are therefore the tilde points. The coefficients $`\zeta`$ of the last $`\tilde x`$ are kept: the result is $`D^\top \zeta`$, whose coefficients are $`\zeta`$ to rounding error.

**What else was tried.** Diagonal preconditioning (Pock and Chambolle) takes a step for each variable from the sums of the absolute values of $`K`$'s rows and columns. For TGV's $`K`$ (with the off-diagonal of $`r`$ scaled by $`\sqrt 2`$, where its norm counts it twice) those are about 4 for $`x`$, $`3 + \sqrt 2`$ for $`w`$, 3 for $`p`$ and $`2 \sqrt 2`$ for $`r`$: nearly the same step for every block, and so nearly the method above with a ratio of about 0.7, which is less than the one chosen. Adaptive steps (Goldstein, Li and Yuan), which change the ratio to keep the primal and dual residuals of an iteration in proportion to one another, drove it to 0.08 to 2 with the proportions 1 and 3, and kept it near where it started with 0.3; on three tuning files none of them brought the gap down faster than the fixed ratio. Starting TGV from TV's solution, with $`w = 0`$ and TV's $`p`$, was no faster either: TV's solution is another picture than TGV's. (`experiments/results/phase2-solver.md`.)

### 5.1 The layout of the solvers

*Implemented in `planar`, `sweep`, `kernels` and `records`.*

The iterations compute the formulas above, operation for operation and each rounded as it is written; what the layout changes is the order in which the samples are visited and where they lie in memory.

**The planes.** The canvas is cut into MCUs of $`R \times P`$ samples, $`P = 8a`$ and $`R = 8b`$ for the largest ratios $`a`$ across and $`b`$ down of the components' cells (1.3), so that every component's blocks tile an MCU, and the canvas is $`M`$ MCUs across. A row of the canvas holds its $`W = P M`$ samples as $`P`$ planes of $`M`$: column $`c`$ at $`(c \bmod P)\, M + \lfloor c / P \rfloor`$. The same column of every MCU is then one stream, and so is the same coefficient of every block of a component at the same place in its MCU: for a component of $`P_c = P / a_c`$ columns in an MCU, coefficient $`(v, u)`$ of block $`h m + t`$ of a block row ($`h = P_c / 8`$ blocks across an MCU, $`t \lt h`$) is at $`(v P_c + 8 t + u)\, M + m`$ in the block row. An 8-point transform of eight such streams, a proximal map, a step with the differences it takes and the squares of its projection (of coupled channels added channel after channel, in their order, the last channel's loop making the sums the scales) and a projection are each one loop over the MCUs, the same operation on neighbouring values, which the compiler makes vector code of the processor's width; a channel's own projection is taken, and its dual relaxed, in the loop of its step. The next sample across is in the next plane at the same MCU, and after the last plane in the first plane at the next MCU.

**The sweep.** An iteration is one pass over the canvas, band of $`R`$ rows by band. For each band, the primal step: $`x + \tau \gamma\, \mathrm{div}\, p`$ row by row, and the proximal map of $`G`$ block row by block row, the DCT down the columns of every plane at once, then along the rows of each set of blocks, the map, and back. Then the dual steps and the relaxation of the band before, row by row, whose last row's forward differences down need the first row of the new band's $`\tilde x`$; for TGV, each row's step of $`w`$ first, which needs $`p`$ and the differences of $`r`$ down to the row below, as they were, and then its $`\bar w`$, whose backward differences need the row above. A row of $`x`$ is relaxed where its $`\bar x`$ is made, and of $`w`$ in its step, where each is read last. Two bands of $`\tilde x`$ are kept; the point is read and written once in an iteration, and the outputs of the proximal steps are written out where a record takes them.

**Strips.** Several threads sweep at once, each a strip of whole bands from the top, in the order above. A strip reads its neighbours' rows only as they were when the iteration began, which each strip copies out first: the strip above's last row of $`p`$ (and for TGV of $`w`$ and $`r`$, from which the strip makes that row's $`\tilde w`$ and $`\bar w`$ as the strip above does) and the strip below's first row of $`r`$. The strip below gives its first row of $`\bar x`$ once its first band has it, which the strip above's last row takes. Every value is then computed from the same values by the same operations as by one sweep, so that the result is the same, to the last bit, whatever the strips. A strip copies out again only once its neighbours have begun the iteration after the one that read it.

**The records.** The values of 6 are computed in the same layout from those outputs, row by row, their sums in the order of Arithmetic, which differs from that of the natural layout: the two agree within the bounds of their rounding. On several threads, the threads take a record's rows at once, in parts of whole bands, each row's terms on one thread, and the rows' sums are added in the order of the rows: the values are the same, to the last bit, whatever the threads.

## 6. When to stop: duality gaps

*Implemented in `frames` and `pdhg`.*

The dual of $`\min F(Kz) + G(z)`$ is $`\max_y -F^\ast(y) - G^\ast(-K^\top y)`$. For any feasible pair, the gap $`P(z) - D(y) \ge P(z) - P^\ast \ge 0`$ bounds how far $`z`$ is from the least value, and it is 0 at a saddle point.

### 6.1 Total variation: in closed form

$`-K^\top p = \mathrm{div}\, p`$, and every iterate has $`|p| \le \alpha`$, so

```math
\mathrm{gap}(x, p) = \alpha \|\nabla x\|_{2,1} + G(x) + G^\ast(\mathrm{div}\, p),
```

with $`G^\ast`$ of 4.1: finite, and in closed form.

### 6.2 TGV: a feasible dual

Here $`-K^\top(p, r) = (\mathrm{div}\, p,\ p + \mathrm{div}_2 r)`$, and $`G`$ does not depend on $`w`$, so the dual is finite only where $`p = -\mathrm{div}_2 r`$: at the iterates of the method it is $`-\infty`$, and the gap $`+\infty`$. The pair is made feasible by scaling:

```math
\theta = \min\Bigl(1,\ \frac{\alpha_1}{\max_{i,j} |(\mathrm{div}_2 r)_{i,j}|}\Bigr), \qquad
\tilde r = \theta r, \qquad \tilde p = -\mathrm{div}_2 \tilde r.
```

Then $`|\tilde p| \le \alpha_1`$, $`|\tilde r|_F \le \alpha_0`$ and $`\tilde p + \mathrm{div}_2 \tilde r = 0`$, so

```math
\mathrm{gap}(x, w, r) = P(x, w) + G^\ast(\mathrm{div}\, \tilde p)
= P(x, w) + G^\ast(-\mathrm{div}\, \mathrm{div}_2 \tilde r)
```

is an upper bound of $`P(x, w) - P^\ast`$. At a saddle point $`p = -\mathrm{div}_2 r`$ already, $`\theta = 1`$, and the gap is 0.

### 6.3 TGV: a partial gap

The gap of Chambolle and Pock restricted to a bounded set, $`\mathcal{G}_B = \sup_{y} L(z, y) - \inf_{z' \in B} L(z', y)`$ with $`L(z, y) = \langle K z, y \rangle + G(z) - F^\ast(y)`$, bounds $`P(z) - P^\ast`$ when $`B`$ contains the primal part of a saddle point. With $`B = \{(x, w) : |w_{i,j}| \le \varrho\}`$,

```math
\mathcal{G}_B(x, w, p, r) = P(x, w) + G^\ast(\mathrm{div}\, p)
+ \varrho\, \|p + \mathrm{div}_2 r\|_{2,1}.
```

It needs no change of the iterates, but only holds for a $`\varrho`$ at least as large as the solution's $`w`$, which is not known beforehand.

### 6.4 When the solvers stop

A solver takes the gap of its start (iteration 0), every few iterations after it (ten by default), and after its last iteration; where it takes it only after the last, not of the start. Each is a record of the tilde point of its iteration (5), the start's being the start itself. The solver stops at the first record where one of the following holds, each tolerance of 0 turning its test off; or else after the most iterations allowed (6.5).

- The gap per sample is at most a tolerance $`\varepsilon`$ (by default that of 6.5).
- The gap is at most $`\varepsilon_{\mathrm{rel}} P(z)`$, which bounds $`(P(z) - P^\ast) / P(z)`$ by $`\varepsilon_{\mathrm{rel}}`$ ($`P \ge 0`$). Off by default.
- For TGV, the partial gap of 6.3 per sample is at most its own tolerance. It bounds how far $`P`$ is from $`P^\ast`$ only if its radius $`\varrho`$ is at least the solution's largest $`|w|`$. Off by default.

The gaps are sums over the canvas. They are divided by its number of samples, that of all the channels ($`C H W`$ for $`C`$ channels), so that the tolerance is in the units of the objective per sample and does not depend on the size of the picture.

A gap bounds how far the objective is above its least value, not how far the iterate is from the point where it is least. $`P`$ is strongly convex only in the AC coefficients (and in DC where $`\omega_{\mathrm{DC}} \gt 0`$, as by default, which the bound below leaves out), with the modulus $`\mu \omega_k = \mu / Q_k^2`$ (4.1): with $`c^\ast`$ the least point, $`0 \in \partial P(c^\ast)`$ gives $`P(c) - P^\ast \ge \frac{\mu}{2} \sum_{k\ \mathrm{AC}} \omega_k (c_k - c^\ast_k)^2`$, and so a gap of $`\varepsilon`$ per sample bounds

```math
\frac{1}{N} \sum_{k\ \mathrm{AC}} \Bigl(\frac{c_k - c^\ast_k}{Q_k}\Bigr)^2 \le \frac{2 \varepsilon}{\mu}.
```

At $`\varepsilon = 10^{-2}`$ and the former default $`\mu = 10^{-3}`$ that allows the coefficients $`\sqrt{20} \approx 4.5`$ steps from the least point on average: more than their intervals are wide. The least point is unique in its AC coefficients, but the objective was almost flat around it: on the tuning images, the iterates of TV still moved by hundredths to tenths of a grey level (RMS) thousands of iterations after the objective, and the PSNR of the result, had settled. The tolerance is therefore chosen by how much stopping changes the result. With $`\mu`$ by the rule of 4.1, about 80 at the quality 90 and 1000 at 10 (libjpeg's luminance tables), the bound is 300 to 1000 times smaller.

For the same reason what stopping at a gap leaves depends on the path the iterates took, and not on the gap alone. Under the former data term, stopped at a gap per sample of $`2 \cdot 10^{-4}`$, a few tuning files still differed from a much longer run by 0.010 to 0.014 dB of PSNR, whatever the ratio of the steps and the relaxation, and smaller tolerances brought that largest difference down only slowly; under that of 4.1, a few synthetic colour files differ by some hundredths of a dB at the tolerances of 6.5. A bound on every file, at that precision, is not what a gap can give. The criterion is therefore on the distribution of the differences over the files, in its median and its 90th percentile, and the largest difference is reported.

### 6.5 The defaults

*In `pdhg` (`TV_RATIO`, `TV_RELAXATION`, `TV_TOLERANCE`, `TV_ITERATIONS`, and those of TGV), chosen on the tuning images with the data term of 4.1 (`experiments/results/phase2-stops.md`).*

Stopping where the gap per sample first falls within a tolerance changes the result, against the last point of a longer run on another path ($`\tau / \sigma = 3`$, $`\rho = 1.5`$, until a gap per sample of $`2 \cdot 10^{-6}`$ for TV and $`10^{-4}`$ for TGV, or for 8000 iterations). A tolerance is accepted when, over the tuning files, the change of the PSNR of the binary64 result is at most 0.001 dB in the median and 0.005 dB in the 90th percentile, and that of the SSIM of its 8-bit samples at most $`10^{-5}`$ and $`5 \cdot 10^{-5}`$; when every file reaches it; and when the longer runs can tell it, their median last gap per sample being at most a tenth of it. For each ratio of the steps and relaxation, the tolerance is the largest accepted one whose smaller ones are accepted too; the pair is the one that then stops the files in the fewest iterations in all; and the most iterations allowed is twice the most a tuning file took, rounded up to 1, 2 or 5 times a power of ten.

The files are, of each of four sets (the synthetic greyscale images, the photographs in grey, and the synthetic and the photographed colour images in 4:2:0 and 4:4:4), four images at the qualities 10, 50 and 90: 48 files, and for TGV two of the images of each set, 24 files. The gap per sample of colour files is the partial gap of 6.6 where samples are free. The ratios tried are those that reached the tolerances soonest on two other files of each set, among 3 to 100 for TV and 1 to 30 for TGV with $`\rho = 1.9`$: 3 and 10 for both.

| | $`\tau / \sigma`$ | $`\rho`$ | gap per sample | most iterations |
|---|---|---|---|---|
| TV | 10 | 1.9 | $`2 \cdot 10^{-4}`$ | 5000 |
| TGV | 3 | 1.9 | $`2 \cdot 10^{-3}`$ | 10000 |

TV at these defaults stopped the files after 30 to 1660 iterations (median 575; by set, from 130 for the photographs in grey to 800 for the synthetic greyscale images). Its PSNR changed by 0.0001 dB in the median, 0.0027 dB in the 90th percentile and 0.049 dB at most, and its SSIM by $`1.3 \cdot 10^{-6}`$, $`8.3 \cdot 10^{-6}`$ and $`1.7 \cdot 10^{-4}`$. TGV stopped them after 330 to 2780 iterations (median 1965), with changes of 0.0002, 0.0047 and 0.093 dB, and $`5.8 \cdot 10^{-6}`$, $`1.8 \cdot 10^{-5}`$ and $`3.4 \cdot 10^{-5}`$. The longer runs told the tolerances from $`2 \cdot 10^{-5}`$ for TV and $`1.9 \cdot 10^{-3}`$ for TGV. The synthetic colour images are where stopping changes most: their own 90th percentile is 0.028 dB for TV and 0.051 dB for TGV, where that of the other sets is 0.0033 dB or less.

These were chosen again when flat blocks came to weigh a tenth of the others by default (4.1). The defaults before, chosen by the same criterion when every block weighed alike, were $`\tau / \sigma = 10`$, $`\rho = 1.9`$, $`5 \cdot 10^{-4}`$ and 2000 iterations for TV, and 3, 1.9, $`5 \cdot 10^{-3}`$ and 5000 for TGV. With the flat blocks they changed the PSNR by 0.0057 and 0.0083 dB in the 90th percentile, more than the criterion allows: in a flat block the modulus of 6.4 is a tenth, and the same gap leaves the coefficients further from the least point. The tolerances above take about twice the iterations (in the median, TV 575 against 265, TGV 1965 against 1075); the ratios that reached each tolerance soonest are those of before.

The defaults before those, chosen with an earlier data term ($`\mu = 10^{-3}`$, the MMSE centres, DC unweighted) on the synthetic greyscale images (`experiments/results/phase2-solver.md`), were $`\tau / \sigma = 30`$, $`\rho = 1.9`$, $`2 \cdot 10^{-4}`$ and 20000 iterations for TV, and 10, 1.9, $`10^{-2}`$ and 10000 for TGV, which met no tolerance that its longer runs told.

These are for $`\alpha = 1`$ (for TGV $`\alpha_1 = 1`$, with $`\alpha_0 = 2 \alpha_1`$). The dual variables are in units of $`\alpha`$ and the objective scales with it, so with another weight the ratio is divided by $`\alpha^2`$ and the tolerance multiplied by $`\alpha`$, unless that scaling is turned off. They are for samples of 8 bits, too. The primal variables are in the units of the samples, the ratio is that of squared distances of the primal over the dual (5), and the objective, its gap and the partial gap of TGV scale with the samples: of a file of $`b`$ bits, with $`\psi = (2^b - 1) / 255`$, the ratio is multiplied by $`\psi^2`$ and the tolerances by $`\psi`$, with the weight's scaling by $`\psi^2 / \alpha^2`$ and $`\psi \alpha`$, and that scaling is turned off with it. Neither applies to a ratio or a tolerance that is given.

### 6.6 Several components: free samples

With free samples (1.3), $`G^\ast`$ is $`+\infty`$ off the range of $`A^\top`$ (4.4), and so is the gap at the iterates, where $`\xi = -K^\top y`$ has deviations within the cells, or samples beyond the blocks, that are not 0. The partial gap of 6.3 bounds $`P - P^\ast`$ instead, over the set

```math
B_R = \bigl\{x : |(x_c - \Pi_c x_c - m_c)_{i,j}| \le R \text{ for every } c, i, j\bigr\},
```

where $`m_c`$ is $`2^{b-1}`$ beyond the blocks of component $`c`$ (128 of 8 bits) and 0 within them: every deviation from the mean of a cell is at most $`R`$, and every sample beyond the blocks within $`R`$ of $`2^{b-1}`$. With $`\zeta_c = \xi_c - \Pi_c \xi_c`$,

```math
\langle \xi_c, x_c \rangle = \langle \Pi_c \xi_c, \Pi_c x_c \rangle
+ \langle \zeta_c, x_c - \Pi_c x_c \rangle.
```

$`G_c`$ depends on $`\Pi_c x_c`$ alone, and the first part gives $`g_c^\ast(\nu_c^{-1} A_c \xi_c)`$, as in 4.4. The second is at most $`\langle \zeta_c, m_c \rangle + R \|\zeta_c\|_1`$ over the box, which holds the deviations of $`B_R`$ (and more: those of a cell have the sum 0). So

```math
\mathrm{gap}_R = P(x) + \sum_c \Bigl( g_c^\ast\bigl(\nu_c^{-1} A_c \xi_c\bigr)
+ \langle \zeta_c, m_c \rangle + R\, \|\zeta_c\|_1 \Bigr)
```

is at least $`P(x) - P^\ast`$ when a solution lies in $`B_R`$. For TV, $`\xi_c = \gamma_c\, \mathrm{div}\, p_c`$. For TGV, $`\xi`$ is that of the feasible dual of 6.2, $`\xi_c = -\gamma_c\, \mathrm{div}\, \mathrm{div}_2 \tilde r_c`$, with $`\theta`$ taken over the norm of 4.4; the partial gap of 6.3 takes $`\xi_c = \gamma_c\, \mathrm{div}\, p_c`$ instead, and adds $`\varrho \sum_c \gamma_c \|p_c + \mathrm{div}_2 r_c\|_{2,1}`$ for $`|(w_c)_{i,j}| \le \varrho`$. At a saddle point, $`-K^\top y^\ast`$ lies in $`\partial G(x^\ast)`$, which is in the range of $`A^\top`$: $`\zeta = 0`$, and the gap is 0 whatever $`R`$ is. Where nothing is free, $`\zeta = 0`$, and this is the gap of 6.1 and 6.2.

$`R`$ is $`2^b - 1`$ by default, 255 of 8 bits. A solution whose samples lie within $`[0, 2^b - 1]`$ is in $`B_R`$ with that $`R`$: its deviations within cells are at most $`R (1 - 1/n_c)`$, and its samples beyond the blocks within $`2^{b-1}`$ of $`2^{b-1}`$. Nothing keeps the solution within $`[0, 2^b - 1]`$, and the gap bounds the distance from the least value only as far as it does.

## 7. A subgradient method of jpeg2png's kind

*Implemented in `subgradient`, to compare with.*

jpeg2png minimizes a non-smooth objective within $`\mathcal{C}`$ by normalized subgradient steps, a step length that falls as $`1/\sqrt{n}`$, and the extrapolation of FISTA. The same scheme, applied to the objective $`P`$ of 4.2, with a step $`\eta`$ and a decay $`\beta`$:

```math
\begin{aligned}
g &= -\alpha \mathrm{div}\bigl(\nabla y / |\nabla y|\bigr) + D^\top \bigl(m\, (D y - \hat c) + \lambda\, s\bigr)
&& (\text{0 where } \nabla y = 0), \\
x^{n+1} &= P_{\mathcal{C}}\bigl(y^n - h_n\, g / \|g\|\bigr), \qquad h_n = \frac{\eta \sqrt{N}}{(1 + n)^\beta}, \\
t_{n+1} &= \tfrac12 \bigl(1 + \sqrt{1 + 4 t_n^2}\bigr), \qquad
y^{n+1} = x^{n+1} + \frac{t_n - 1}{t_{n+1}} \bigl(x^{n+1} - x^n\bigr),
\end{aligned}
```

from $`y^0 = x^0`$ and $`t_0 = 1`$, where $`N`$ is the number of samples, so that the first step moves a sample by $`\eta`$ grey levels on average (root mean square). $`m`$ is the weight of each coefficient of 4.1 ($`m_{b,k}`$, in a flat block its own), and where the slack has a price, $`\lambda`$ that of each frequency and $`s_k`$ 1 where $`(D y)_k`$ lies above the file's own interval, $`-1`$ below it and 0 within it ($`\lambda s = 0`$ without a price). By default $`\eta = \beta = \tfrac12`$ and the extrapolation is on; without it, $`y^{n+1} = x^{n+1}`$. $`g`$ is a subgradient of $`P - \iota_{\mathcal{C}}`$. Where $`g = 0`$ there is no direction to step along, and the method stops there (stationary). It records the primal value $`P(x^n)`$, its data term at the coefficients of the projection, of the start, of every few iterates (each by default) and of the last, and no dual value. The scheme has no convergence guarantee and no measure of how far it is from the least value.

Nor is its direction continuous. Where $`\nabla y = 0`$ the term of the total variation is 0, and where a rounding leaves a difference in the last bits it is a vector of length 1, which the division by $`\|g\|`$ carries to every sample. Two computations that round apart (the two implementations, say) take the same first step and part from the second on a picture with flat parts, by grey levels rather than by roundings: on a chart of 381 × 509 samples, after the first iteration 25930 samples had a gradient of 0 in one and not in the other, and after the second the two differed by 2.3 levels at the most. The conformance case of the method (9) is one where they do not part.

## 8. Colour

*Implemented in `colour`.*

A file in YCbCr is solved in YCbCr (4.4), and its result is the RGB that the conversion of JFIF (ITU-T T.871) gives of the solution. With $`K_R = 0.299`$, $`K_B = 0.114`$ and $`K_G = 1 - K_R - K_B = 0.587`$, the YCbCr of JFIF is, the chroma centred on $`2^{b-1}`$ (128 of 8 bits, as T.871 has it, and 2048 of 12, as libjpeg has it),

```math
Y = K_R R + K_G G + K_B B, \qquad C_B = 2^{b-1} + \frac{B - Y}{2 (1 - K_B)}, \qquad
C_R = 2^{b-1} + \frac{R - Y}{2 (1 - K_R)},
```

and its exact inverse is

```math
R = Y + \tfrac{701}{500} (C_R - 2^{b-1}), \qquad B = Y + \tfrac{443}{250} (C_B - 2^{b-1}), \qquad
G = Y - \tfrac{25251}{73375} (C_B - 2^{b-1}) - \tfrac{209599}{293500} (C_R - 2^{b-1}),
```

the rationals being $`2 (1 - K_R) = 1.402`$, $`2 (1 - K_B) = 1.772`$, $`2 K_B (1 - K_B) / K_G`$ and $`2 K_R (1 - K_R) / K_G`$. T.871 gives the last two to six digits, 0.344136 and 0.714136. Those are off by $`2.9 \cdot 10^{-7}`$, which moves $`G`$ by up to $`7 \cdot 10^{-5}`$, and the DC coefficient of a block converted back by up to $`3 \cdot 10^{-4}`$: more than $`10^{-4} Q`$ where $`Q \le 3`$. The rationals, rounded to the nearest doubles, leave only rounding.

**The result.** It is computed in binary64, in the order

```math
R = Y + c_R (C_R - 2^{b-1}), \qquad B = Y + c_B (C_B - 2^{b-1}), \qquad
G = \bigl(Y - c_{GB} (C_B - 2^{b-1})\bigr) - c_{GR} (C_R - 2^{b-1}),
```

where $`c_R`$, $`c_B`$, $`c_{GB}`$ and $`c_{GR}`$ are the doubles nearest to the four rationals, from the solution's canvas cut to the picture. Each product may be fused with the sum or difference that takes it (Arithmetic). The result is these values themselves: it is neither rounded nor clamped, and a file of binary64 samples holds them to the last bit. Output of 8 or 16 bits dithers them, or rounds them to the nearest, halves away from 0, and clamps them (10). The YCbCr of the solution can be written instead, in binary64: the canvas itself, cut to the picture.

libjpeg's decoder clamps Y, Cb and Cr to 0 to $`2^b - 1`$ before it converts them; here nothing is clamped before the conversion, and 8- or 16-bit output clamps the RGB alone. Where a sample of Y overshoots $`2^b - 1`$ and its chroma is not neutral, the two differ by more than rounding.

A file in RGB (Adobe's, without a transform) is solved in R, G and B, and its result is the canvas itself.

**Four components.** A file of four components is in CMYK, or in YCCK where Adobe's marker gives the transform 2: the Y, Cb and Cr of the complements of C, M and Y, and K. A file with Adobe's marker holds the complements of the inks, $`2^b - 1`$ less each, as Adobe's applications write them, 0 for full ink; a file of four components without it holds the inks themselves. A file in CMYK is solved in its four components, as one in RGB is, and a file in YCCK in Y, Cb, Cr and K, with Cb and Cr weighted as the chroma of YCbCr (4.1). The result is the inks. Of CMYK it is the canvas, each sample $`x`$ taken as $`(2^b - 1) - x`$ where Adobe's marker is; of YCCK, C, M and Y are the R, G and B that the conversion above gives of the solution's Y, Cb and Cr, the complements of the complements, and K is $`(2^b - 1) - x`$ of the solution's K. Each complement rounds once in binary64, and the result is these values themselves. It is written as a TIFF of separated inks with the file's ICC profile, and not as PNG or PNM, which hold no inks: what colour the inks make is the profile's to say.

**Going back.** In the same way, the YCbCr of an RGB picture is $`Y = (k_R R + k_G G) + k_B B`$, $`C_B = 2^{b-1} + k_{CB} (B - Y)`$ and $`C_R = 2^{b-1} + k_{CR} (R - Y)`$, with the doubles nearest to $`K_R`$, $`K_G`$, $`K_B`$, $`1 / 1.772 = 250 / 443`$ and $`1 / 1.402 = 500 / 701`$. The RGB result converted back is the solution to within rounding, and its coefficients are within their intervals to within rounding (the tests bound both).

## 9. Agreement between implementations

*Checked by the conformance cases, `conformance/cases/`, whose tolerances `conformance/bounds.py` computes.*

Implementations that compute this document's formulas, with the freedom that Arithmetic leaves them, differ only by rounding. A conformance case is a quantized picture (one component, or three in 4:2:0, 4:2:2 or 4:4:4, in YCbCr or in RGB) and the options of its reconstruction, with what the reference of the cases made of it: the implementation in Python that came first, which was removed once the one in Rust reproduced the cases. An implementation reproduces the case when what is rational agrees to the last bit and the rest lies within the case's tolerances, which bound the rounding of both implementations: of the reference's, from the magnitudes of the values it computed, which the case keeps; and of any implementation that computes each value with the roundings counted below, from the same magnitudes.

Here $`u = 2^{-53}`$ and $`\gamma_k = k u / (1 - k u)`$, the relative bound of $`k`$ roundings: a sum of $`k + 1`$ terms, computed in any order, with its products fused or not, lies within $`\gamma_k`$ times the sum of its terms' magnitudes of its value (Higham). Norms are Euclidean, over every entry of a field, a tensor's off-diagonal entry counted twice (3.2); a component's samples and coefficients count $`n_c`$ times, as many as the samples of the canvas that each stands for (1.3), so that their norms are those of the canvas.

### 9.1 The iterations' metric

Write $`s = (z, y)`$ for a state of the method of 5, $`z = x`$ and $`y = p`$ for TV, $`z = (x, w)`$ and $`y = (p, r)`$ for TGV; $`T`$ for the map that takes a state to its tilde point, and $`T_\rho = \rho T + (1 - \rho) I`$ for an iteration. Let $`\eta`$ be $`\sigma \tau`$ times the bound of $`\|K\|^2`$ of 3.3 (8, or $`\tfrac12 (17 + \sqrt{33})`$ for TGV, times $`\max_c \gamma_c^2`$): the product $`\vartheta`$ of 5, to the rounding of the steps, where $`L^2`$ is that bound, as it is by default. The cases compute it from their steps exactly, and round it up. With $`\eta \lt 1`$,

```math
M = \begin{pmatrix} I/\tau & -K^\top \\ -K & I/\sigma \end{pmatrix}
```

is positive definite, and the tilde point solves $`0 \in B(Ts) + M(Ts - s)`$ for the maximal monotone $`B = \begin{pmatrix} \partial G & K^\top \\ -K & \partial F^\ast \end{pmatrix}`$, so that $`T = (M + B)^{-1} M`$ is firmly nonexpansive in the norm $`\|s\|_M^2 = \langle s, M s \rangle`$ (He and Yuan; Condat), and $`T_\rho`$, for $`0 \lt \rho \lt 2`$, nonexpansive.

With $`a = \|z\| / \sqrt\tau`$ and $`b = \|y\| / \sqrt\sigma`$, $`|2 \langle K z, y \rangle| \le 2 \sqrt\eta\, a b`$, so $`\|(z, y)\|_M^2 \le a^2 + b^2 + 2 \sqrt\eta\, a b`$. The least of $`\|(z, y)\|_M^2`$ over $`y`$ for a given $`z`$ is at $`y = \sigma K z`$, where it is $`\|z\|^2 / \tau - \sigma \|K z\|^2 \ge (1 - \eta) \|z\|^2 / \tau`$; and alike over $`z`$. So

```math
\|z\|^2 \le \frac{\tau\, \|(z, y)\|_M^2}{1 - \eta}, \qquad
\|y\|^2 \le \frac{\sigma\, \|(z, y)\|_M^2}{1 - \eta}.
```

Two implementations compute $`\hat s_{n+1} = T_\rho(\hat s_n) + e_n`$, each with its own local errors $`e_n`$ (9.3). As $`T_\rho`$ is nonexpansive, the distance of their states, $`E_n = \|\hat s^A_n - \hat s^R_n\|_M`$, grows at each iteration by at most the local errors of both; and that of the tilde points of iteration $`n`$, computed from the states after $`n - 1`$, is at most $`F_n = E_{n-1}`$ plus the tilde points' local errors:

```math
E_n \le E_0 + \sum_{k < n} \bigl(\|e^A_k\|_M + \|e^R_k\|_M\bigr), \qquad
\|\tilde x^A_n - \tilde x^R_n\|^2 + \|\tilde w^A_n - \tilde w^R_n\|^2
\le \frac{\tau F_n^2}{1 - \eta}.
```

The canvas after the last iteration is compared within this bound. It grows with the iterations linearly, as rounding errors that all fell the same way would, its local errors are those of the worst of rounding, and the last conversion multiplies it by $`1 / \sqrt{1 - \eta}`$, 10 for the default product: on the cases, the tolerance after 40 to 200 iterations is $`4 \times 10^4`$ to $`3 \times 10^5`$ times the distance measured between the Rust and the Python implementations. One iteration is compared more closely.

### 9.2 What agrees exactly, and the start

What is rational is the same in every implementation (Arithmetic), and the cases compare it to the last bit: the ends of the intervals; the weights of the data term, $`\mu \omega_k`$, with $`\mu`$ given or following the quantization with the power 1 (4.1; in the chroma, the scale times $`\chi`$ first); and the steps $`\tau = \sqrt{\kappa \vartheta / L^2}`$ and $`\sigma = \sqrt{\vartheta / (\kappa L^2)}`$, each computed in that order, with correctly rounded operations, from the same ratio, product and $`L^2`$.

The MMSE centres (2.2) take logarithms and exponentials, and differ. An implementation's scale lies within $`16u`$ of $`\beta^\ast`$, relatively, and its $`\delta / Q`$ within $`16u`$ of the exact value at the $`\rho`$ it is given (its tests check both against references of 60 digits); given its scale, its centre then lies within $`(2|q| + 17)\, u Q`$ of the mean of the bin at that scale, from the rounding of $`\rho = Q / \beta`$, of $`|q| - \delta / Q`$ and of the product with $`Q`$. The scale's own error moves $`\rho`$ by $`16u`$ of it, relatively, and $`\delta / Q`$ by at most $`16u \sup_\rho \rho\, \delta'(\rho)`$, where $`\rho\, \delta'(\rho)`$ is at most 0.1743 (at $`\rho \approx 3.82`$): by less than $`3u`$. A conforming implementation's centres are therefore within $`(2|q| + 20)\, u Q`$ of the exact means of their bins, which the cases hold in decimals of 60 digits, and which they compare the centres with; the centres of DC, of the level 0 and the middles are exact. The reference's centres enter the bounds by their distances from the exact means, computed exactly.

The start is $`x^0 = \nu_c^{-1} A_c^\top \mathrm{clip}(\hat c)`$ (5), and for TGV $`w^0 = \nabla x^0`$. The two implementations' starts differ by at most

```math
\|x^{0,A} - x^{0,R}\| \le \sum_{I = A, R} \Bigl( \epsilon_I\,
\bigl\| |C|^\top\, |\mathrm{clip}(\hat c)|\, |C| \bigr\|
+ \bigl\| \hat c^I - \hat c^\ast \bigr\| \Bigr),
```

with $`\epsilon_I`$ the implementation's bound of the inverse DCT (9.3), $`\hat c^\ast`$ the exact means and the norms over every block of every component; $`\nabla`$ adds $`\sqrt 8`$ times that, and the rounding of its differences, $`u \|\nabla x^0\|`$. The MMSE decoder (2.3), $`x^0`$ with the MMSE centres, is compared within this bound.

### 9.3 One iteration

Each value of an iteration is computed with at most the roundings counted here, in any order, with products fused with the sums that take them or not. The local error of a value is its distance from what the exact map gives from the same computed input. With $`S_f`$ the sum of the magnitudes of the terms of $`f`$ at a sample, and $`n`$ the samples of a cell:

- $`v = x + \tau \gamma\, \mathrm{div}\, p`$: within $`u |x| + \gamma_6\, \tau\gamma\, S_{\mathrm{div}\, p}`$ (three roundings in the divergence, one in each product and one in the sum).
- The means $`\bar v`$ of the cells: within $`\gamma_{n-1}`$ times the means of $`|v|`$.
- The DCT of a block $`X`$: within $`\epsilon\, |C|\, |X|\, |C|^\top`$, and the inverse within $`\epsilon\, |C|^\top |Z|\, |C|`$. By the even and odd halves of 1.1, $`\epsilon_A = \gamma_6 (2 + \gamma_6)`$; as products with the basis whose eight terms are added in any order, as the reference computes them, $`\epsilon_R = \gamma_9 (2 + \gamma_9)`$, the basis within $`u`$.
- The proximal map of a coefficient (4.1), with $`t = (\tau / n)\, \mu\omega`$ and, where the slack has a cost, the shrink $`h = (\tau / n)\, \lambda / (1 + t)`$: within $`\gamma_8\, \phi`$, $`\phi = (|e| + t |\hat c|) / (1 + t) + h`$; the centre's own error adds $`t\, |\hat c - \hat c^\ast| / (1 + t)`$.
- Where cells have several samples, the change $`D^\top \zeta - \bar v`$ and its sum with $`v`$: within $`u\, (|D^\top \zeta - \bar v| + |\tilde x|)`$.

The proximal map of $`G`$ is 1-Lipschitz, and so is its map of the coefficients from the means, so that the coefficients $`\zeta`$ lie within the error of $`v`$ and

```math
\epsilon\, \| |C|\, |\bar v|\, |C|^\top \| + \gamma_8 \|\phi\|
+ \Bigl\| \frac{t\, |\hat c - \hat c^\ast|}{1 + t} \Bigr\| + 2 \gamma_{n-1} \|\overline{|v|}\|
```

of the exact map's, and $`\tilde x`$ within that, $`\epsilon\, \| |C|^\top |\zeta|\, |C| \|`$ and $`u`$ times the norm of the magnitudes of the last item (the means' error counts twice: through the map, and in the change). For TV, $`\tilde p`$ then lies within

```math
2 \sigma\gamma \sqrt 8\, e_{\tilde x} + \sqrt 8\, u\, \|\sigma\gamma\, |\bar x|\|
+ u\, \|a\| + \gamma_3\, \|\sigma\gamma\, |\nabla \bar x|\| + \gamma_{k+4}\, \|\tilde p\|
```

of its exact value, with $`\bar x = 2 \tilde x - x`$ and $`a`$ the ascent before its projection: $`\tilde x`$'s error through the gradient ($`\|\nabla\| \le \sqrt 8`$), the rounding of $`\bar x`$ and of the sum with $`p`$, that of the difference and the two products, and that of the projection onto a ball whose squared norm adds $`k`$ terms ($`2C`$ coupled, 2 apart): the norm, the radius's quotient by it, and the entries' products by that. For TGV, $`\tilde w = w + \tau\gamma (p + \mathrm{div}_2 r)`$ lies within $`u |w| + \gamma_7\, \tau\gamma\, S_{p + \mathrm{div}_2 r}`$;

```math
e_{\tilde p} \le \sigma\gamma\, (2 \sqrt 8\, e_{\tilde x} + 2 e_{\tilde w})
+ \sqrt 8\, u\, \|\sigma\gamma |\bar x|\| + u\, \|\sigma\gamma |\bar w|\|
+ \gamma_4\, \|\sigma\gamma\, (|\nabla \bar x| + |\bar w|)\| + u\, \|a\| + \gamma_{k+4}\, \|\tilde p\|,
```

```math
e_{\tilde r} \le 2 \sigma\gamma \sqrt 8\, e_{\tilde w} + \sqrt 8\, u\, \|\sigma\gamma |\bar w|\|
+ \gamma_5\, \|\sigma\gamma\, S_{\mathcal E \bar w}\| + u\, \|b\| + \gamma_{k'+4}\, \|\tilde r\|,
```

with $`\|\mathcal E\| \le \sqrt 8`$, $`b`$ the ascent of $`r`$ and $`k'`$ the terms of a tensor's squared norm ($`3C`$ coupled, 3 apart). The relaxed state adds $`\gamma_2 (\rho |\tilde s| + |1 - \rho|\, |s|)`$ to $`\rho`$ times the tilde point's error. By 9.1 these give the local errors in the metric, and the tilde points' in it. $`\gamma`$ is the largest channel weight where a bound does not keep the channels' own.

The norms above are those of the reference's values, which the case keeps for every iteration. An implementation under test computes from values of its own, within the distances bounded here of the reference's, and its bounds are those norms at its values. Each norm is that of a map of nonnegative weights, of norm at most 8 (the DCT's, $`|C| \otimes |C|`$), $`\tau\gamma (1 + 2\sqrt 2)`$ or $`\sigma\gamma \sqrt 8`$ (the terms of the differences), applied to the magnitudes of a field that moves by at most $`3 + \tau\gamma\sqrt 8`$ (the input of the proximal map and the change it puts), $`3 \sqrt 8 + 3`$ (the extrapolations and their gradients), $`1 + \sigma\gamma (3\sqrt 8 + 3)`$ (the ascents) or $`\rho + |1 - \rho|`$ (the relaxed states) times the largest distance of the states, the tilde points and the coefficients. The cases require that distance to be at most $`10^{-3}`$, which every case's bounds confirm (they give at most $`10^{-5}`$), and the product of the two factors to be at most $`10^3`$ (it is at most 205): the implementation's norms lie within 1 of the reference's, which its bounds add.

**One iteration from a state given.** Where the method is unrelaxed and no sample is free, the state after an iteration, $`(D^\top \zeta, \tilde p)`$ and for TGV $`(\tilde w, \tilde r)`$, is given by its coefficients and its fields, as a start (5). A case of one iteration gives the reference's state after 30 as the start, and compares the next tilde point without the metric: the two starts differ by at most $`(\epsilon_A + \epsilon_R)\, \| |C|^\top |\zeta|\, |C| \|`$ in $`x`$, and by $`2 \gamma_{k+4} \|p\|`$ in $`p`$ and $`2 \gamma_{k'+4} \|r\|`$ in $`r`$, projected again; $`v`$ by the first and $`\tau\gamma\sqrt 8`$ times the second; and $`\tilde x`$ by that and the two implementations' errors of $`\tilde x`$. On the cases the tolerance is 1.2 to $`1.5 \times 10^{-10}`$, a five-thousandth of a hundred iterations', and a hundred times the distance measured.

### 9.4 The records

The primal value is Lipschitz in the canvas and TGV's field. With $`N`$ the pixel norms that it adds (the pixels coupled, every channel's apart), the constant is $`\alpha \sqrt N\, \gamma \sqrt 8`$ for TV, and $`(3 \alpha_1 + \sqrt 8\, \alpha_0) \sqrt N\, \gamma`$ for TGV in $`(x, w)`$ jointly ($`\sqrt 8\, a + b \le 3 \sqrt{a^2 + b^2}`$). The data term is Lipschitz in the coefficients with $`\|\mu\omega\, |\zeta - \hat c| + \lambda\| + \max(\mu\omega)\, \|\Delta\zeta\|`$, in their plain norm, which is at most the one of this section; they move by at most $`v`$'s distance, $`(1 + \sqrt\eta) \sqrt{\tau / (1 - \eta)}`$ times the states', and the two implementations' errors of the coefficients. In the centres it is Lipschitz with $`\|\mu\omega\, |\zeta - \hat c|\| + \max(\mu\omega)\, \|\Delta\hat c\|`$. A computed primal value is a sum of terms of at least 0, within $`\gamma_m`$ of its value, with $`m`$ counting its terms and the roundings of each; the two values lie within 1 of each other, as their tolerance allows. The primal value of every record is compared within these bounds.

Where no sample is free, the gap is certified (6.1, 6.2): each dual value is at most the least value, and so at most the other implementation's primal value. The cases check this, allowing the rounding of both values: that of the primal values above, and that of a dual value, $`\gamma_m`$ of the magnitudes of its terms and, through the DCT of the field $`\xi`$ whose conjugate it takes, $`(\epsilon + \gamma_j) \sum_k \max(|a_k|, |b_k|)\, (|C|\, S_\xi\, |C|^\top)_k`$, with $`j`$ the roundings of $`\xi`$. For the reference these are its own magnitudes. For an implementation under test, whose $`\xi`$ may lie anywhere its dual field's balls allow, they are bounded for any such field: a term $`|s\, c^\ast|`$ by $`|s| \max(|a|, |b|)`$ and the rest by $`\tfrac12 \mu\omega\, (b - a)^2 + \lambda (b - a)`$, with $`\|s\| \le \|\xi\| \le \gamma \sqrt 8\, \alpha \sqrt N`$ ($`\alpha_1`$ for TGV, whose $`\tilde p`$ lies in its balls), $`\| |C|\, S_\xi\, |C|^\top \| \le 8 \|S_\xi\|`$, and $`\|S_\xi\| \le 2 \sqrt 2\, \gamma\, \alpha \sqrt N`$ for TV and $`8 \gamma\, \alpha_0 \sqrt N`$ for TGV. For TV the cases also compare the gaps: the dual value is Lipschitz in $`p`$ with $`\gamma \sqrt 8\, \|\max(|a|, |b|)\|`$, and in the centres with $`\|\mu\omega\, (b - a)\|`$. TGV's dual value, through the scaling $`\theta`$, a largest value over the pixels, has no such constant of the size of these.

### 9.5 Where the method stops

A case that stops at a tolerance has one chosen between the gaps of two records, so that the gaps of any two conforming implementations, within the bound of their difference (9.4), lie on the same sides of it: the gap of every record before the stop above the tolerance by more than that bound, and that of the stop below it, with 2 per cent to spare. Every implementation stops at the same record, and the case compares the iterations exactly.

### 9.6 The subgradient method

The subgradient method divides by the norms of the gradient and of its direction (7), which nothing bounds from below: its iterations are not Lipschitz, and no bound of their rounding follows. Its case is a regression check, with tolerances more than two hundred times the distances measured between the Rust and the Python implementations on Windows (x86-64).

## 10. Samples of 8 and 16 bits

*Implemented in `output`; the matrix in `blue_noise`, which `scripts/blue_noise.py` writes.*

A file of integer samples holds levels $`n`$ from 0 to $`T`$, 255 of 8 bits and 65535 of 16. A sample $`x`$ of a canvas of $`b`$ bits, whose samples range from 0 to $`2^b - 1`$ (Arithmetic), has the level of $`y = \Lambda x`$, $`\Lambda = T / (2^b - 1)`$, so that the top of the one range is the top of the other: $`y = x`$ where the bits are the same, $`257 x`$ from 8 bits to 16, $`x / 257`$ from 16 to 8, and $`17 x / 273`$ and $`4369 x / 273`$ from 12 to 8 and to 16. In lowest terms $`\Lambda = \Lambda_n / \Lambda_d`$, with coprime integers $`\Lambda_n`$ and $`\Lambda_d`$. Either way the binary64 result loses what lies between the levels. By default that loss is dithered: each sample goes to the level below or the level above, in proportions that keep the mean, so that a smooth gradient keeps its slope between the levels instead of breaking into bands, and what is lost becomes a fine-grained noise.

**Rounding.** Without a dither, $`n = \mathrm{clamp}(\mathrm{round}(y), 0, T)`$, halves rounded away from 0.

**The ordered dither.** With a threshold $`t`$ in $`(0, 1)`$ for the sample,

```math
n = \mathrm{clamp}\bigl(\lfloor y \rfloor + [\, y - \lfloor y \rfloor \ge 1 - t \,],\ 0,\ T\bigr):
```

$`\lfloor y \rfloor`$, or the level above where the fraction reaches $`1 - t`$.

**Exactly.** Both are computed exactly. The product $`\Lambda_n x`$ is held as its rounding $`\hat p`$ and the error of that rounding, $`e = \mathrm{fma}(\Lambda_n, x, -\hat p)`$, which is exact, so that $`\Lambda_n x = \hat p + e`$ ($`e = 0`$ where $`\Lambda_n = 1`$). A sample below 0 has the level 0, and one at or above $`(T + 1) / \Lambda`$ the level $`T`$. Otherwise the level is decided by comparing $`\Lambda_n x`$ with $`\Lambda_d`$ times the places where the level changes: $`k + \tfrac12`$ without a dither and $`k + 1 - t`$ with one, where it goes up from $`k = \lfloor y \rfloor`$, and $`k`$ and $`k + 1`$ themselves, which find $`k`$ from $`\lfloor \hat p / \Lambda_d \rfloor`$ whichever way the division rounds. Those products are doubles: $`\Lambda_d \le 65535`$, $`k \le T`$ and the thresholds below have 13 bits, so that they have at most 46 bits. $`\Lambda_n x`$ lies on the same side of a double $`c`$ as $`\hat p`$ does, unless $`\hat p = c`$, where the sign of $`e`$ tells. Rounding takes $`k + 1`$ where $`\Lambda_n x \ge \Lambda_d (k + \tfrac12)`$, and the dither where $`\Lambda_n x \ge \Lambda_d (k + 1 - t)`$. Every implementation therefore makes the same level of the same sample; the levels of two implementations differ only where their samples do, as the samples' last bits may (Arithmetic). A constant $`y`$ of fraction $`f`$ goes to the level above at $`\lfloor 4096 f + \tfrac12 \rfloor`$ of the matrix's 4096 thresholds, so that the mean of its levels over the matrix is within $`1/8192`$ of $`y`$.

**The thresholds.** Sample $`c`$ of pixel $`(i, j)`$ of the file, row $`i`$ and column $`j`$ of the picture as it is written (after its orientation), takes

```math
t = \frac{2\, R_{(i + a_c) \bmod 64,\ (j + b_c) \bmod 64} + 1}{8192},
```

where $`R`$ is a 64 × 64 matrix of the ranks 0 to 4095, each once. The channels of a pixel are dithered apart by default: the shifts $`(a_c, b_c)`$ of channels 0 to 3 are $`(0, 0)`$, $`(0, 32)`$, $`(32, 0)`$ and $`(32, 32)`$, so that the errors of a pixel's channels are nearly independent and its luminance, which the eye sees most, takes less of them than of one threshold for all. Together, every shift is $`(0, 0)`$.

$`R`$ is a blue-noise matrix: the places of the ranks below any level are spread evenly, with nearly nothing at low frequencies, so that the error of the dither is fine-grained and the matrix's tiling shows no pattern. It is made by Ulichney's void-and-cluster method, in integers, so that it is the same everywhere. Points lie on the torus of 64 × 64 places, and the energy of a place is the sum, over the points, of $`\mathrm{round}\bigl(2^{40} e^{-d^2 / (2 \sigma^2)}\bigr)`$, with $`\sigma = 3/2`$ and $`d`$ the distance on the torus from the point (each value from 50 digits); a least or greatest energy is taken at the first place in the order of rows where several have it.

1. The initial pattern: 410 points, each put where the energy of those before it is least (the first at $`(0, 0)`$); then, as long as it changes, the point of greatest energy taken out and a point put where the energy is then least.
2. Ranks 409 down to 0: from the initial pattern, the point of greatest energy is taken out, and has the rank.
3. Ranks 410 to 4095: from the initial pattern, a point is put where the energy is least, and has the rank. (Ulichney's third phase takes, among the places without a point, the greatest energy of those places themselves; on the torus that energy and the points' add up to the same at every place, so that is this.)

Of the power of its thresholds (less their mean), $`10^{-5}`$ lies below 0.1 cycles per sample and $`3 \cdot 10^{-4}`$ below 0.2, where white noise has 3 and 12 per cent.

PNG and PNM samples are dithered by default, the channels apart (docs/CLI.md). TIFF holds the binary64 result, which nothing rounds.

## 11. Pictures of rounded samples

*Implemented in `samples`.*

A picture whose samples were rounded to levels, as an 8-bit PNG file's are, shows bands where it is smooth: each level stands for every value within half a level of it. The same reconstruction applies, with the intervals of the samples themselves in place of those of DCT coefficients: of the pictures whose samples lie within their intervals, the one that TV or TGV finds most natural. Its samples round back to the file's. A lossless JPEG file's samples are integers too, rounded as a PNG file's are, and are reconstructed alike.

**The intervals.** A file of $`b`$ bits holds levels $`v`$ from 0 to $`2^b - 1`$, in the canvas's own units (Arithmetic), and a level stands for the values from half a level below it, which round up to it, to half a level above it, which round up to the next (halves away from 0, as 10 rounds). Sample $`k`$, of channel $`c`$ at pixel $`(i, j)`$, lies within the half-open interval

```math
\max\bigl(0,\ v_k - \tfrac12\bigr) \le x_k \lt v_k + \tfrac12,
```

and at the last level, whose upper end lies beyond $`2^b - 1`$, within its lower end and $`2^b - 1`$, both taken: the picture that was rounded lay within 0 to $`2^b - 1`$.

A lossless JPEG file (T.81 H) of $`b`$ bits with the point transform $`P_t`$ holds its encoder's integer samples less their $`P_t`$ lowest bits, $`\lfloor q / 2^{P_t} \rfloor`$ of a sample $`q`$, and its decoder gives back $`u = 2^{P_t} \lfloor q / 2^{P_t} \rfloor`$. A level $`u`$ therefore stands for the integers $`u`$ to $`u + 2^{P_t} - 1`$, and each of those for the values that round to it:

```math
\max\bigl(0,\ u_k - \tfrac12\bigr) \le x_k \lt u_k + 2^{P_t} - \tfrac12,
```

and at the last level up to $`2^b - 1`$, both taken. Without a point transform, $`P_t = 0`$, this is the interval of a PNG file's level: a lossless file holds its integers exactly, but they are integers, rounded from the picture as a PNG file's are. A lossless file whose components differ in their sampling factors is refused: it does not say how its encoder made the smaller components of the larger.

The ends are exact in binary64, and the model takes the doubles within the interval: the closed interval $`[a_k, b_k]`$ of the lower end and the greatest double below the upper one, or $`2^b - 1`$ at the last level. Rounded to its own bits without a dither, the result of a PNG file or of a lossless file without a point transform, of 8 or 16 bits, therefore gives back the file's levels (Output, below).

A slack $`\varsigma \gt 0`$, in levels (0 by default), widens each interval beyond what rounds to its level, to the closed interval of

```math
a_k = \max\bigl(0,\ (v_k - \tfrac12) - \varsigma\bigr), \qquad
b_k = \min\bigl(2^b - 1,\ (v_k + \tfrac12) + \varsigma\bigr),
```

of a lossless file with $`u_k - \tfrac12`$ and $`u_k + 2^{P_t} - \tfrac12`$ in their places, computed in floating point, as the ends of coefficients with a slack are (Arithmetic). The centre of a level is $`v_k`$, and of a lossless file's $`u_k + (2^{P_t} - 1) / 2`$, the middle of its integers; both are exact. The channels are the file's as they are -- of a PNG file grey, or R, G and B -- and are not converted; those of a lossless JPEG file are its components, and the result of a file in YCbCr, CMYK or YCCK is made of them as 8 says. A file's alpha, where it has one, is a picture of its own (below).

**The model.** The unknown is the picture itself, $`x \in \mathbb{R}^{C \times H \times W}`$, on a canvas of the picture's size: nothing is free. With the centres $`\hat c_k`$ above and a weight $`\mu \ge 0`$ of the data term,

```math
G(x) = \frac{\mu}{2} \sum_k (x_k - \hat c_k)^2 + \iota_{[a, b]}(x),
```

and the model is TV (4.2) or TGV (4.3) of the channels (4.4), with this $`G`$ and $`K`$ of 4.2 and 4.3 on the picture. $`\mu`$ is 0 by default: the reconstruction is the least TV or TGV within the intervals, and $`\alpha`$ only scales the objective. TGV is the method by default, and the one for smooth pictures: within the intervals of a ramp's levels, TGV's least value is the ramp, where TV's is terraced, flat within each level and steep between them. On a smooth picture of 3 x 24 x 40 samples rounded to 8 bits, TGV's result lay 0.07 levels (RMS) from the picture drawn, and TV's 0.37, farther than the levels themselves (0.29). $`G`$ is separable in the samples, as that of 4.1 is in the coefficients, with the same proximal map and conjugate, sample by sample and with $`m_k = \mu`$:

```math
\mathrm{prox}_{\tau G}(v)_k = \mathrm{clip}\left(\frac{v_k + \tau \mu \hat c_k}{1 + \tau \mu},\ a_k,\ b_k\right),
```

and $`g_k^\ast(s) = s c^\ast - \frac{\mu}{2} (c^\ast - \hat c_k)^2`$ with $`c^\ast = \mathrm{clip}(\hat c_k + s / \mu, a_k, b_k)`$ where $`\mu \gt 0`$, $`\max(s a_k, s b_k)`$ where $`\mu = 0`$. The proximal map is computed as $`\mathrm{clip}\bigl((v_k + t \hat c_k)\, r, a_k, b_k\bigr)`$ with $`t = \tau\mu`$ and $`r = 1 / (1 + t)`$ divided once, which is $`\mathrm{clip}(v_k, a_k, b_k)`$ at $`\mu = 0`$.

**The solvers.** The method of 5, with the steps, the relaxation and the defaults of 5 and 6.5, and the same records and stops (6.4): every value is computed on the picture in its natural layout, row by row, channel after channel. The start is the centres, $`x^0 = \hat c`$, with $`w^0 = \nabla x^0`$ and the dual variables 0, as in 5. The gap of TV is that of 6.1; that of TGV the feasible dual of 6.2, with $`\xi_c = -\gamma_c\, \mathrm{div}\, \mathrm{div}_2 \tilde r_c`$, and its partial gap that of 6.3. Nothing is free, so no gap is partial over a box of free samples (6.6). Each value is summed as the records of 5.1 are: each row's terms in lanes, the rows' sums in a sum of a fixed order, channel after channel. The defaults of the steps are those of 6.5, which were chosen on JPEG files, but for TGV's ratio, below.

**When the solvers stop.** By default at a gap per sample of $`10^{-4}`$, times $`\alpha`$ of TV or $`\alpha_1`$ of TGV and $`\psi`$ as in 6.5, within 10000 iterations: half of TV's tolerance on JPEG files and a twentieth of TGV's. The intervals of a smooth picture's samples are narrow and its bands wide; within a dim gradient's, tens of samples wide, the methods smooth slowly, and a stop at JPEG's tolerance leaves much of the work undone. On synthetic pictures of 8 bits (`experiments/rounded_stops.py`, `experiments/results/rounded-stops.md`), reconstructed by TGV at the ratio of the steps of JPEG files, 3, a gap per sample of $`5 \cdot 10^{-3}`$, TGV's tolerance on JPEG files when they were measured, stopped the dim ones a median RMS of 0.045 levels from a run of 20000 iterations, at an RMS error against the pictures drawn 0.012 above that run's; $`10^{-4}`$ stopped them a median of 0.004 levels from it (at most 0.008), each within 0.001 of its error, after a median of 2200 iterations (at most 3410), and the lively ones after 605. A stop by the gap relative to the primal value came as close to the long run only later: at $`10^{-3}`$ of it, the dim pictures stopped 0.003 levels from it after a median of 3035 iterations.

**TGV's ratio of the steps.** By default $`\tau / \sigma = 0.3\, \psi^2 / \alpha_1^2`$, a tenth of the ratio on JPEG files; TV's is that of 6.5. Within the narrow intervals of the samples the primal steps move little, and it is the dual steps that carry the smoothing across a band. On the same pictures, stopped at the default gap (`experiments/rounded_ratios.py`, `experiments/results/rounded-ratios.md`), the dim ones took a median of 2200 iterations at the ratio of JPEG files, 3, 1620 at 1, 1165 at 0.3 and 890 at 0.1, and the lively ones 605, 540, 500 and 500; at each of these ratios the median error against the pictures drawn was within 0.0001 of the long run's. At 0.3 no picture stopped further than 0.004 levels from the long run (at 3, 0.008); at 0.1 a lively one stopped 0.005 from it, and 0.1 is the end of the ratios measured.

**Alpha.** Where the file has an alpha channel, it is rounded as the colours are and is reconstructed alike, within its own intervals, as a picture of one channel with the same method and weights; the colours are reconstructed apart from it. The colours are not premultiplied: PNG's are not.

**Output.** The result is the picture itself: binary64 samples, to the last bit, or 8 and 16 bits as 10 makes them. Without slack, a PNG file of 8 or 16 bits, or a lossless file of 8 or 16 bits without a point transform, rounded to its own bits without a dither gives back its levels: each sample lies within its interval, which holds the doubles whose level (10) is the file's. It is the dither, or more bits than the file's, that shows what lies between the levels.

## 12. A picture made elsewhere

*Implemented in `picture`.*

A picture of a file's size, made by another decoder, say, is measured against the file's intervals, and projected onto them. Its samples are in the file's units, 0 to $`2^b - 1`$, and its canvas is made as an encoder makes the file's: of a file in YCbCr, the Y, Cb and Cr of JFIF's conversion of its RGB (8); of a greyscale or RGB file, its own channels; of a file in CMYK, its inks, each complemented where Adobe's marker is; of a file in YCCK, the Y, Cb and Cr of JFIF's conversion of its C, M and Y, and its K complemented. Each channel is extended over the canvas's whole MCUs by repeating its last column and then its last row, as an encoder pads a picture, and the picture is taken as the file stores it, before its EXIF orientation.

**Its excess.** With the canvas $`x`$, coefficient $`k`$ of a component lies

```math
e_k = \frac{\max\bigl(0,\ a_k - (A x)_k,\ (A x)_k - b_k\bigr)}{Q_k}
```

steps outside its interval (1.2, with the settings' slack), 0 within it, where $`A x`$ is the DCT of the means of $`x`$'s cells over the component's blocks (1.3, 4.4). Where every $`e_k`$ is 0, a file that encoded the picture with the file's tables, as the canvas is made, would hold the file's levels but where a coefficient lies at the end of its interval, which the encoder's rounding decides.

**Its projection.** $`P_{\mathcal C}(x)`$ of 4.4: each block's coefficients clipped to their intervals, $`\zeta = \mathrm{clip}(A x, a, b)`$, each cell's samples moved alike by the change of its mean, and the samples beyond the blocks as they are: of the canvases within the intervals, the nearest to $`x`$, its coefficients $`\zeta`$ to the rounding of the DCTs (1.1). The result is the projected canvas cut to the picture, and of a file in YCbCr JFIF's RGB of its planes, as with the reconstructions of 4. The projection moves the samples beyond the picture too, so that the picture cut from it, extended again by repeating its edges, need not lie within the intervals at the blocks that the picture covers in part.

**A lossless file.** A lossless JPEG file's intervals are those of its samples (11), and its components are the canvas, which nothing extends: the picture's components are made as above, of the picture itself. Sample $`k`$ of a component lies

```math
e_k = \max\bigl(0,\ a_k - x_k,\ x_k - b_k\bigr)
```

levels outside its interval, with the settings' slack, and the projection takes each sample to the nearest within its interval, $`\mathrm{clip}(x_k, a_k, b_k)`$: the box of the intervals is a product of intervals, and the nearest of its points is that of each sample. The result is made of the projected components as a reconstruction's is (8).

## References

- K. Bredies, K. Kunisch, T. Pock. Total generalized variation. SIAM Journal on Imaging Sciences 3(3), 2010.
- K. Bredies, M. Holler. Artifact-free decompression and zooming of JPEG compressed images with total generalized variation. 2013.
- X. Bresson, T. F. Chan. Fast dual minimization of the vectorial total variation norm and applications to color image processing. Inverse Problems and Imaging 2(4), 2008.
- A. Chambolle, T. Pock. A first-order primal-dual algorithm for convex problems with applications to imaging. Journal of Mathematical Imaging and Vision 40, 2011.
- L. Condat. A primal-dual splitting method for convex optimization involving Lipschitzian, proximable and linear composite terms. Journal of Optimization Theory and Applications 158, 2013.
- B. He, X. Yuan. Convergence analysis of primal-dual algorithms for a saddle-point problem: from contraction perspective. SIAM Journal on Imaging Sciences 5(1), 2012.
- N. J. Higham. Accuracy and Stability of Numerical Algorithms, 2nd edition. SIAM, 2002.
- T. Pock, A. Chambolle. Diagonal preconditioning for first order primal-dual algorithms in convex optimization. ICCV, 2011.
- T. Goldstein, M. Li, X. Yuan. Adaptive primal-dual splitting methods for statistical learning and image processing. NeurIPS, 2015.
- F. Alter, S. Durand, J. Froment. Adapted total variation for artifact free decompression of JPEG images. Journal of Mathematical Imaging and Vision 23, 2005.
