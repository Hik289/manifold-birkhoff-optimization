"""Overview figure of one OddsAdam step (README and paper): panel flow in the style of the method figures of the
series (Arial Narrow text, STIX maths, matrix grids, boxed formulas). Writes output/overview_flow.{png,pdf}."""
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'output')
mpl.rcParams.update({'font.family': 'Arial Narrow', 'mathtext.fontset': 'stix', 'pdf.fonttype': 42,
                     'svg.fonttype': 'none', 'axes.unicode_minus': False})

PAL = {  # border, dark cell, light cell, title, inner border, panel tint
    'blue': ('#1E73E8', '#3C8FEA', '#A9D1FB', '#0B3D91', '#8EC2F7', '#F4F9FF'),
    'orange': ('#F08A24', '#E8892B', '#FCD3A1', '#8B3A0F', '#F7C48C', '#FFF9F2'),
    'green': ('#2E9E52', '#5AAD72', '#BFE3C7', '#17602E', '#9ED3AE', '#F3FBF5'),
    'purple': ('#9C4DF4', '#A06AE0', '#DCC6F7', '#5E2A9E', '#CDB2F4', '#FAF6FF'),
    'teal': ('#1B9AAA', '#3FB1BE', '#BDE6EA', '#0E5963', '#93D5DC', '#F2FBFC'),
}
NAVY = '#1565C0'
LOOP = '#8E44E8'
MATH = '#111111'

fig = plt.figure(figsize=(19.3, 8.3))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 193); ax.set_ylim(0, 83); ax.axis('off')


def panel(x0, y0, x1, y1, col, title, sub):
    b, _, _, tc, _, tint = PAL[col]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=1.1',
                                fc=tint, ec=b, lw=2.3, zorder=1))
    t = ax.text(x0 + 1.6, y1 - 3.0, title, fontsize=20.5, fontweight='bold', color=tc, va='center', zorder=5)
    fig.canvas.draw()
    bb = t.get_window_extent().transformed(ax.transData.inverted())
    ax.text(bb.x1 + 0.8, y1 - 3.0, sub, fontsize=16, color=tc, va='center', zorder=5)


def inner(x0, y0, x1, y1, col, fill='white'):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=0.8',
                                fc=fill, ec=PAL[col][4], lw=1.3, zorder=2))


def formula_box(x0, y0, x1, y1, col, lines, size=17):
    inner(x0, y0, x1, y1, col, fill=PAL[col][5])
    n = len(lines)
    for k, s in enumerate(lines):
        y = y1 - (y1 - y0) * (k + 0.5) / n
        ax.text((x0 + x1) / 2, y, s, fontsize=size, ha='center', va='center', color=MATH, zorder=6)


def matrix(x0, y0, nr, nc, cw, col, pattern, label=None, dims=None, lsize=25, numbers=None, hl=None, hl_col=None):
    """Grid with its lower-left corner at (x0, y0); pattern[i][j] = 1 dark, 0 light, -1 white."""
    _, dark, light, _, _, _ = PAL[col]
    edge = PAL[col][0]
    for i in range(nr):
        for j in range(nc):
            v = pattern[i][j]
            fc = dark if v == 1 else (light if v == 0 else 'white')
            if hl is not None and hl[i][j]:
                fc = hl_col
            ax.add_patch(Rectangle((x0 + j * cw, y0 + (nr - 1 - i) * cw), cw, cw, fc=fc, ec=edge, lw=1.0, zorder=4))
            if numbers is not None:
                ax.text(x0 + (j + 0.5) * cw, y0 + (nr - 1 - i + 0.5) * cw, numbers[i][j], fontsize=14.5,
                        ha='center', va='center', color=MATH, zorder=6)
    if label:
        ax.text(x0 + nc * cw / 2, y0 + nr * cw + 1.9, label, fontsize=lsize, ha='center', va='center', color=MATH, zorder=6)
    if dims:
        ax.text(x0 + nc * cw / 2, y0 - 1.9, dims, fontsize=18, ha='center', va='center', color=MATH, zorder=6)
    return x0 + nc * cw


def op(x, y, s, size=30):
    ax.text(x, y, s, fontsize=size, ha='center', va='center', color=MATH, zorder=6)


def arrow(x0, y0, x1, y1, col=NAVY, lw=3.2, ms=22, style='-|>', zorder=7, ls='-'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, lw=lw, color=col,
                                 zorder=zorder, linestyle=ls, shrinkA=0, shrinkB=0))


P4 = [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
CHK = [[(i + j) % 2 for j in range(4)] for i in range(4)]
MIX = [[1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 1]]

# ------------------------------------------------------------------ top row: one step
TY0, TY1 = 45, 82
panel(1, TY0, 35, TY1, 'blue', 'Sinkhorn chart', '(current iterate)')
panel(38, TY0, 73, TY1, 'orange', 'Euclidean gradient', '(raw)')
panel(76, TY0, 121, TY1, 'green', 'Fisher gauge', '(reduced costs)')
panel(124, TY0, 158.5, TY1, 'purple', 'Adam moments', '(flat chart)')
panel(161.5, TY0, 192, TY1, 'teal', 'Dual step', '(exact geodesic)')

inner(2.5, 59.5, 33.5, 76.5, 'blue')
matrix(3.8, 62.5, 4, 4, 2.3, 'teal', CHK, label=r'$\Theta_t$', dims=r'$\Theta_t\mathbf{1}=0$')
arrow(13.9, 67.1, 21.9, 67.1, lw=2.6, ms=18)
ax.text(17.9, 69.9, r'$S(\exp\,\cdot\,)$', fontsize=16.5, ha='center', va='center', color=MATH, zorder=6)
matrix(22.8, 62.5, 4, 4, 2.3, 'blue', MIX, label=r'$X_t$', dims=r'$n\times n$')
formula_box(2.5, 46.5, 33.5, 58, 'blue', [r'$X_t=S(\exp\Theta_t)\in\mathcal{U}(a,b)$',
                                        r'$X_t\mathbf{1}=a,\quad X_t^{\top}\mathbf{1}=b$'])

inner(39.5, 59.5, 71.5, 76.5, 'orange')
matrix(43, 62.5, 4, 4, 2.3, 'orange', [[1, 0, 1, 1], [0, 1, 0, 0], [1, 1, 0, 1], [0, 0, 1, 0]],
       label=r'$G_t$', dims=r'$n\times n$')
op(55.6, 67.1, r'$\sim$', 30)
matrix(58.8, 62.5, 4, 4, 2.3, 'orange', [[0, 1, 0, 0], [1, 0, 1, 1], [0, 0, 1, 0], [1, 1, 0, 1]],
       label=r'$G_t+\alpha\oplus\beta$', lsize=18, dims=r'same step')
formula_box(39.5, 46.5, 71.5, 58, 'orange', [r'$G_t=\nabla\ell(X_t;\zeta_t)$',
                                           r'defined up to $\alpha\oplus\beta$'])

inner(77.5, 59.5, 119.5, 76.5, 'green')
matrix(79.2, 62.5, 4, 4, 2.1, 'orange', [[1, 0, 1, 1], [0, 1, 0, 0], [1, 1, 0, 1], [0, 0, 1, 0]],
       label=r'$G_t$', dims=r'$n\times n$')
op(90.3, 66.7, r'$-$', 28)
matrix(92.2, 62.5, 4, 1, 2.1, 'green', [[1], [0], [1], [0]], label=r'$\alpha$', dims=r'$n$')
op(96.6, 66.7, r'$\oplus$', 24)
matrix(98.6, 65.65, 1, 4, 2.1, 'green', [[0, 1, 0, 1]], label=r'$\beta^{\top}$', dims=None)
op(109.3, 66.7, r'$=$', 28)
matrix(110.9, 62.5, 4, 4, 2.1, 'orange', [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 0, 1]], label=r'$\widehat G_t$',
       dims=r'$n\times n$')
formula_box(77.5, 46.5, 119.5, 58, 'green', [r'$\sum_j X_{ij}\widehat G_{ij}=0,\qquad\sum_i X_{ij}\widehat G_{ij}=0$',
                                           r'alternating weighted centring, rate $\sigma_2(X_t)^2$'], size=16.5)

inner(125.5, 59.5, 157, 76.5, 'purple')
matrix(127.0, 62.5, 4, 4, 1.9, 'purple', CHK, label=r'$m_t$', dims=r'$n\times n$')
op(136.4, 66.3, r'$\oslash$', 22)
matrix(138.4, 62.5, 4, 4, 1.9, 'purple', [[0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]],
       label=r'$\sqrt{\hat v_t}$', lsize=21, dims=r'$n\times n$')
arrow(146.6, 66.3, 148.6, 66.3, lw=2.4, ms=14)
matrix(148.9, 62.5, 4, 4, 1.9, 'purple', [[1, 0, 0, 1], [0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0]], label=r'$u_t$',
       dims=r'$n\times n$')
formula_box(125.5, 46.5, 157, 58, 'purple', [r'$m_t=\beta_1m_{t-1}+(1-\beta_1)\widehat G_t$',
                                           r'$v_t=\beta_2v_{t-1}+(1-\beta_2)\widehat G_t^{\odot2}$'], size=16.5)

inner(163, 59.5, 190.5, 76.5, 'teal')
matrix(165.5, 62.5, 4, 4, 2.3, 'blue', P4, label=r'$X_{t+1}$', dims=r'$\in\mathcal{U}(a,b)$')
ax.text(184.0, 70.2, 'stays', fontsize=15.5, ha='center', va='center', color=PAL['teal'][3], zorder=6)
ax.text(184.0, 67.4, 'inside,', fontsize=15.5, ha='center', va='center', color=PAL['teal'][3], zorder=6)
ax.text(184.0, 64.6, 'any $\\eta_t$', fontsize=15.5, ha='center', va='center', color=PAL['teal'][3], zorder=6)
formula_box(163, 46.5, 190.5, 58, 'teal', [r'$\Theta_{t+1}=\mathsf{C}(\Theta_t-\eta_tu_t)$',
                                           r'$X_{t+1}=S(X_t\odot e^{-\eta_tu_t})$'], size=16.5)

for xa, xb in [(35, 38), (73, 76), (121, 124), (158.5, 161.5)]:
    arrow(xa - 0.2, 66.6, xb + 0.1, 66.6, lw=3.4, ms=20)

ax.add_patch(FancyArrowPatch((176.75, TY0), (176.75, 42.4), arrowstyle='-', lw=2.6, color=LOOP, zorder=3))
ax.add_patch(FancyArrowPatch((176.75, 42.4), (18.0, 42.4), arrowstyle='-', lw=2.6, color=LOOP, zorder=3))
arrow(18.0, 42.4, 18.0, TY0 + 0.1, col=LOOP, lw=2.6, ms=18, zorder=3)
ax.text(98, 42.4, r'Next iteration: $\Theta_t\leftarrow\Theta_{t+1}$, warm-started Sinkhorn and centring potentials',
        fontsize=16, ha='center', va='center', color=LOOP, zorder=6,
        bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none'))

# ------------------------------------------------------------------ bottom row: why it works
BY0, BY1 = 7, 39.8
panel(1, BY0, 74, BY1, 'orange', 'Why the Fisher gauge', '(3$\\times$3 assignment, cost $C_M$)')
panel(77, BY0, 133, BY1, 'blue', 'Steps stay inside', '(Birkhoff polytope)')
panel(136, BY0, 192, BY1, 'green', 'Cost of one step', '($n=1024$, one CPU thread)')

inner(2.5, 8.5, 72.5, 35.5, 'orange')
NUM = [[r'$2M$', '3', '1'], ['1', '1', r'$2M$'], [r'$M$', '2', r'$M$']]
matrix(5.0, 14.5, 3, 3, 4.2, 'orange', [[-1] * 3] * 3, label=r'$C_M$', lsize=22, numbers=NUM, dims=None)
arrow(18.6, 24.0, 23.6, 28.4, lw=2.3, ms=15)
arrow(18.6, 20.0, 23.6, 15.6, lw=2.3, ms=15)
TAU = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]
SIG = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
ax.text(25.0, 32.6, r'uniform gauge (double centring)', fontsize=15.5, color=PAL['orange'][3], va='center')
matrix(25.0, 21.6, 3, 3, 2.6, 'orange', [[-1] * 3] * 3, hl=TAU, hl_col='#E4572E')
ax.text(34.6, 26.2, r'cost $M+2$', fontsize=17, color='#C0392B', va='center')
ax.text(34.6, 23.4, 'wrong permutation', fontsize=15, color='#C0392B', va='center')
ax.text(56.0, 25.0, '✗', fontsize=30, color='#C0392B', ha='center', va='center', fontfamily='DejaVu Sans')
ax.text(25.0, 19.7, r'Fisher gauge $\mathsf{P}_X(C_M)$ (ours)', fontsize=15.5, color=PAL['green'][3], va='center')
matrix(25.0, 9.6, 3, 3, 2.6, 'green', [[-1] * 3] * 3, hl=SIG, hl_col='#2E9E52')
ax.text(34.6, 14.2, r'cost $4$', fontsize=17, color=PAL['green'][3], va='center')
ax.text(34.6, 11.4, 'optimal permutation', fontsize=15, color=PAL['green'][3], va='center')
ax.text(56.0, 12.8, '✓', fontsize=30, color=PAL['green'][0], ha='center', va='center', fontfamily='DejaVu Sans')
ax.text(65.5, 19.0, 'ratio', fontsize=15, color=MATH, ha='center', va='center')
ax.text(65.5, 15.8, r'$\frac{M+2}{4}\to\infty$', fontsize=19, color=MATH, ha='center', va='center')

inner(78.5, 8.5, 131.5, 35.5, 'blue')
cx, cy, R = 96.0, 21.5, 11.0
hexp = [(cx + R * np.cos(np.pi / 2 + k * np.pi / 3), cy + 0.95 * R * np.sin(np.pi / 2 + k * np.pi / 3)) for k in range(6)]
ax.add_patch(Polygon(hexp, closed=True, fc='#DCEBFC', ec=PAL['blue'][3], lw=2.0, zorder=3))
for (px, py) in hexp:
    ax.add_patch(plt.Circle((px, py), 0.75, color=PAL['blue'][3], zorder=5))
ax.text(hexp[0][0] + 1.6, hexp[0][1] + 0.6, r'$P_\sigma$', fontsize=19, color=MATH, va='center', zorder=6)
ax.add_patch(plt.Circle((cx, cy), 0.7, color=MATH, zorder=5))
ax.text(cx - 1.2, cy - 2.4, r'$\bar X$', fontsize=18, color=MATH, ha='center', va='center', zorder=6)
path = [(cx, cy), (cx + 1.6, cy - 1.6), (cx + 3.6, cy - 3.3), (cx + 5.6, cy - 4.4), (cx + 7.3, cy - 4.9), (cx + 8.6, cy - 5.1)]
for (a0, b0), (a1, b1) in zip(path[:-1], path[1:]):
    arrow(a0, b0, a1, b1, col=PAL['green'][0], lw=2.4, ms=13, zorder=6)
ax.text(cx + 1.4, cy - 6.1, 'dual steps', fontsize=14.5, color=PAL['green'][3], ha='center', va='center', zorder=6)
arrow(cx - 2.5, cy + 4.0, cx - 14.6, cy + 6.4, col='#E4572E', lw=2.4, ms=15, zorder=6)
ax.text(cx - 15.4, cy + 6.6, '✗', fontsize=22, color='#C0392B', ha='center', va='center', fontfamily='DejaVu Sans', zorder=7)
ax.add_patch(plt.Circle((cx - 2.5, cy + 4.0), 0.55, color=MATH, zorder=6))
ax.text(cx - 11.2, cy + 9.4, 'Euclidean step', fontsize=15, color='#C0392B', ha='center', va='center', zorder=6)
formula_box(110.0, 10.5, 130.0, 33.5, 'blue', [r'$X_{t+1}\in\mathcal{U}(a,b)$', 'for every step size',
                                                r'$d_\times(X_t,X_{t+1})\leq4\kappa\eta_t$',
                                                r'$\left|\log\frac{X_{t+1,ij}}{X_{t,ij}}\right|\leq2p\kappa\eta_t$'], size=15.5)

inner(137.5, 8.5, 190.5, 35.5, 'green')
cost = json.load(open(os.path.join(HERE, 'data', 'cost_bench.json')))['1024']
rows = [('proj_adam', 'Projected Adam'), ('logit_adam_k20', 'Sinkhorn logits, unrolled'),
        ('radam', 'Riemannian Adam'), ('logit_adam', 'Sinkhorn logits, implicit'),
        ('md', 'Mirror descent'), ('ours', 'OddsAdam (ours)')]
rows.sort(key=lambda r: -cost[r[0]])          # slowest first
x_lab, x_bar0, x_bar1 = 139.5, 162.5, 180.5
lo = np.log10(min(100.0, min(cost.values()) / 1.5))
hi = np.log10(max(cost.values()) * 1.06)          # the longest bar ends at the right edge, its label after it
for k, (key, name) in enumerate(rows):
    y = 32.2 - k * 3.85
    ms = cost[key]
    w = (np.log10(ms) - lo) / (hi - lo) * (x_bar1 - x_bar0)
    ours = key == 'ours'
    ax.text(x_lab, y, name, fontsize=15, ha='left', va='center', color=PAL['green'][3] if ours else MATH,
            fontweight='bold' if ours else 'normal', zorder=6)
    ax.add_patch(FancyBboxPatch((x_bar0, y - 1.25), w, 2.5, boxstyle='round,pad=0,rounding_size=0.5',
                                fc=PAL['green'][1] if ours else '#C9CDD3', ec='none', zorder=5))
    ax.text(x_bar0 + w + 0.6, y, f'{ms:.0f} ms', fontsize=14.5, ha='left', va='center', zorder=6,
            color=PAL['green'][3] if ours else '#444444', fontweight='bold' if ours else 'normal')
ax.text((x_bar0 + x_bar1) / 2, 9.9, 'time per step, log scale', fontsize=14, ha='center', va='center', color='#555555')

items = [('blue', 'iterate $X$'), ('teal', 'dual coordinates $\\Theta$'), ('orange', 'gradient / reduced costs'),
         ('green', 'gauge potentials $\\alpha,\\beta$'), ('purple', 'Adam moments')]
x = 22.0
for col, name in items:
    ax.add_patch(Rectangle((x, 2.0), 2.6, 2.6, fc=PAL[col][2], ec=PAL[col][0], lw=1.2, zorder=5))
    t = ax.text(x + 3.6, 3.3, name, fontsize=16, va='center', color=MATH, zorder=6)
    fig.canvas.draw()
    x = t.get_window_extent().transformed(ax.transData.inverted()).x1 + 4.0
arrow(x, 3.3, x + 6.0, 3.3, lw=3.0, ms=18)
t = ax.text(x + 7.0, 3.3, 'one step', fontsize=16, va='center', color=MATH)
fig.canvas.draw(); x = t.get_window_extent().transformed(ax.transData.inverted()).x1 + 4.0
arrow(x, 3.3, x + 6.0, 3.3, col=LOOP, lw=2.6, ms=16)
ax.text(x + 7.0, 3.3, 'next iteration', fontsize=16, va='center', color=MATH)

os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, 'overview_flow.png'), dpi=172, facecolor='white')
fig.savefig(os.path.join(OUT, 'overview_flow.pdf'), facecolor='white')
print('saved')
