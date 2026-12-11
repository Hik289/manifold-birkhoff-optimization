"""Figure 1: one step of ROAM (top row) and three consequences of its design (bottom row).

Every matrix in the figure is computed, not drawn by hand:
  top row     three ROAM steps on a linear cost on U(a,b) with m=4, n=5; the panels show step t=3,
  bottom left normalized steps in the uniform and in the Fisher gauge on the 3x3 cost C_M of Theorem 1 (M=10),
  bottom mid  the 3x3 Birkhoff polytope mapped linearly onto a regular hexagon (vertices = permutations), with the
              dual steps of ROAM and one Euclidean step of the same size from the barycentre,
  bottom right the measured time of one step for n=1024 (data/cost_bench.json, written by cost_bench.py).
The canvas is 19.3 x 8.3 in and is printed at the ICML text width of 6.75 in (factor 0.35): the smallest font,
17.5 pt, prints at 6.1 pt. Text uses Arial Narrow and the maths STIX. Writes output/overview_flow.{pdf,png} and
prints a layout check (text outside its panel, overlapping text).
"""
import itertools
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'output')
mpl.rcParams.update({'font.family': ['Arial Narrow', 'Liberation Sans Narrow'], 'mathtext.fontset': 'stix', 'pdf.fonttype': 42,
                     'svg.fonttype': 'none', 'axes.unicode_minus': False})

# ---------------------------------------------------------------------------------------------- numerics


def sinkhorn(theta, iters=400):
    """S(exp(theta)): log-domain Sinkhorn scaling to the marginals marg(m, n)."""
    m, n = theta.shape
    a, b = marg(m, n)
    f, g = np.zeros(m), np.zeros(n)
    for _ in range(iters):
        f = np.log(a) - np.log(np.exp(theta + g[None, :]).sum(1))
        g = np.log(b) - np.log(np.exp(theta + f[:, None]).sum(0))
    return np.exp(theta + f[:, None] + g[None, :])


def marg(m, n):
    """Marginals a = 1_m, b = (m/n) 1_n: the mass is m, the barycentre has entries 1/n."""
    return np.ones(m), np.full(n, m / n)


def centre(z):
    """Double centring C: the orthogonal projection onto the matrices with zero row and column sums."""
    return z - z.mean(1, keepdims=True) - z.mean(0, keepdims=True) + z.mean()


def fisher_gauge(x, g, sweeps=500):
    """Alternating weighted centring to convergence: returns (P_X(G), alpha, beta)."""
    a, b = x.sum(1), x.sum(0)
    al, be = np.zeros(x.shape[0]), np.zeros(x.shape[1])
    for _ in range(sweeps):
        al = (x * (g - be[None, :])).sum(1) / a
        be = (x * (g - al[:, None])).sum(0) / b
    return g - al[:, None] - be[None, :], al, be


def roam_state(cost, steps, eta, b1=0.9, b2=0.999, eps=1e-8):
    """Run ROAM on the linear loss <cost, X> from the barycentre; return the quantities of step `steps`."""
    theta = np.zeros_like(cost)
    x = sinkhorn(theta)
    m = np.zeros_like(cost)
    v = np.zeros_like(cost)
    for t in range(1, steps + 1):
        gh, al, be = fisher_gauge(x, cost)
        m = b1 * m + (1 - b1) * gh
        v = b2 * v + (1 - b2) * gh * gh
        mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        u = mh / (np.sqrt(vh) + eps)
        if t == steps:
            y = x * np.exp(-eta * u)
            return dict(theta=theta, x=x, g=cost, al=al, be=be, gh=gh, mh=mh, sv=np.sqrt(vh) + eps, u=u, y=y,
                        x1=sinkhorn(np.log(y)))
        theta = centre(theta - eta * u)
        x = sinkhorn(theta)


def normalized_costs(cost, gauge, steps, eta, eps=1e-8):
    """Cost <C, X_t> along the normalized steps Theta <- C(Theta - eta nu(gauge(C))) from the barycentre."""
    theta = np.zeros_like(cost)
    out = []
    for _ in range(steps + 1):
        x = sinkhorn(theta, 300)
        out.append(float((cost * x).sum()))
        d = centre(cost) if gauge == 'uniform' else fisher_gauge(x, cost, 300)[0]
        theta = centre(theta - eta * d / (np.abs(d) + eps))
    return np.array(out), x


def perm_matrix(s):
    p = np.zeros((len(s), len(s)))
    p[np.arange(len(s)), s] = 1
    return p


# ---------------------------------------------------------------------------------------------- style

PAL = {  # border, heat-map dark end, title text, inner-box border, panel tint, formula-box tint
    'blue': ('#2F6FD0', '#2563C9', '#123B78', '#A7C6F1', '#F6F9FF', '#EDF3FD'),
    'teal': ('#1C97A6', '#138896', '#0C525B', '#9AD5DC', '#F3FBFC', '#E8F6F7'),
    'orange': ('#E8862A', '#DD7414', '#86380C', '#F4C493', '#FFF9F3', '#FEF1E4'),
    'green': ('#2E9A55', '#21874A', '#145A2B', '#A3D6B3', '#F4FBF6', '#E8F5EC'),
    'purple': ('#8E52E0', '#7F45D3', '#4C238C', '#CDB6F2', '#FAF7FF', '#F2ECFD'),
}
NAVY = '#1F5FBF'
LOOP = '#8A43E0'
INK = '#161616'
GREY = '#5F6368'
RED = '#C0392B'
OURS = '#0B8A3C'
FS_TITLE, FS_SUB, FS_LAB, FS_DIM, FS_FORM, FS_TXT, FS_TICK = 21, 17.5, 23, 17.5, 19, 18, 17.5

fig = plt.figure(figsize=(19.3, 8.3))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 193)
ax.set_ylim(0, 83)
ax.axis('off')
PANELS = []          # (x0, y0, x1, y1) of every panel, for the layout check


def tints(col, k=5):
    dark = np.array(to_rgb(PAL[col][1]))
    return [tuple(1 - w * (1 - dark)) for w in np.linspace(0.13, 0.95, k)]


def text_right_of(t, pad):
    fig.canvas.draw()
    return t.get_window_extent().transformed(ax.transData.inverted()).x1 + pad


def panel(x0, y0, x1, y1, col, title, sub):
    border, _, tc, _, tint, _ = PAL[col]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=1.2',
                                fc=tint, ec=border, lw=2.2, zorder=1))
    t = ax.text(x0 + 1.5, y1 - 2.85, title, fontsize=FS_TITLE, fontweight='bold', color=tc, va='center', zorder=5)
    ax.text(text_right_of(t, 0.7), y1 - 2.85, sub, fontsize=FS_SUB, color=tc, va='center', zorder=5)
    PANELS.append((x0, y0, x1, y1))


def inner(x0, y0, x1, y1, col, fill='white'):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=0.8',
                                fc=fill, ec=PAL[col][3], lw=1.25, zorder=2))


def formula_box(x0, y0, x1, y1, col, lines, size=FS_FORM):
    inner(x0, y0, x1, y1, col, fill=PAL[col][5])
    for k, s in enumerate(lines):
        y = y1 - (y1 - y0) * (k + 0.5) / len(lines)
        ax.text((x0 + x1) / 2, y, s, fontsize=size, ha='center', va='center', color=INK, zorder=6)


def heat(x0, y0, z, cw, col, label=None, dims=None, lsize=FS_LAB, ldy=2.25):
    """Matrix z drawn with its lower-left corner at (x0, y0); five tints from the smallest to the largest entry."""
    z = np.atleast_2d(z)
    nr, nc = z.shape
    lo, hi = z.min(), z.max()
    lev = np.clip(((z - lo) / (hi - lo + 1e-12) * 5).astype(int), 0, 4)
    tl = tints(col)
    for i in range(nr):
        for j in range(nc):
            ax.add_patch(Rectangle((x0 + j * cw, y0 + (nr - 1 - i) * cw), cw, cw, fc=tl[lev[i, j]],
                                   ec='white', lw=1.1, zorder=4))
    ax.add_patch(Rectangle((x0, y0), nc * cw, nr * cw, fc='none', ec=PAL[col][0], lw=1.3, zorder=5))
    cx = x0 + nc * cw / 2
    if label:
        ax.text(cx, y0 + nr * cw + ldy, label, fontsize=lsize, ha='center', va='center', color=INK, zorder=6)
    if dims:
        ax.text(cx, y0 - 1.65, dims, fontsize=FS_DIM, ha='center', va='center', color=GREY, zorder=6)
    return x0 + nc * cw


def op(x, y, s, size=28):
    ax.text(x, y, s, fontsize=size, ha='center', va='center', color=INK, zorder=6)


def arrow(x0, y0, x1, y1, col=NAVY, lw=3.0, ms=20, zorder=7, ls='-', style='-|>'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, lw=lw, color=col,
                                 zorder=zorder, linestyle=ls, shrinkA=0, shrinkB=0, joinstyle='miter',
                                 capstyle='butt'))


# ---------------------------------------------------------------------------------------------- top row

COST = np.array([[0.2, 1.4, 0.9, 2.0, 1.1],
                 [1.6, 0.3, 1.2, 0.8, 2.2],
                 [1.0, 1.9, 0.4, 1.5, 0.6],
                 [2.1, 0.7, 1.8, 0.5, 1.3]])
ST = roam_state(COST, steps=3, eta=0.45)
GAUGE_SHIFT = np.array([0.9, -0.5, 0.3, -0.7])[:, None] + np.array([-0.4, 0.8, 0.0, -0.9, 0.5])[None, :]

TY0, TY1 = 45, 82
VIS0, VIS1, FOR0, FOR1 = 59.0, 76.3, 46.3, 57.6
CW = 1.7                                # cell width: the 4 x 5 matrices are 8.5 x 6.8
MW, MH = 5 * CW, 4 * CW
MY = 63.6                               # lower edge of the matrices
MID = MY + MH / 2
OPW = 4.4                               # width of an operator slot
TOP = [(1.0, 35.2, 'blue', 'Sinkhorn chart', '(current iterate)'),
       (38.2, 72.0, 'orange', 'Euclidean gradient', '(any loss)'),
       (75.0, 114.5, 'green', 'Fisher gauge', '(reduced gradient)'),
       (117.5, 157.2, 'purple', 'Adaptive moments', '(no transport)'),
       (160.2, 192.0, 'teal', 'Dual step', '(exact geodesic)')]


def row(k, widths):
    """Left edges of items of the given widths, centred in the inner box of top panel k."""
    x0, x1 = TOP[k][0] + 1.5, TOP[k][1] - 1.5
    x = x0 + (x1 - x0 - sum(widths)) / 2
    out = []
    for w in widths:
        out.append(x)
        x += w
    return out


for x0, x1, col, title, sub in TOP:
    panel(x0, TY0, x1, TY1, col, title, sub)
    inner(x0 + 1.5, VIS0, x1 - 1.5, VIS1, col)
for (_, xa, *_), (xb, *_) in zip(TOP[:-1], TOP[1:]):
    arrow(xa - 0.15, MID, xb + 0.05, MID, lw=3.4, ms=21)

# 1. Sinkhorn chart: Theta_t -> X_t
a, b, c = row(0, [MW, 9.6, MW])
heat(a, MY, ST['theta'], CW, 'teal', r'$\Theta_t$', r'$m\times n$')
arrow(b + 0.7, MID, c - 0.7, MID, lw=2.6, ms=17)
ax.text(b + 4.8, MID + 1.9, r'$S\circ\exp$', fontsize=FS_TXT, ha='center', va='center', color=INK, zorder=6)
heat(c, MY, ST['x'], CW, 'blue', r'$X_t$', r'$m\times n$')
formula_box(TOP[0][0] + 1.5, FOR0, TOP[0][1] - 1.5, FOR1, 'blue',
            [r'$X_t=S(\exp\Theta_t)\in\mathcal{U}(a,b)$', r'$\Theta_t\mathbf{1}=0,\quad\Theta_t^{\top}\mathbf{1}=0$'])

# 2. Euclidean gradient: G_t and G_t + alpha (+) beta define the same differential
a, b, c = row(1, [MW, 5.6, MW])
heat(a, MY, ST['g'], CW, 'orange', r'$G_t$', r'$m\times n$')
op(b + 2.8, MID, r'$\equiv$', 26)
heat(c, MY, ST['g'] + GAUGE_SHIFT, CW, 'orange', r'$G_t+\alpha\oplus\beta$', r'$m\times n$', lsize=21)
formula_box(TOP[1][0] + 1.5, FOR0, TOP[1][1] - 1.5, FOR1, 'orange',
            [r'$G_t=\nabla\ell(X_t;\zeta_t)$', r'$\langle\alpha\oplus\beta,V\rangle=0$ for $V\in\mathcal{T}$'])

# 3. Fisher gauge: G_t - alpha (+) beta = G^_t
a, b, c, d, e = row(2, [MW, OPW, MW, OPW, MW])
heat(a, MY, ST['g'], CW, 'orange', r'$G_t$', r'$m\times n$')
op(b + OPW / 2, MID, r'$-$')
heat(c, MY, ST['al'][:, None] + ST['be'][None, :], CW, 'green', r'$\alpha\oplus\beta$',
     r'$\alpha\in\mathbb{R}^m,\,\beta\in\mathbb{R}^n$')
op(d + OPW / 2, MID, r'$=$')
heat(e, MY, ST['gh'], CW, 'orange', r'$\widehat{G}_t$', r'$m\times n$')
formula_box(TOP[2][0] + 1.5, FOR0, TOP[2][1] - 1.5, FOR1, 'green',
            [r'$(X_t\odot\widehat{G}_t)\mathbf{1}=0,\quad(X_t\odot\widehat{G}_t)^{\top}\mathbf{1}=0$',
             r'3 warm-started sweeps, rate $\sigma_2(X_t)^2$'])

# 4. Adam moments: m^_t / (sqrt(v^_t) + eps) = u_t
a, b, c, d, e = row(3, [MW, OPW, MW, OPW, MW])
heat(a, MY, ST['mh'], CW, 'purple', r'$\hat m_t$', r'$m\times n$')
op(b + OPW / 2, MID, r'$\oslash$', 23)
heat(c, MY, ST['sv'], CW, 'purple', '$\\sqrt{\\hat v_t}+ϵ$', r'$m\times n$', lsize=21)  # lunate epsilon, as in the paper
op(d + OPW / 2, MID, r'$=$')
heat(e, MY, ST['u'], CW, 'purple', r'$u_t$', r'$m\times n$')
formula_box(TOP[3][0] + 1.5, FOR0, TOP[3][1] - 1.5, FOR1, 'purple',
            [r'$m_t=\beta_1m_{t-1}+(1-\beta_1)\widehat{G}_t$', r'$v_t=\beta_2v_{t-1}+(1-\beta_2)\widehat{G}_t^{\odot2}$'])

# 5. Dual step: X_t (.) exp(-eta u_t) -> S -> X_{t+1}
a, b, c = row(4, [MW, 7.6, MW])
heat(a, MY, ST['y'], CW, 'blue', r'$X_t\odot e^{-\eta_tu_t}$', r'$m\times n$', lsize=20)
arrow(b + 0.7, MID, c - 0.7, MID, lw=2.6, ms=17)
ax.text(b + 3.8, MID + 1.9, r'$S$', fontsize=FS_TXT, ha='center', va='center', color=INK, zorder=6)
heat(c, MY, ST['x1'], CW, 'blue', r'$X_{t+1}$', r'$\in\mathcal{U}(a,b)$')
# the double centring C is upright sans serif, as in the paper: set it in the text font
formula_box(TOP[4][0] + 1.5, FOR0, TOP[4][1] - 1.5, FOR1, 'teal',
            [r'$\Theta_{t+1}=\,$C$(\Theta_t-\eta_tu_t)$', r'$X_{t+1}=S(X_t\odot e^{-\eta_tu_t})$'])

# loop back to the first panel
xr, xl, yl = (TOP[4][0] + TOP[4][1]) / 2, (TOP[0][0] + TOP[0][1]) / 2, 42.35
ax.add_patch(FancyArrowPatch(path=mpl.path.Path([(xr, TY0), (xr, yl), (xl, yl), (xl, TY0 + 0.05)]),
                             arrowstyle='-|>', mutation_scale=17, lw=2.6, color=LOOP, zorder=3,
                             joinstyle='round', capstyle='butt'))
ax.text((xl + xr) / 2, yl, r'Next iteration: $\Theta_t\leftarrow\Theta_{t+1}$, with warm-started Sinkhorn and '
        r'centring potentials', fontsize=FS_TXT, ha='center', va='center', color=LOOP, zorder=6,
        bbox=dict(boxstyle='square,pad=0.3', fc='white', ec='none'))

# ---------------------------------------------------------------------------------------------- bottom row

BY0, BY1 = 7, 39.6
panel(1, BY0, 75.5, BY1, 'orange', 'Why the Fisher gauge', r'($3\times3$ assignment, cost $C_M$, $M=10$)')
panel(78.5, BY0, 134, BY1, 'blue', 'Steps stay inside', r'(Birkhoff polytope, $n=3$)')
panel(137, BY0, 192, BY1, 'green', 'Cost of one step', r'($n=1024$, one CPU thread)')

# B1: the cost C_M with the two limits, and the cost along the normalized steps
inner(2.5, 8.5, 74.0, 35.3, 'orange')
M = 10.0
CM = np.array([[2 * M, 3, 1], [1, 1, 2 * M], [M, 2, M]])
cu, xu = normalized_costs(CM, 'uniform', 80, 0.1)
cf, xf = normalized_costs(CM, 'fisher', 80, 0.1)
best = min(itertools.permutations(range(3)), key=lambda s: (CM * perm_matrix(s)).sum())
lim_u, lim_f = np.argmax(xu, 1), np.argmax(xf, 1)
assert tuple(lim_f) == best and abs((CM * perm_matrix(lim_f)).sum() - 4) < 1e-9
assert abs((CM * perm_matrix(lim_u)).sum() - (M + 2)) < 1e-9 and abs(cu[-1] - (M + 2)) < 0.05   # O(1/t), Thm 1
FISH_FILL = '#D3EEDC'
NUM = [[r'$2M$', r'$3$', r'$1$'], [r'$1$', r'$1$', r'$2M$'], [r'$M$', r'$2$', r'$M$']]
c4, mx0, my0 = 4.3, 5.6, 12.6
for i in range(3):
    for j in range(3):
        xx, yy = mx0 + j * c4, my0 + (2 - i) * c4
        ax.add_patch(Rectangle((xx, yy), c4, c4, fc=FISH_FILL if lim_f[i] == j else 'white', ec=PAL['orange'][0],
                               lw=1.1, zorder=4))
        if lim_u[i] == j:
            ax.add_patch(Rectangle((xx + 0.45, yy + 0.45), c4 - 0.9, c4 - 0.9, fc='none', ec=RED, lw=2.4, zorder=5))
        ax.text(xx + c4 / 2, yy + c4 / 2, NUM[i][j], fontsize=FS_TXT, ha='center', va='center', color=INK, zorder=6)
ax.text(mx0 + 1.5 * c4, my0 + 3 * c4 + 2.2, r'$C_M$', fontsize=FS_LAB, ha='center', va='center', color=INK)
gx0, gx1, gy0, gy1, ymax = 29.5, 71.0, 13.0, 29.8, 24.0
T = np.arange(len(cu))
X_ = lambda t: gx0 + (gx1 - gx0) * t / T[-1]
Y_ = lambda c: gy0 + (gy1 - gy0) * c / ymax
for cval in (4, M + 2):
    ax.plot([gx0, gx1], [Y_(cval), Y_(cval)], color='#D5D5D5', lw=1.0, ls=(0, (4, 3)), zorder=3)
ax.plot([gx0, gx0, gx1], [gy1 + 0.4, gy0, gy0], color='#8C8C8C', lw=1.2, zorder=3, solid_capstyle='butt')
for cval, s_ in [(4, '4'), (M + 2, '12'), (20, '20')]:
    ax.plot([gx0 - 0.5, gx0], [Y_(cval)] * 2, color='#8C8C8C', lw=1.2, zorder=3)
    ax.text(gx0 - 0.9, Y_(cval), s_, fontsize=FS_TICK, ha='right', va='center', color=GREY)
for t, s_ in [(0, '0'), (40, 'steps'), (80, '80')]:
    ax.text(X_(t), gy0 - 1.5, s_, fontsize=FS_TICK, ha='center', va='center', color=GREY)
ax.plot(X_(T), Y_(cu), color=RED, lw=2.6, zorder=5, solid_capstyle='round')
ax.plot(X_(T), Y_(cf), color=OURS, lw=2.6, zorder=5, solid_capstyle='round')
ax.text(gx0 + 0.6, gy1 + 2.4, r'cost $\langle C_M,X_t\rangle$', fontsize=FS_TXT, ha='left', va='center', color=INK)
ax.text(X_(80), gy1 + 2.4, r'ratio $(M+2)/4\to\infty$', fontsize=FS_TXT, ha='right', va='center', color=INK)
for yv, lab, colr, bold, ring in [(M + 2, r'uniform gauge C: $M+2$', RED, False, True),
                                  (4, r'Fisher gauge P$_X$ (ours): $4$', OURS, True, False)]:
    t_ = ax.text(X_(80), Y_(yv) + 1.6, lab, fontsize=FS_TXT, ha='right', va='center', color=colr,
                 fontweight='bold' if bold else 'normal')
    xl_ = text_right_of(t_, 0) - (t_.get_window_extent().width / fig.dpi) * 10
    sw = 1.75
    ax.add_patch(Rectangle((xl_ - sw - 0.7, Y_(yv) + 1.6 - sw / 2), sw, sw, fc='white' if ring else FISH_FILL,
                           ec=RED if ring else PAL['orange'][0], lw=2.0 if ring else 1.0, zorder=6))

# B2: the Birkhoff polytope B_3 as a hexagon; real dual steps and one Euclidean step of the same size
inner(80.0, 8.5, 132.5, 35.3, 'blue')
perms = list(itertools.permutations(range(3)))
par = lambda s: sum(s[i] > s[j] for i in range(3) for j in range(i + 1, 3)) % 2
even, odd = [p for p in perms if par(p) == 0], [p for p in perms if par(p) == 1]
order = [even[0], odd[0], even[1], odd[1], even[2], odd[2]]
VERT = np.array([[np.cos(np.pi / 2 + k * np.pi / 3), np.sin(np.pi / 2 + k * np.pi / 3)] for k in range(6)])
A = np.array([perm_matrix(s).ravel() for s in order])
LX, LY = np.linalg.lstsq(A, VERT[:, 0], rcond=None)[0], np.linalg.lstsq(A, VERT[:, 1], rcond=None)[0]
proj = lambda x: np.array([x.ravel() @ LX, x.ravel() @ LY])     # linear: permutation matrices -> hexagon vertices
C3 = np.array([[0.9, 0.5, 0.1], [0.6, 0.2, 0.8], [0.3, 0.7, 0.4]])   # optimum: vertex 5 (upper right)
theta, v, path, eta3 = np.zeros((3, 3)), np.zeros((3, 3)), [], 0.45
x3 = sinkhorn(theta)
path.append(proj(x3))
for t in range(1, 16):
    gh = fisher_gauge(x3, C3)[0]
    v = 0.999 * v + 0.001 * gh * gh
    u = gh / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    theta = centre(theta - eta3 * u)
    x3 = sinkhorn(theta)
    path.append(proj(x3))
path = np.array(path)
g3 = centre(C3)
xe = np.full((3, 3), 1 / 3) - eta3 * centre(g3 / (np.abs(g3) + 1e-8))    # first Euclidean Adam step, same eta
assert xe.min() < 0                                                         # it leaves the polytope
pe = proj(xe)
cxh, cyh, R = 92.3, 23.6, 9.3
P_ = lambda p: (cxh + R * p[0], cyh + R * p[1])
hexv = [P_(p) for p in VERT]
ax.add_patch(Polygon(hexv, closed=True, fc='#E6F0FC', ec=PAL['blue'][2], lw=1.9, zorder=3, joinstyle='round'))
for k in range(6):
    for l in range(k + 2, 6 if k else 5):        # B_3 has an edge between any two vertices: the diagonals, faint
        ax.plot([hexv[k][0], hexv[l][0]], [hexv[k][1], hexv[l][1]], color='#C9DAF3', lw=0.9, zorder=3)
for (px, py) in hexv:
    ax.add_patch(plt.Circle((px, py), 0.6, color=PAL['blue'][2], zorder=6))
ax.text(hexv[0][0] + 1.1, hexv[0][1] + 0.4, r'$P_\sigma$', fontsize=FS_TXT + 1, color=INK, va='center', zorder=7)
ax.text(hexv[5][0] + 0.9, hexv[5][1] + 1.3, r'$P_\star$', fontsize=FS_TXT + 1, color=INK, va='center', zorder=7)
ex, ey = P_(pe)
arrow(cxh, cyh, ex, ey, col=RED, lw=2.4, ms=15, zorder=6)
ax.text(ex + 1.2, ey, '✗', fontsize=19, color=RED, ha='center', va='center', fontfamily='DejaVu Sans', zorder=7)
pts = np.array([P_(p) for p in path])
ax.plot(pts[:, 0], pts[:, 1], color=OURS, lw=2.3, zorder=7, solid_capstyle='round')
for (px, py) in pts[1:7]:
    ax.add_patch(plt.Circle((px, py), 0.4, fc='white', ec=OURS, lw=1.6, zorder=8))
ax.add_patch(plt.Circle((cxh, cyh), 0.6, color=INK, zorder=8))
ax.text(cxh - 1.0, cyh - 0.1, r'$\bar X$', fontsize=FS_TXT + 1, color=INK, ha='right', va='center', zorder=8)
# legend of the two paths, under the hexagon
ly, lx = 10.75, 82.0
ax.plot([lx, lx + 3.0], [ly, ly], color=OURS, lw=2.3, zorder=7)
ax.add_patch(plt.Circle((lx + 1.5, ly), 0.4, fc='white', ec=OURS, lw=1.6, zorder=8))
lx = text_right_of(ax.text(lx + 3.8, ly, 'dual steps (ours)', fontsize=FS_TXT, color=OURS, va='center',
                           fontweight='bold'), 1.8)
arrow(lx, ly, lx + 3.0, ly, col=RED, lw=2.2, ms=13)
ax.text(lx + 3.8, ly, 'Euclidean', fontsize=FS_TXT, color=RED, va='center')
formula_box(108.2, 13.4, 131.0, 33.4, 'blue', [r'$X_{t+1}\in\mathcal{U}(a,b)$ for all $\eta_t$',
                                             r'$d_\times(X_t,X_{t+1})\leq4\kappa\eta_t$',
                                             r'$e^{-2p\kappa\eta_t}\leq\frac{X_{t+1,ij}}{X_{t,ij}}\leq e^{2p\kappa\eta_t}$'],
            size=FS_TXT)

# B3: time of one step, linear scale
inner(138.5, 8.5, 190.5, 35.3, 'green')
cost = json.load(open(os.path.join(HERE, 'data', 'cost_bench.json')))['1024']
rows = [('proj_adam', 'Projected Adam'), ('logit_adam_k20', 'Sinkhorn logits, unrolled'),
        ('radam', 'Riemannian Adam'), ('logit_adam', 'Sinkhorn logits, implicit'),
        ('ours', 'ROAM (ours)'), ('md', 'Mirror descent')]
rows.sort(key=lambda r: -cost[r[0]])
bx0, bw, ybase = 163.0, 18.2, 12.0
scale = bw / max(cost.values())
for k, (key, name) in enumerate(rows):
    y = 31.6 - k * 3.6
    ours = key == 'ours'
    ax.text(140.2, y, name, fontsize=FS_TXT, ha='left', va='center', color=OURS if ours else INK,
            fontweight='bold' if ours else 'normal', zorder=6)
    w = cost[key] * scale
    ax.add_patch(Rectangle((bx0, y - 1.15), w, 2.3, fc=OURS if ours else '#C7CCD3', ec='none', zorder=5))
    ax.text(bx0 + w + 0.6, y, f'{cost[key]:.0f} ms', fontsize=FS_TICK, ha='left', va='center', zorder=6,
            color=OURS if ours else '#4A4A4A', fontweight='bold' if ours else 'normal')
ax.plot([bx0, bx0], [ybase, 33.6], color='#8C8C8C', lw=1.2, zorder=6)
ax.plot([bx0, bx0 + bw], [ybase, ybase], color='#8C8C8C', lw=1.2, zorder=6)
for sval, lab in [(0, '0'), (1000, '1 s'), (2000, '2 s')]:
    ax.plot([bx0 + sval * scale] * 2, [ybase, ybase + 0.55], color='#8C8C8C', lw=1.2, zorder=6)
    ax.text(bx0 + sval * scale, ybase - 1.55, lab, fontsize=FS_TICK, ha='center', va='center', color=GREY, zorder=6)

# ---------------------------------------------------------------------------------------------- legend

items = [('blue', r'iterate $X$'), ('teal', r'Sinkhorn coordinates $\Theta$'), ('orange', r'gradients $G,\widehat{G}$'),
         ('green', r'potentials $\alpha,\beta$'), ('purple', r'moments $\hat m,\hat v,u$')]
x = 20.0
for col, name in items:
    tl = tints(col)
    for q, (dx, dy) in enumerate([(0, 1), (1, 1), (0, 0), (1, 0)]):
        ax.add_patch(Rectangle((x + dx * 1.3, 2.0 + dy * 1.3), 1.3, 1.3, fc=tl[[4, 1, 2, 3][q]], ec='white',
                               lw=0.8, zorder=5))
    ax.add_patch(Rectangle((x, 2.0), 2.6, 2.6, fc='none', ec=PAL[col][0], lw=1.1, zorder=6))
    x = text_right_of(ax.text(x + 3.5, 3.3, name, fontsize=FS_TXT + 0.5, va='center', color=INK, zorder=6), 3.8)
arrow(x, 3.3, x + 5.5, 3.3, lw=3.0, ms=17)
x = text_right_of(ax.text(x + 6.5, 3.3, 'one step', fontsize=FS_TXT + 0.5, va='center', color=INK), 3.8)
arrow(x, 3.3, x + 5.5, 3.3, col=LOOP, lw=2.6, ms=16)
ax.text(x + 6.5, 3.3, 'next iteration', fontsize=FS_TXT + 0.5, va='center', color=INK)


# ---------------------------------------------------------------------------------------------- layout check

def layout_check():
    fig.canvas.draw()
    inv = ax.transData.inverted()
    boxes = []
    for t in ax.texts:
        if not t.get_text().strip():
            continue
        bb = t.get_window_extent().transformed(inv)
        boxes.append((t.get_text(), bb))
    bad = 0
    for s, bb in boxes:
        if bb.x0 < 0.2 or bb.x1 > 192.8 or bb.y0 < 0.2 or bb.y1 > 82.8:
            print('outside canvas:', s); bad += 1
        anchor = ((bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2)
        for (x0, y0, x1, y1) in PANELS:
            if x0 <= anchor[0] <= x1 and y0 <= anchor[1] <= y1:
                if bb.x0 < x0 + 0.5 or bb.x1 > x1 - 0.5 or bb.y0 < y0 + 0.4 or bb.y1 > y1 - 0.4:
                    print(f'crosses its panel: {s!r} [{bb.x0:.1f},{bb.x1:.1f}]x[{bb.y0:.1f},{bb.y1:.1f}]'); bad += 1
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 0.15 and oy > 0.15:
                print(f'overlap: {boxes[i][0]!r} / {boxes[j][0]!r} ({ox:.2f} x {oy:.2f})'); bad += 1
    print('layout check:', 'OK' if bad == 0 else f'{bad} problems')


if __name__ == '__main__':
    layout_check()
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, 'overview_flow.png'), dpi=200, facecolor='white')
    fig.savefig(os.path.join(OUT, 'overview_flow.pdf'), facecolor='white')
    print('saved')
