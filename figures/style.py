"""Shared plotting style for all data figures (Times/STIX, exact print widths)."""
import matplotlib as mpl

COL = 3.25      # ICML column width (in)
FULL = 6.75     # ICML text width (in)

NAME = {
    'ours': 'ROAM (ours)',
    'logit_adam': 'Sinkhorn logits + Adam (exact)',
    'logit_adam_k20': 'Sinkhorn logits + Adam',
    'md': 'Mirror descent',
    'mdm': 'Mirror descent + momentum',
    'radam': 'Riemannian Adam',
    'proj_adam': 'Projected Adam',
    'eradam': 'scalar second moment',
    'ours_fact': 'factored second moment',
    'ours_uniform': 'uniform gauge',
    'wm': 'Weight matching',
    'ste': 'Straight-through',
    'naive': 'Naive averaging',
    'identity': 'No unscrambling',
    'oracle': 'True permutation',
}
COLOR = {
    'ours': '#0b8a3c', 'logit_adam': '#2f6fd0', 'logit_adam_k20': '#6f9fe3', 'md': '#e09f3e', 'mdm': '#c77d1f',
    'radam': '#8e5ab5', 'proj_adam': '#7a7a7a', 'eradam': '#7fc99a', 'ours_fact': '#b9e2c6', 'ours_uniform': '#c0392b',
    'wm': '#9c6b4e', 'ste': '#5d6d7e', 'naive': '#bdbdbd', 'identity': '#bdbdbd', 'oracle': '#333333',
}


def setup():
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Liberation Serif', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'axes.spines.top': False, 'axes.spines.right': False,
        'lines.linewidth': 1.2, 'legend.frameon': False,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.01, 'pdf.fonttype': 42,
        'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
    })


def panel_label(ax, s):
    ax.set_title(s, fontsize=8, pad=3.5, fontweight='bold')
