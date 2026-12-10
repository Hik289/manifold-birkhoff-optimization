"""Main-text table: constants of Section 4 predicted against measured on problems with known answers
(data/theory_sims.json, data/vertex_sims.json, data/vertex_rates.json)."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, 'data', 'theory_sims.json')))
V = json.load(open(os.path.join(HERE, 'data', 'vertex_sims.json')))
VR = json.load(open(os.path.join(HERE, 'data', 'vertex_rates.json')))

fam_ok = all(abs(f['uniform'] - (f['M'] + 2)) < 1e-9 for f in V['family'])
pred_c, meas_c = [], []
for x in T['centring']:
    e = np.array(x['errs']); k = np.arange(len(e))
    idx = [i for i in range(5, len(e)) if e[i] > 1e-12]
    meas_c.append(np.exp(np.polyfit(k[idx], np.log(e[idx]), 1)[0])); pred_c.append(x['sigma2'] ** 2)
C = T['curvature']
kup = max(c['kmax'] * c['amin'] * c['gap'] for c in C)
klo = min(c['kmin'] * c['amin'] * c['gap'] for c in C)
s = T['steps']; p = 30
bound = 2 * p * s['kappa'] * s['lr']['ours']; step = max(s['curves']['ours'])
cent = [m / p_ for m, p_ in zip(meas_c, pred_c)]
mdr = [x['ratio'] for x in VR['md']]
sg = [VR['sign'][k][q] for k in VR['sign'] for q in ('min', 'max')]
rng = lambda lo, hi: f'${lo:.2f}$' if f'{lo:.2f}' == f'{hi:.2f}' else f'${lo:.2f}$\\textendash${hi:.2f}$'
sgr = [x / np.exp(-2 * VR['eta_sign']) for x in sg]
rows = [
    (r'Uniform-gauge cost on $C_M$', r'prop:e-uniform-example', r'$M+2$', r'$M+2$' if fam_ok else 'differs'),
    (r'Centring rate $\div\,\sigma_2(X)^2$', r'prop:main-centring', r'$\le1$', rng(min(cent), max(cent))),
    (r'Curvature $\times\,\amin\gap(X)$', r'prop:main-curvature', r'$[-1,\tfrac12]$', f'$[{klo:.2f},{kup:.2f}]$'),
    (r'Log-change per step', r'prop:main-steps', f'$\\le{bound:.1f}$', f'${step:.2f}$'),
    (r'Mirror-descent rate $\div\,\eta c\delta^\star$', r'thm:main-vertex', r'$1$', rng(min(mdr), max(mdr))),
    (r'Sign-step ratio $\div\,e^{-2\eta}$', r'thm:main-vertex', r'$1$',
     f'${min(sgr):.3f}$' if f'{min(sgr):.3f}' == f'{max(sgr):.3f}' else f'${min(sgr):.3f}$\\textendash${max(sgr):.3f}$'),
]
L = [r'\begin{table}[t]', r'\centering',
     r'\caption{\textbf{Predicted versus measured constants.} Result: the statement that predicts the quantity '
     r'(problems in \Cref{app:protocol}). Sign-step ratio: $\mathcal M(X_{t+1})/\mathcal M(X_t)$ for '
     r'$\beta_1=\beta_2=0$.}',
     r'\label{tab:constants}', r'\small', r'\colortables', r'\setlength{\tabcolsep}{3pt}',
     r'\begin{tabularx}{\linewidth}{@{\hspace{3pt}}>{\raggedright\arraybackslash}Xccc@{\hspace{3pt}}}',
     r'\rowcolor{headbg} Quantity & Result & Predicted & Measured\\', r'\midrule']
for q, ref, pr, me in rows:
    L.append(f'{q} & \\ref{{{ref}}} & {pr} & {me}' + r'\\')
L += [r'\bottomrule', r'\end{tabularx}', r'\vspace{-1.2em}', r'\end{table}']
open(os.path.join(HERE, 'output', 'tab_constants.tex'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
