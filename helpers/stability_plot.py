"""Stability of alive/inactive fractions vs grid size.
Writes <output>_spread.png (SD vs size) and <output>_extinction.png (extinction events).
Usage: python stability_plot.py <folder_with_csvs> [output_prefix]"""
import sys, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

folder = sys.argv[1] if len(sys.argv) > 1 else 'data'
prefix = sys.argv[2] if len(sys.argv) > 2 else 'stability'
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{folder}/*.csv'))], ignore_index=True)
for c in ['fill_chance', 'update_chance', 'survival_chance']: df[c] = df[c].round(2)
area = df.height * df.width
df['alive_frac'] = df.alive / area; df['inactive_frac'] = df.inactive / area
key = ['height', 'fill_chance', 'update_chance', 'survival_chance']        # 5 trials each
sd = df.groupby(key)[['alive_frac', 'inactive_frac']].std().reset_index()   # trial-to-trial SD
rms = lambda s: np.sqrt((s ** 2).mean())
L = np.sort(df.height.unique())

# ---- image 1: spread vs grid size ------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.9), constrained_layout=True)
for v, c in [('alive_frac', 'C0'), ('inactive_frac', 'C1')]:
    r = sd.groupby('height')[v].apply(rms)
    ax[0].loglog(r.index, r.values, 'o-', c=c, ms=3, label=v)
ax[0].loglog(L, 1.03 / L, 'k--', lw=1, label='1.03 / size  (= 1 / sqrt(cells))')
ax[0].set_xlabel('grid size (cells per side)'); ax[0].set_ylabel('SD across 5 trials (RMS over parameters)')
ax[0].set_title('Trial-to-trial spread of the fractions'); ax[0].legend()

p = sd.groupby(['update_chance', 'height']).alive_frac.apply(rms).reset_index()
cm = plt.cm.viridis; ups = np.sort(p.update_chance.unique())
for u in ups:
    s = p[p.update_chance == u]; ax[1].loglog(s.height, s.alive_frac, c=cm((u - ups.min()) / np.ptp(ups)), lw=1.2)
sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(ups.min(), ups.max()))
fig.colorbar(sm, ax=ax[1], fraction=.05, pad=.02).set_label('update_chance')
ax[1].set_xlabel('grid size (cells per side)'); ax[1].set_ylabel('SD of alive_frac')
ax[1].set_title('alive_frac spread by update_chance')
fig.savefig(f'{prefix}_spread.png', dpi=120); plt.close(fig)

# ---- image 2: extinction events --------------------------------------------------------------
# extinction: run ends (almost) empty although the parameter set normally keeps the grid populated
med = df.groupby(['fill_chance', 'update_chance', 'survival_chance']).alive_frac.transform('median')
df['extinct'] = (df.alive_frac < 0.01) & (med > 0.05)
counts = df.groupby('update_chance').extinct.sum()                          # all grid sizes, all runs
ext = df[df.update_chance >= 0.95].groupby('height').extinct.mean()          # filtered: update_chance >= 0.95

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
ax[0].bar(counts.index, counts.values, width=0.04, color='C3')
ax[0].set_xlabel('update_chance'); ax[0].set_ylabel('number of extinction events (all grid sizes)')
ax[0].set_title(f'Extinction events by update_chance (total {int(counts.sum())})')
ax[1].semilogx(ext.index, ext.values * 100, 'o-', c='C3', ms=3)
ax[1].set_xlabel('grid size (cells per side)'); ax[1].set_ylabel('runs ending (almost) empty [%]')
ax[1].set_title('Extinction events vs grid size, update_chance >= 0.95')
fig.savefig(f'{prefix}_extinction.png', dpi=120); plt.close(fig)
print('events by update_chance (non-zero):', counts[counts > 0].to_dict())
print('filtered rate % at 100/200/500:', (ext * 100).round(2).loc[[100, 200, 500]].to_dict())
