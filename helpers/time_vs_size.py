"""Mean run time vs grid size, one line per update_chance.
Usage: python time_vs_size.py <folder_with_csvs> [output.png]"""
import sys, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import colormaps

folder = sys.argv[1] if len(sys.argv) > 1 else 'simulation_results'
out = sys.argv[2] if len(sys.argv) > 2 else 'time_vs_size.png'

df = pd.concat([pd.read_csv(f, usecols=['height', 'update_chance', 'time']) for f in sorted(glob.glob(f'{folder}/*.csv'))],
               ignore_index=True)
df['update_chance'] = df.update_chance.round(2)
g = df.groupby(['update_chance', 'height']).time.mean().reset_index()   # mean over survival, fill, trials

ups = np.sort(g.update_chance.unique())
norm = Normalize(ups.min(), ups.max())
cmap = "viridis"
colormap = colormaps[cmap]

fig, ax = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
for a, log in zip(ax, [False, True]):
    for u in ups:
        #colors = colormap(norm)
        s = g[g.update_chance == u]
        a.plot(s.height, s.time, c=colormap(u), lw=1.3)
    a.set_xlabel('grid size (height = width)'); a.set_ylabel('mean time')
    if log: a.set_xscale('log'); a.set_yscale('log'); a.set_title('log-log')
    else: a.set_title('linear')
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
fig.colorbar(sm, ax=ax, fraction=.04, pad=.02).set_label('update_chance')

plt.show()

# empirical scaling exponent time ~ size^k per update_chance
k = {u: np.polyfit(np.log(g[g.update_chance == u].height), np.log(g[g.update_chance == u].time), 1)[0] for u in ups}
print('exponent k (time ~ size^k): min %.2f, max %.2f' % (min(k.values()), max(k.values())))
print(g.pivot(index='height', columns='update_chance', values='time').iloc[[0, 9, 19, 29, 39], [0, 9, 19]].round(1))
