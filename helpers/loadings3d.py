"""3D loadings plot (PC1 vs PC2 vs PC3) for the stochastic Game of Life simulation results.
Usage: python loadings3d.py <folder_with_csvs> [output.png] [elev] [azim]"""
import sys, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

folder = sys.argv[1] if len(sys.argv) > 1 else 'data'
out = sys.argv[2] if len(sys.argv) > 2 else 'loadings3d.png'
elev = float(sys.argv[3]) if len(sys.argv) > 3 else 20
azim = float(sys.argv[4]) if len(sys.argv) > 4 else -25

df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{folder}/*.csv'))], ignore_index=True)
area = df.height * df.width
df['log_area'] = np.log10(area)
df['alive_frac'] = df.alive / area
df['inactive_frac'] = df.inactive / area
df['log_time_per_cell'] = np.log10(df.time / area / df.generations)
features = ['log_area', 'fill_chance', 'update_chance', 'survival_chance',
            'log_time_per_cell', 'alive_frac', 'inactive_frac']
pca = PCA().fit(StandardScaler().fit_transform(df[features]))
L = pca.components_[:3].T                      # (features, 3)
evr = pca.explained_variance_ratio_[:3]

fig = plt.figure(figsize=(9, 8))
ax = fig.add_subplot(111, projection='3d')

# unit sphere (wireframe) as reference for the maximum possible loading length
u, v = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color='lightgray', lw=.3, alpha=.6)
for k, c in enumerate(['C3', 'C2', 'C0']):     # coordinate axes
    d = np.zeros(3); d[k] = 1.15
    ax.plot(*np.c_[-d, d], c='k', lw=.6)

colors = plt.cm.tab10(np.arange(len(features)))
for name, (x, y, z), col in zip(features, L, colors):
    ax.quiver(0, 0, 0, x, y, z, color=col, lw=2, arrow_length_ratio=.08)
    ax.plot([x, x], [y, y], [0, z], c=col, lw=.6, ls=':')      # drop line to the PC1-PC2 plane
    ax.scatter([x], [y], [0], c=[col], s=8)
    # label just beyond the tip; near-zero vectors get a fixed offset to avoid sitting on the origin
    p = np.array([x, y, z]) * 1.2 if np.linalg.norm([x, y, z]) > .1 else np.array([-.12, -.12, .12])
    ax.text(*p, name, color=col, fontsize=9, ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=.75))

ax.set_xlabel(f'PC1 ({evr[0]:.0%})'); ax.set_ylabel(f'PC2 ({evr[1]:.0%})'); ax.set_zlabel(f'PC3 ({evr[2]:.0%})')
ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1); ax.set_box_aspect((1, 1, 1))
ax.set_title('Loadings in PC1-PC2-PC3 space (dotted: projection onto PC1-PC2 plane)')
ax.view_init(elev=elev, azim=azim)
plt.tight_layout(); plt.savefig(out, dpi=130)
