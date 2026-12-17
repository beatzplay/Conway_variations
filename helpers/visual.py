from matplotlib import pyplot as plt
from matplotlib import pylab as pyl
from matplotlib import colormaps
from matplotlib.patches import Circle
import csv
import os
import pandas as pd
import numpy as np
from matplotlib.colors import Normalize
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def analyse_df(dataframe:pd.DataFrame)->pd.DataFrame:
    # average over trials per simulation
    groups = dataframe.groupby(["height", "width","fill_chance","update_chance","survival_chance","wrap","generations"])
    grouped = groups.agg(
        {
            "time": "mean",
            "alive":"mean",
            "inactive": "mean",
        }
    ).reset_index()
    return grouped

def scatterplot(dataset, xaxis: str, yaxis: str, normalize:str|None):
    plt.figure()
    fig,ax = plt.subplots()
    if normalize != None:
        ax.scatter(dataset[xaxis],dataset[yaxis]/dataset[normalize])    
    else:
        ax.scatter(dataset[xaxis],dataset[yaxis])
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1), cmap=cmap_name), ax=ax, label = "Chance to update each cell")
    fig.show()

cmap_name = "viridis"
colormap = colormaps[cmap_name]


current_directory = os.getcwd()
# read in csv data
data_sets = [filename  for filename in os.listdir(current_directory) if (filename[-4::] == ".csv")]
full_data = pd.concat((pd.read_csv(filename) for filename in data_sets), ignore_index=True)


full_data = full_data.round(3)

data = analyse_df(full_data)
#data = data[data["fill_chance"]==0.5]

full_data["area"] = full_data["width"]*full_data["height"]
full_data["log_area"] = np.log10(full_data["area"])
full_data["alive_frac"] = full_data["alive"]/full_data["area"]
full_data["inactive_frac"] = full_data["inactive"]/full_data["area"]
full_data["log_time_per_cell"] = np.log10(full_data["time"]/(full_data["area"]*full_data["generations"]))


# flags
pca_flag = 0
time_flag = 0
fractions_flag = 1


if pca_flag:
    #PCA
    # reduce unneccessary data, remaining: area,fill_chance,update_chance,generations,time,alive,inactive,survival_chance

    features = ['log_area', 'fill_chance', 'update_chance', 'survival_chance',
                'log_time_per_cell', 'alive_frac', 'inactive_frac']
    pca = PCA().fit(StandardScaler().fit_transform(full_data[features]))
    L = pd.DataFrame(pca.components_.T, index=features,
                    columns=[f'PC{i+1}({v:.0%})' for i, v in enumerate(pca.explained_variance_ratio_)])
    print(L.round(3).to_string())



    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={'width_ratios': [1.1, 1]})
    im = ax[0].imshow(L.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax[0].set_xticks(range(len(L.columns)), L.columns)
    ax[0].set_yticks(range(len(features)), features)
    for i in range(L.shape[0]):
        for j in range(L.shape[1]):
            ax[0].text(j, i, f'{L.values[i, j]:.2f}', ha='center', va='center', fontsize=8,
                    color='white' if abs(L.values[i, j]) > .6 else 'black')
    ax[0].set_title('Loadings, all components')
    plt.colorbar(im, ax=ax[0], fraction=.046)
    

    ax[1].add_patch(Circle((0, 0), 1, fill=False, ls=':', color='gray'))
    xy = L.values[:, :2]
    for x, y in xy:
        ax[1].annotate('', (x, y), (0, 0), arrowprops=dict(arrowstyle='->', color='C0'))
    
    # label positions: just beyond the arrow tip, then pushed apart vertically while boxes overlap
    w = np.array([0.026 * len(n) for n in features])   # approx. label width in data units
    sgn = np.where(xy[:, 0] >= 0, 1, -1)
    lab = xy.copy()
    lab[:, 0] += sgn * (w / 2 + 0.03)                  # label sits beside the tip, not on the arrow
    short = np.linalg.norm(xy, axis=1) < 0.1           # near-zero loadings: label below-left of the origin
    lab[short] = [-0.18, -0.09]
    h = 0.09                                           # approx. label height
    for _ in range(300):
        moved = False
        for i in range(len(lab)):
            for j in range(i + 1, len(lab)):
                dx, dy = lab[j] - lab[i]
                if abs(dx) < (w[i] + w[j]) / 2 and abs(dy) < h:
                    s = 1 if dy >= 0 else -1
                    push = (h - abs(dy)) / 2 + 1e-3
                    lab[i, 1] -= s * push
                    lab[j, 1] += s * push
                    moved = True
        if not moved: break
    for (name, (lx, ly), (x, y)) in zip(features, lab, xy):
        ax[1].text(lx, ly, name, fontsize=9, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0))
        if abs(ly - y) > 0.04 and np.hypot(x, y) > 0.1:  # label displaced vertically: leader line to tip
            pass
            #ax[1].plot([x, lx], [y, ly], c='gray', lw=.5)
    ax[1].axhline(0, c='k', lw=.4)
    ax[1].axvline(0, c='k', lw=.4)
    ax[1].set_xlim(-1.1, 1.1)
    ax[1].set_ylim(-1.1, 1.1)
    ax[1].set_aspect('equal')
    ax[1].set_xlabel(L.columns[1].replace('\n', ' '))
    ax[1].set_ylabel(L.columns[2].replace('\n', ' '))
    ax[1].set_title('Loadings, PC1 vs PC2')
    #plt.show()
    
    
data["area"] = data["width"]*data["height"]

if time_flag:
    

    # arbitrary start for initial density
    data = data[data["fill_chance"] == 0.5]

    #data = data[data["update_chance"] == 1.0]
    #data = data[data["survival_chance"] == 0.5]

    data = data.reset_index()
    plt.scatter(full_data["area"],full_data["time"],c=full_data["update_chance"],cmap=colormap)


    plt.figure(0)
    fig1, ax1 = plt.subplots()
    #fig1.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1), cmap=colormap ), ax=ax1, label = "Chance to update each cell")

    #ax1.scatter(data["area"],data["time"]*2,c=data["update_chance"],cmap=colormap)
    grouped = [group for _, group in data.groupby("update_chance")]
    colors = colormap(np.linspace(0,1, len(grouped)))
    for i,line in enumerate(grouped):
        ax1.plot(np.log10(line["area"]),np.log10(line["time"]*1000/line["generations"]),color=colors[i])
    ax1.set_xlabel("Grid size")
    ax1.set_ylabel("Time per generation [ms]")

if fractions_flag:
    plt.figure(1)
    fig2, ax2 = plt.subplots()
    fig2.colorbar(plt.cm.ScalarMappable(norm=Normalize(min(data["update_chance"]),max(data["update_chance"])), cmap=cmap_name), ax=ax2, label = "Chance to update each cell")
    g = full_data.groupby(['update_chance', 'survival_chance'])[['alive_frac', 'inactive_frac']].mean().reset_index()
    filtered_data = data[data["area"] == 16000000]
    ax2.scatter(g["survival_chance"],g["inactive_frac"],c=g["update_chance"],cmap=colormap)
    ax2.set_xlabel("Survival Chance")
    ax2.set_ylabel("Inactive Cell fraction")
  
    
    
plt.figure(2)
fig3, ax3 = plt.subplots()

filter1 = full_data.loc[(full_data["update_chance"]== 1.0) & (full_data["survival_chance"]==1.0)]
filter1["area"] = filter1["width"]*filter1["height"]
ax3.scatter(filter1["area"],filter1["alive"]/filter1["area"],c=filter1["fill_chance"],cmap=colormap)
fig3.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1), cmap=cmap_name), ax=ax3, label = "Initial fill%")
ax3.set_xlabel("Grid size")
ax3.set_ylabel("Surviving%")
plt.show()
#plt.show()
    
    
    
    
