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


current_directory = os.getcwd()
data_sets = [filename  for filename in os.listdir(current_directory) if (filename[-4::] == ".csv")]
full_data = pd.concat((pd.read_csv(filename) for filename in data_sets), ignore_index=True)
full_data = full_data.round(3)

survival_chance = 0.2

#filtered_data = full_data[full_data["survival_chance"==survival_chance]]
print(full_data[full_data["survival_chance"] == 0.2])