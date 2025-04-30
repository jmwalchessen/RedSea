import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def produce_empirical_pit_distribution():

    empirical_values = (np.load("data/gev_empirical_pits.npy"))[:,1]
    empirical_values = empirical_values[empirical_values != -1.]
    fig, ax = plt.subplots(nrows = 1, ncols = 1)
    df = pd.DataFrame(empirical_values, columns = None)
    ax.hist(empirical_values, bins = 20, color = "orange")
    ax.legend(labels = ['GEV'])
    plt.savefig("data/gev_empirical_distributions.png")


produce_empirical_pit_distribution()