import numpy as np
from append_directories import *
from mpl_toolkits.axes_grid1 import ImageGrid
import matplotlib.pyplot as plt
from paper_figure_helper_functions import *
import seaborn as sns
from matplotlib import gridspec
import pandas as pd
from matplotlib import patches as mpatches

evaluation_folder = append_directory(2)
data_folder = (evaluation_folder + "/data")

def index_to_matrix_index(index, n):
    return (int(index / n), int(index % n))

def produce_marginal_density(location_index, year_index, nrep, irep, missing_index, n):

    location_folder = (data_folder + "/location_index_" + str(location_index))
    diffusion_images = np.load((location_folder + "/ncs_year_" + str(year_index) + "_model2_mean_nl_no_global_noise_" + str(nrep) + "_"
                                + str(irep) + ".npy"))
    diffusion_marginal_density = (diffusion_images.reshape((nrep,n**2)))[:,missing_index]
    return diffusion_marginal_density


def produce_bivariate_densities(model_name, lengthscale, variance, image_name, nrep,
                                missing_index1, missing_index2, file_name):

    minX = minY = -10
    maxX = maxY = 10
    n = 32
    mask = load_mask(model_name, image_name)
    observations = load_observations(model_name, image_name, mask, n)
    diffusion_images = load_diffusion_images(model_name, image_name, file_name)
    diffusion_images = diffusion_images.reshape((nrep,n**2))
    diffusion_bivariate_densities = np.concatenate([(diffusion_images[:,missing_index1]).reshape((nrep,1)),
                                          (diffusion_images[:,missing_index2]).reshape((nrep,1))], axis = 1)
    return diffusion_bivariate_densities