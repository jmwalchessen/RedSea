import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import subprocess
import os
import sys
from append_directories import *
eval_folder = append_directory(2)
sys.path.append(eval_folder)
from process_red_sea_data import *
from mpl_toolkits.axes_grid1 import make_axes_locatable
import subprocess

def generate_brown_resnick_process(number_of_reps, range_value, smooth_value):

    n = 15
    cell_size = .1
    image_file_name = "temp.npy"
    subprocess.run(["Rscript", "approximate_brown_resnick_data_generation.R", str(n), str(cell_size),
                    str(number_of_reps), str(image_file_name), str(range_value), str(smooth_value)],
                    check = True, capture_output = True, text = False)
    images = np.load(image_file_name)
    os.remove(image_file_name)
    return images

def generate_frechet_marginals(number_of_reps, loc, scale, shape):

    file_name = "temporary_frechet.npy"
    subprocess.run(["Rscript", "frechet_generation.R", str(number_of_reps), str(loc),
                    str(scale), str(shape), str(file_name)],
                    check = True, capture_output = True, text = False)
    images = np.load(file_name)
    os.remove(file_name)
    return images

def load_frechet_transformations():
    monthly_maxima = np.load("frechet_data/frechet_transformed_monthly_maxima_one_tenth.npy")
    yearly_maxima = np.load("frechet_data/frechet_transformed_yearly_maxima_one_tenth.npy")
    return monthly_maxima, yearly_maxima

def visualize_log_frechet_transformation(aggregated_data, location, figname, loc, scale, shape):

    number_of_reps = 1
    if(len(aggregated_data.shape)==3):
        values_per_location = (aggregated_data[location,:,:]).flatten()
    else:
        values_per_location = (aggregated_data[location,:])
    
    logfrechet = np.log(generate_frechet_marginals(values_per_location.shape[0], loc, scale, shape))
    fig, ax = plt.subplots()
    sns.kdeplot(data = np.log(values_per_location), palette = ["green"], ax = ax)
    sns.kdeplot(data = logfrechet, palette = ["blue"], ax = ax)
    plt.savefig(figname)
    plt.clf()

def visualize_log_frechet_log_br(nrep, figname, loc, scale, shape, range_value, smooth_value):

    fig, ax = plt.subplots()
    logfrechet = np.log(generate_frechet_marginals(nrep, loc, scale, shape))
    logbr = np.log(generate_brown_resnick_process(nrep, range_value, smooth_value))[:,123]
    print(logbr.shape)
    fig, ax = plt.subplots()
    sns.kdeplot(data = logbr, color = "purple", ax = ax)
    sns.kdeplot(data = logfrechet, color = "blue", ax = ax)
    plt.savefig(figname)
    plt.clf()

def visualize_log_frechet_monthly_maxima(location_index, cell_size, n, year_index, month_index, figname):

    centers = return_all_nonunique_centers()
    center_longitudes = centers[0]
    center_latitudes = centers[1]
    maximamask = return_monthly_maxima_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    monthly_window = maximamask[0]
    mask = maximamask[1]
    #shape = n n 31 12
    fig, ax = plt.subplots()
    ax.imshow(monthly_window[:,:,year_index,month_index].reshape((n,n), order = 'F'))
    plt.savefig(figname)

def visualize_monthly_maxima(location_index, cell_size, n, year_index, month_index, figname, residual_type,
                             center_longitudes, center_latitudes):

    maximamask = return_monthly_maxima_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n, residual_type)
    monthly_window = maximamask[0]
    mask = maximamask[1]
    #shape = n n 31 12
    fig, ax = plt.subplots()
    im = ax.imshow(monthly_window[:,:,year_index,month_index].reshape((n,n), order = 'F'), vmin = -2, vmax = 6)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='5%', pad=0.05)
    fig.colorbar(im, cax=cax, orientation='vertical')
    plt.savefig(figname)
    plt.clf()




def visualize_yearly_maxima(location_index, cell_size, n, year_index, figname, residuals_type,
                            center_longitudes, center_latitudes):

    maximamask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes,
                                                                                center_latitudes, cell_size, n,
                                                                                residuals_type)
    yearly_window = np.log(maximamask[0])
    mask = maximamask[1]
    values = np.multiply(yearly_window[:,:,year_index], mask.reshape((n,n)))
    fig, ax = plt.subplots()
    im = ax.imshow(values, vmin = -2, vmax = 6, alpha = mask)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='5%', pad=0.05)
    fig.colorbar(im, cax=cax, orientation='vertical')
    plt.savefig(figname)
    plt.clf()

def visualize_yearly_maxima_before_transformation(location_index, cell_size, n, year_index, figname, residuals_type,
                                                  center_longitudes, center_latitudes):

    maximamask = return_yearly_maxima_window_matrix_without_frechet(location_index, center_longitudes, center_latitudes, cell_size, n, residuals_type)
    yearly_window = maximamask[0]
    mask = maximamask[1]
    values = np.multiply(yearly_window[:,:,year_index],mask.reshape((n,n)))
    fig, ax = plt.subplots()
    im = ax.imshow(values, vmin = np.min(values[~np.isnan(values)]),
                    vmax = np.max(values[~np.isnan(values)]), alpha = mask.reshape((n,n)))
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='5%', pad=0.05)
    fig.colorbar(im, cax=cax, orientation='vertical')
    plt.savefig(figname)
    plt.clf()



def visualize_yearly_maxima_multiple(location_indices, year_indices, residuals_type):
    cell_size = .1
    n = 20
    centers = return_all_centers()
    center_longitudes = centers[0]
    center_latitudes = centers[1]
    image_folder = str(n) + "_by_" + str(n)
    for location_index in location_indices:
            for year_index in year_indices:
                figname = ("visualizations/gumbel_transformations/" + image_folder + "/frechet_year_" + residuals_type + "_location_" + str(location_index) + "_" + str(year_index) + ".png")
                visualize_yearly_maxima(location_index, cell_size, n, year_index, figname, residuals_type,
                                        center_longitudes, center_latitudes)
                
def visualize_yearly_maxima_multiple_before_transformation(location_indices, year_indices, residuals_type):
    cell_size = .1
    n = 20
    centers = return_all_centers()
    center_longitudes = centers[0]
    center_latitudes = centers[1]
    image_folder = str(n) + "_by_" + str(n)
    for location_index in location_indices:
            for year_index in year_indices:
                figname = ("visualizations/" + image_folder + "/no_transformation_year_" + residuals_type + "_location_" + str(location_index) + "_" + str(year_index) + ".png")
                visualize_yearly_maxima_before_transformation(location_index, cell_size, n, year_index, figname, residuals_type,
                                        center_longitudes, center_latitudes)
                
def visualize_monthly_maxima_multiple(location_indices, year_indices, month_indices, residuals_type):
    cell_size = .1
    n = 20
    centers = return_all_centers()
    center_longitudes = centers[0]
    center_latitudes = centers[1]
    image_folder = str(n) + "_by_" + str(n)
    for location_index in location_indices:
            for year_index in year_indices:
                for month_index in month_indices:
                    figname = ("visualizations/gumbel_transformations/" + image_folder + "/frechet_month_location_" + str(location_index) + "_" + str(year_index) + ".png")
                    visualize_monthly_maxima(location_index, cell_size, n, year_index, month_index,
                                            figname, residuals_type, center_longitudes, center_latitudes)


location_indices = [2000]
year_indices = [0,10,30]
n = 20
cell_size = .1
location_index = 2000
year_index = 10
month_index = 6
residual_type = "residuals2"
location_indices = [i for i in range(1000,4000,200)]
month_indices = [0]
visualize_yearly_maxima_multiple(location_indices, year_indices, residual_type)