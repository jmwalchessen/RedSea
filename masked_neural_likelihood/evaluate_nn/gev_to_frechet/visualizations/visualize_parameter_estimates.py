import numpy as np
import matplotlib.pyplot as plt
from append_directories import *
gev_frechet_folder = append_directory(2)
eval_folder = append_directory(3)
import sys
sys.path.append(eval_folder)
from process_red_sea_data import *
import pandas as pd
import geopandas as gpd


def load_parameter_estimates(type):

    if(type == "month"):
        gev_parameter_estimates = np.load((gev_frechet_folder + "/parameter_estimates/monthly_residuals2_maxima_gev_parameter_estimates_one_tenth.npy"))
    else:
        gev_parameter_estimates = np.load((gev_frechet_folder + "/parameter_estimates/yearly_residuals2_maxima_gev_parameter_estimates_one_tenth.npy"))
    return gev_parameter_estimates

def load_neighborly_estimates(type):

    if(type == "month"):
        gev_parameter_estimates = np.load((gev_frechet_folder + "/parameter_estimates/neighbor_monthly_residuals2_maxima_gev_parameter_estimates_one_tenth.npy"))
    else:
        gev_parameter_estimates = np.load((gev_frechet_folder + "/parameter_estimates/neighbor_yearly_residuals2_maxima_gev_parameter_estimates_one_tenth.npy"))
    return gev_parameter_estimates


def map_parameter_estimate(type):

    gev_params = load_parameter_estimates(type)
    print(gev_params)
    number_of_locations = gev_params.shape[0]
    centers = return_all_nonunique_centers()
    df = pd.DataFrame(data = gev_params)
    mins = [1.6,.3,-.5]
    maxs = [2.6,.8,.1]
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(centers[0], centers[1]), crs="EPSG:4326")
    gdf.columns = ["location", "scale", "shape", "geometry"]
    for i in range(0,3):
        print(i)
        print(mins[i])
        ax = gdf.plot(column = gdf.columns[i], figsize = (10,10), markersize = 3.5, cmap = "viridis", vmin = mins[i], vmax = maxs[i])
        fig = ax.get_figure()
        #im = gdf.boundary.plot(ax=ax, facecolor="none", edgecolor='grey', markersize = .01)
        #plt.autoscale(False)
        #ax.axis("off")
        cax = fig.add_axes([0.9, 0.1, 0.03, 0.8])
        sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=mins[i],
                                                                      vmax=maxs[i]))
        # fake up the array of the scalar mappable. Urgh...
        sm._A = []
        fig.colorbar(sm, cax=cax)
        plt.savefig("gev_" + gdf.columns[i] + "_parameter_estimate_" + type + "_residuals2_maxima_one_tenth_across_red_sea.png")
        plt.clf()

def map_neighborly_parameter_estimate(type):

    gev_params = load_neighborly_estimates(type)
    number_of_locations = gev_params.shape[0]
    centers = return_all_nonunique_centers()
    df = pd.DataFrame(data = gev_params)
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(centers[0], centers[1]), crs="EPSG:4326")
    gdf.columns = ["location", "scale", "shape", "geometry"]
    for i in range(0,3):
        ax = gdf.plot(column = gdf.columns[i], figsize = (10,10), markersize = 3.5, cmap = "viridis")
        fig = ax.get_figure()
        #im = gdf.boundary.plot(ax=ax, facecolor="none", edgecolor='grey', markersize = .01)
        #plt.autoscale(False)
        #ax.axis("off")
        print(gdf.columns[i])
        print(type(gdf[gdf.columns[i]]))
        cax = fig.add_axes([0.9, 0.1, 0.03, 0.8])
        sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=np.min(gdf[gdf.columns[i]]),
                                                                      vmax=np.max(gdf[gdf.columns[i]])))
        # fake up the array of the scalar mappable. Urgh...
        sm._A = []
        fig.colorbar(sm, cax=cax)
        plt.savefig("neighborly_gev_" + gdf.columns[i] + "_parameter_estimate_" + type + "_resmaxima_one_tenth_across_red_sea.png")
        plt.clf()


map_parameter_estimate("year")