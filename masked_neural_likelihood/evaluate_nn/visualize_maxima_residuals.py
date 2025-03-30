import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import geopandas as gpd
from process_red_sea_data import *


def visualize_yearly_maxima_red_sea_map():


    n = 20
    image_name = str(n) + "_by_" + str(n)
    residual_type = "residuals2"
    date_type = "yearly"
    yearly_maxima = np.load("gev_to_frechet/frechet_data/frechet_transformed_" + date_type + "_" + residual_type + "_maxima_one_tenth.npy")
    number_of_locations = yearly_maxima.shape[0]
    yearly_maxima = np.log(yearly_maxima)
    centers = return_all_centers()
    df = pd.DataFrame(data = yearly_maxima)
    mins = [0.,1.5]
    maxs = [.6,2.]
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(centers[0], centers[1]), crs="EPSG:4326")
    gdf.columns = [str(i) for i in range(31)] + ["geometry"]
    for year_index in range(31):
        ax = gdf.plot(column = gdf.columns[year_index], figsize = (10,10), markersize = 5, cmap = "viridis", vmin = -2, vmax = 6)
        fig = ax.get_figure()
        #im = gdf.boundary.plot(ax=ax, facecolor="none", edgecolor='grey', markersize = .01)
        #plt.autoscale(False)
        #ax.axis("off")
        cax = fig.add_axes([0.9, 0.1, 0.03, 0.8])
        sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=-2,
                                                                      vmax=6))
        # fake up the array of the scalar mappable. Urgh...
        sm._A = []
        fig.colorbar(sm, cax=cax)
        plt.savefig("visualizations/RedSea/" + date_type + gdf.columns[year_index]  + "_maxima_" + residual_type + "_one_tenth_across_red_sea.png")
        plt.clf()


visualize_yearly_maxima_red_sea_map()