import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import geopandas as gpd
from process_red_sea_data import *

def visualize_parameters_per_location(parameter_estimates, multi_parameter_estimate, figname):

    number_of_reps = parameter_estimates.shape[0]
    jittered_parameter_estimates = parameter_estimates + np.random.normal(0, .02, (number_of_reps, 2))
    fig, ax = plt.subplots()
    ax.scatter(jittered_parameter_estimates[:,1], jittered_parameter_estimates[:,0],
            s = 2.5, marker = 'o', c = 'lime')
    ax.plot(multi_parameter_estimate[1], multi_parameter_estimate[0], "g*", markersize = 25)
    ax.set_xlim(0,2)
    ax.set_ylim(0,2)
    ax.set_xlabel("smooth")
    ax.set_ylabel("range")
    plt.savefig(figname)
    plt.clf()

def visualize_parameters_across_locations():

    model_version = "model1"
    date_type = "yearly"
    residual_type = "residuals2"
    n = 20
    image_name = str(n) + "_by_" + str(n)
    all_parameter_estimates = np.load("data/one_tenth/" + image_name + "/" + model_version + "/gumbel_transformed_" + date_type + "_maxima_" + residual_type + "_nl_parameter_estimates.npy")
    total_month = 12
    total_year = 31
    multi_parameter_estimates = np.load("data/one_tenth/" + image_name + "/" + model_version + "/gumbel_transformed_" + date_type + "_maxima_" + residual_type + "_multiple_nl_parameter_estimates.npy")
    for location_index in range(all_parameter_estimates.shape[0]):
        figname = "visualizations/" + image_name + "/" + model_version + "/RedSea/parameter_estimates/" + date_type + "_" + residual_type + "_multiple_nl_parameter_estimates_per_location_" + str(location_index) + ".png"
        if(date_type == "monthly"):
            visualize_parameters_per_location(all_parameter_estimates[location_index,:,:,:].reshape((total_month*total_year,2)), multi_parameter_estimates[location_index,:], figname)
        else:
            visualize_parameters_per_location(all_parameter_estimates[location_index,:,:].reshape((total_year,2)), multi_parameter_estimates[location_index,:], figname)


def visualize_parameters_red_sea_map():

    model_version = "model2"
    n = 20
    year_indices = [i for i in range(0,31)]
    image_name = str(n) + "_by_" + str(n)
    residual_type = "residuals2"
    date_type = "yearly"
    all_parameter_estimates = np.load("data/one_tenth/" + image_name + "/" + model_version + "/gumbel_transformed_" + date_type + "_maxima_" + residual_type + "_nl_parameter_estimates.npy")
    print(all_parameter_estimates[:,0,0])
    multi_parameter_estimates = np.load("data/one_tenth/" + image_name + "/" + model_version + "/gumbel_transformed_" + date_type + "_maxima_" + residual_type + "_multiple_nl_parameter_estimates.npy")
    number_of_locations = multi_parameter_estimates.shape[0]
    centers = return_all_centers()
    df = pd.DataFrame(data = multi_parameter_estimates)
    mins = [0.,1.5]
    maxs = [1.4,2.]
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(centers[0], centers[1]), crs="EPSG:4326")
    gdf.columns = ["range", "smooth", "geometry"]
    for i in range(0,2):
        ax = gdf.plot(column = gdf.columns[i], figsize = (10,10), markersize = 5, cmap = "viridis", vmin = mins[i], vmax = maxs[i])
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
        plt.savefig("visualizations/" + image_name + "/" + model_version + "/RedSea/parameter_estimates/" + gdf.columns[i] + "_parameter_estimate_" + date_type + "_maxima_" + residual_type + "_one_tenth_across_red_sea.png")
        plt.clf()

    for year_index in year_indices:
        df = pd.DataFrame(data = (all_parameter_estimates[:,year_index,:]).reshape((len(centers[0]),2)))
        gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(centers[0], centers[1]), crs="EPSG:4326")
        gdf.columns = ["range", "smooth", "geometry"]
        for i in range(0,2):
            ax = gdf.plot(column = gdf.columns[i], figsize = (10,10), markersize = 5, cmap = "viridis", vmin = mins[i], vmax = maxs[i])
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
            plt.savefig("visualizations/" + image_name + "/" + model_version + "/RedSea/parameter_estimates/year_" + str(year_index) + "_" + gdf.columns[i] + "_parameter_estimate_" + date_type + "_maxima_" + residual_type + "_one_tenth_across_red_sea.png")
            plt.clf()

def visualize_mean_parameters_red_sea_map():

    model_version = "model2"
    n = 20
    image_name = str(n) + "_by_" + str(n)
    residual_type = "residuals2"
    date_type = "yearly"
    all_parameter_estimates = np.load("data/one_tenth/" + image_name + "/" + model_version + "/gumbel_transformed_" + date_type + "_maxima_" + residual_type + "_nl_parameter_estimates.npy")
    mean_parameter_estimates = np.mean(all_parameter_estimates, axis = 1)
    centers = return_all_centers()
    df = pd.DataFrame(data = mean_parameter_estimates)
    mins = [0.,1.5]
    maxs = [1.4,2.]
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(centers[0], centers[1]), crs="EPSG:4326")
    gdf.columns = ["range", "smooth", "geometry"]
    for i in range(0,2):
        ax = gdf.plot(column = gdf.columns[i], figsize = (10,10), markersize = 5, cmap = "viridis", vmin = mins[i], vmax = maxs[i])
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
        plt.savefig("visualizations/" + image_name + "/" + model_version + "/RedSea/parameter_estimates/" + gdf.columns[i] + "_mean_parameter_estimate_" + date_type + "_maxima_" + residual_type + "_one_tenth_across_red_sea.png")
        plt.clf()


def visualize_median_parameters_red_sea_map():

    model_version = "model2"
    n = 20
    image_name = str(n) + "_by_" + str(n)
    residual_type = "residuals2"
    date_type = "yearly"
    all_parameter_estimates = np.load("data/one_tenth/" + image_name + "/" + model_version + "/gumbel_transformed_" + date_type + "_maxima_" + residual_type + "_nl_parameter_estimates.npy")
    median_parameter_estimates = np.median(all_parameter_estimates, axis = 1)
    centers = return_all_centers()
    df = pd.DataFrame(data = median_parameter_estimates)
    mins = [0.,1.5]
    maxs = [1.4,2.]
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(centers[0], centers[1]), crs="EPSG:4326")
    gdf.columns = ["range", "smooth", "geometry"]
    for i in range(0,2):
        ax = gdf.plot(column = gdf.columns[i], figsize = (10,10), markersize = 5, cmap = "viridis", vmin = mins[i], vmax = maxs[i])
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
        plt.savefig("visualizations/" + image_name + "/" + model_version + "/RedSea/parameter_estimates/" + gdf.columns[i] + "_median_parameter_estimate_" + date_type + "_maxima_" + residual_type + "_one_tenth_across_red_sea.png")
        plt.clf()


def visualize_multi_calibrated_parameters_red_sea_map():

    model_version = "model1"
    n = 20
    year_indices = [i for i in range(0,31)]
    image_name = str(n) + "_by_" + str(n)
    residual_type = "residuals2"
    date_type = "yearly"
    multi_parameter_estimates = np.load("data/one_tenth/" + image_name + "/" + model_version + "/gumbel_transformed_" + date_type + "_maxima_" + residual_type + "_multiple_calibrated_nl_parameter_estimates.npy")
    centers = return_all_centers()
    df = pd.DataFrame(data = multi_parameter_estimates)
    mins = [0.,1.5]
    maxs = [.6,2.]
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(centers[0], centers[1]), crs="EPSG:4326")
    gdf.columns = ["range", "smooth", "geometry"]
    for i in range(0,2):
        ax = gdf.plot(column = gdf.columns[i], figsize = (10,10), markersize = 5, cmap = "viridis", vmin = mins[i], vmax = maxs[i])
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
        plt.savefig("visualizations/" + image_name + "/" + model_version + "/RedSea/parameter_estimates/" + gdf.columns[i] + "calibrated_multi_parameter_estimate_" + date_type + "_maxima_" + residual_type + "_one_tenth_across_red_sea.png")
        plt.clf()


def visualize_range_per_fixed_smooth(fixed_smooth, model_version):


    n = 20
    image_name = str(n) + "_by_" + str(n)
    total_years = 31
    data_folder = "data/one_tenth/" + image_name + "/" + model_version + "/parameter_estimates"
    nl_differences = np.load((data_folder + "/calibrated_nl_difference_fixed_smooth_" + str(fixed_smooth) + ".npy"))
    ranges_fixed_smooth = np.load((data_folder + "/calibrated_nl_ranges_fixed_smooth_" + str(fixed_smooth) + ".npy"))
    residual_type = "residuals2"
    date_type = "yearly"
    centers = return_all_centers()

    for year_index in range(total_years):

        df = pd.DataFrame(data = ranges_fixed_smooth[:,year_index])
        gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(centers[0], centers[1]), crs="EPSG:4326")
        gdf.columns = ["range", "geometry"]
        ax = gdf.plot(column = gdf.columns[0], figsize = (10,10), markersize = 5, cmap = "viridis", vmin = 0, vmax = 2)
        fig = ax.get_figure()
        #im = gdf.boundary.plot(ax=ax, facecolor="none", edgecolor='grey', markersize = .01)
        #plt.autoscale(False)
        #ax.axis("off")
        cax = fig.add_axes([0.9, 0.1, 0.03, 0.8])
        sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=0,
                                                                    vmax=2))
        # fake up the array of the scalar mappable. Urgh...
        sm._A = []
        fig.colorbar(sm, cax=cax)
        plt.savefig("visualizations/" + image_name + "/" + model_version + "/RedSea/parameter_estimates/year_" + str(year_index) + "_" + gdf.columns[0] + "_calibrated_nl_fixed_smooth_" + str(fixed_smooth) + "_" + date_type + "_maxima_" + residual_type + "_one_tenth_across_red_sea.png")
        plt.clf()

    for year_index in range(total_years):

        df = pd.DataFrame(data = nl_differences[:,year_index])
        gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(centers[0], centers[1]), crs="EPSG:4326")
        gdf.columns = ["range", "geometry"]
        ax = gdf.plot(column = gdf.columns[0], figsize = (10,10), markersize = 5, cmap = "viridis", vmin = 0, vmax = 10)
        fig = ax.get_figure()
        #im = gdf.boundary.plot(ax=ax, facecolor="none", edgecolor='grey', markersize = .01)
        #plt.autoscale(False)
        #ax.axis("off")
        cax = fig.add_axes([0.9, 0.1, 0.03, 0.8])
        sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=0,
                                                                    vmax=5))
        # fake up the array of the scalar mappable. Urgh...
        sm._A = []
        fig.colorbar(sm, cax=cax)
        plt.savefig("visualizations/" + image_name + "/" + model_version + "/RedSea/parameter_estimates/" + gdf.columns[0] + "_calibrated_nl_fixed_smooth_" + str(fixed_smooth) + "_" + date_type + "_maxima_" + residual_type + "_one_tenth_across_red_sea.png")
        plt.clf()
        
        df = pd.DataFrame(data = nl_differences[:,year_index])
        gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(centers[0], centers[1]), crs="EPSG:4326")
        gdf.columns = ["range", "geometry"]
        ax = gdf.plot(column = gdf.columns[0], figsize = (10,10), markersize = 5, cmap = "viridis", vmin = 0., vmax = 5.)
        fig = ax.get_figure()
        #im = gdf.boundary.plot(ax=ax, facecolor="none", edgecolor='grey', markersize = .01)
        #plt.autoscale(False)
        #ax.axis("off")
        cax = fig.add_axes([0.9, 0.1, 0.03, 0.8])
        sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=0,
                                                                    vmax=5))
        # fake up the array of the scalar mappable. Urgh...
        sm._A = []
        fig.colorbar(sm, cax=cax)
        plt.savefig("visualizations/" + image_name + "/" + model_version + "/RedSea/parameter_estimates/year_" + str(year_index) + "_" + gdf.columns[0] + "_calibrated_nl_difference_fixed_smooth_" + str(fixed_smooth) + "_" + date_type + "_maxima_" + residual_type + "_one_tenth_across_red_sea.png")
        plt.clf()


def visualize_mean_range_per_fixed_smooth(fixed_smooth, model_version):


    model_version = "model2"
    n = 20
    image_name = str(n) + "_by_" + str(n)
    total_years = 31
    data_folder = "data/one_tenth/" + image_name + "/" + model_version + "/parameter_estimates"
    nl_differences = np.mean(np.load((data_folder + "/calibrated_nl_difference_fixed_smooth_" + str(fixed_smooth) + ".npy")), axis = 1)
    ranges_fixed_smooth = np.mean(np.load((data_folder + "/calibrated_nl_ranges_fixed_smooth_" + str(fixed_smooth) + ".npy")), axis = 1)
    residual_type = "residuals2"
    date_type = "yearly"
    centers = return_all_centers()

    df = pd.DataFrame(data = ranges_fixed_smooth)
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(centers[0], centers[1]), crs="EPSG:4326")
    gdf.columns = ["range", "geometry"]
    ax = gdf.plot(column = gdf.columns[0], figsize = (10,10), markersize = 5, cmap = "viridis", vmin = 0, vmax = 2)
    fig = ax.get_figure()
    #im = gdf.boundary.plot(ax=ax, facecolor="none", edgecolor='grey', markersize = .01)
    #plt.autoscale(False)
    #ax.axis("off")
    cax = fig.add_axes([0.9, 0.1, 0.03, 0.8])
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=0,
                                                                vmax=2))
    # fake up the array of the scalar mappable. Urgh...
    sm._A = []
    fig.colorbar(sm, cax=cax)
    plt.savefig("visualizations/" + image_name + "/" + model_version + "/RedSea/parameter_estimates/mean_" + gdf.columns[0] + "_calibrated_nl_fixed_smooth_" + str(fixed_smooth) + "_" + date_type + "_maxima_" + residual_type + "_one_tenth_across_red_sea.png")
    plt.clf()

    

    df = pd.DataFrame(data = nl_differences)
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(centers[0], centers[1]), crs="EPSG:4326")
    gdf.columns = ["range", "geometry"]
    ax = gdf.plot(column = gdf.columns[0], figsize = (10,10), markersize = 5, cmap = "viridis", vmin = 0, vmax = 2)
    fig = ax.get_figure()
    #im = gdf.boundary.plot(ax=ax, facecolor="none", edgecolor='grey', markersize = .01)
    #plt.autoscale(False)
    #ax.axis("off")
    cax = fig.add_axes([0.9, 0.1, 0.03, 0.8])
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=0,
                                                                vmax=2))
    # fake up the array of the scalar mappable. Urgh...
    sm._A = []
    fig.colorbar(sm, cax=cax)
    plt.savefig("visualizations/" + image_name + "/" + model_version + "/RedSea/parameter_estimates/mean_calibrated_nl_difference_fixed_smooth_" + str(fixed_smooth) + "_" + date_type + "_maxima_" + residual_type + "_one_tenth_across_red_sea.png")
    plt.clf()


model_version = "model2"
fs = [round(.1*i,1) for i in range(16,20)]
for fixed_smooth in fs:
    print(fixed_smooth)
    visualize_range_per_fixed_smooth(fixed_smooth, model_version)
    visualize_mean_range_per_fixed_smooth(fixed_smooth, model_version)
    
   