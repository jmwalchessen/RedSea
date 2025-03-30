import matplotlib.pyplot as plt
from process_red_sea_data import *

def reshape_yearly_maxima(images):
    #shape n,n, total_years
    n = images.shape[0]
    total_years = images.shape[2]
    reshaped_data = np.zeros((total_years,1,n,n))
    for year in range(total_years):
        reshaped_data[year,:,:,:] = images[:,:,year].reshape((1,n,n))
    return reshaped_data


def plot_location_yearly_maxima_and_nl_surface(regular_gdf, center_longitude, center_latitude, longitude_window,
                                               latitude_window, date, location_index, center_longitudes,
                                               center_latitudes, cell_size, n, residuals_type, model_version,
                                               figname, location_figname):


    window_gdf = produce_spatial_window(regular_gdf, center_longitude, center_latitude, longitude_window, latitude_window)
    ax= window_gdf.plot(column = date, figsize = (10,10), markersize = .5, cmap = "viridis")
    im = regular_gdf.boundary.plot(ax=ax, facecolor="none", edgecolor='grey', markersize = .01)
    ax.plot(center_longitude,center_latitude, 'ro', markersize = .4)
    plt.savefig(location_figname)

    fig, axes = plt.subplots(figsize = (10,5), nrows = 1, ncols = 2)
    ymaxima_and_mask = return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes, center_latitudes, cell_size, n,
                                                                                      residuals_type)
    yearly_maxima = ymaxima_and_mask[0]
    yearly_maxima[yearly_maxima != np.nan] = np.log(yearly_maxima[yearly_maxima != np.nan])
    yearly_maxima[np.isnan(yearly_maxima)] = 0
    yearly_maxima = reshape_yearly_maxima(yearly_maxima)
    axes[0].imshow(yearly_maxima[0,:,:].reshape((n,n)), vmin = -2, vmax = 6)

    image_folder = str(n) + "_by_" + str(n)
    nl_surfaces = np.load("data/one_tenth/" + image_folder + "/" + model_version + 
                          "/gumbel_transformed_yearly_maxima_" + residuals_type + 
                          "_calibrated_nl_surfaces_location_" + str(location_index) + ".npy")
    C = 10
    x = np.linspace(.05, 2, 40)
    y = np.linspace(.05, 2, 40)
    X, Y = np.meshgrid(x, y)
    Z = np.log(nl_surfaces[0,:,:])
    Z[np.isinf(Z)] = np.min(Z[Z != -1*np.inf])
    range_number = 40
    max_indices = np.array([int(int(np.argmax(Z))/range_number), int(int(np.argmax(Z)%range_number))])
    axes[1].contourf(X, Y, Z, vmin = (np.amax(Z) - C), vmax = np.amax(Z), levels = 14000)
    axes[1].scatter(x[max_indices[1]], y[max_indices[0]], color = "red", marker = "*")

    plt.savefig(figname)


def plot_multiple_locations_yearly_maxima_and_nl_surfaces_with_variables():
    
    centers = return_all_centers()
    center_longitudes = centers[0]
    center_latitudes = centers[1]
    residuals_type = "residuals2"
    cell_size = .1
    latitude_window = .9
    longitude_window = .9
    n = 20
    image_folder = str(n) + "_by_" + str(n)
    model_version = "model1"
    regular_gdf = create_regular_grid_gdf(cell_size, residuals_type)

    for location_index in range(2200,2400):

        date = "1990-01-01"
        figname = ("visualizations/" + image_folder + "/" + model_version + "/RedSea/location/location_" + 
                  str(location_index) + "_yearly_maxima_nl_surface_0.png")
        location_figname = ("visualizations/" + image_folder + "/" + model_version + "/RedSea/location/location_" + 
                  str(location_index) + ".png")
        plot_location_yearly_maxima_and_nl_surface(regular_gdf, center_longitudes[location_index],
                                                   center_latitudes[location_index], longitude_window,
                                                   latitude_window, date, location_index, center_longitudes,
                                               center_latitudes, cell_size, n, residuals_type, model_version,
                                               figname, location_figname)


plot_multiple_locations_yearly_maxima_and_nl_surfaces_with_variables()