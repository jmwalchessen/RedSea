import numpy as np
import pyreadr
import matplotlib.pyplot as plt
import datetime
import shapely
import pandas as pd
import geopandas as gpd
import pickle
import os
from sklearn.neighbors import KDTree
from append_directories import *
import subprocess 

home_folder = append_directory(5)
RS_folder = append_directory(3)

def load_RSdata():
    RSdata = pyreadr.read_r((home_folder + "/DATA.Rdata"))
    return RSdata

RSdata = load_RSdata()

#ordered dictionary with keys (BS, X, radius, est.par.mean, est.mean, residuals1, est.par.sd, est.sd, residuals2)
def load_detrendedRSdata():
    detrended_RSdata = pyreadr.read_r((home_folder + "/Trends_fits.RData"))
    return detrended_RSdata

def load_residuals1():
    with open((home_folder + '/detrended_residuals1.pkl'), 'rb') as f:
        residuals1 = pickle.load(f)
    return residuals1

def load_residuals2():
    with open((home_folder + '/detrended_residuals2.pkl'), 'rb') as f:
        residuals2 = pickle.load(f)
    return residuals2



def return_unique_longitudes_and_latitudes():
    loc = (RSdata["loc"]).to_numpy()
    unique_longitudes = np.sort(np.unique(loc[:,0]))
    #longitudes (32 to 43) east-west
    unique_latitudes = np.sort(np.unique(loc[:,1]))
    return unique_longitudes, unique_latitudes

def return_longitudes_and_latitudes():
    loc = (RSdata["loc"]).to_numpy()
    longitudes = loc[:,0]
    #longitudes (32 to 43) east-west
    latitudes = loc[:,1]
    return longitudes, latitudes

#.4 increments, 12.02 = min_latitudes, 29.9 = max_latitudes
# 32.38 = min longitudes, 43.94 = max longitudes
def regular_grid_longitudes_and_latitudes():
    unique_longitudes, unique_latitudes = return_unique_longitudes_and_latitudes()
    min_longitude = np.min(unique_longitudes)
    max_longitude = np.max(unique_longitudes)
    min_latitude = np.min(unique_latitudes)
    max_latitude = np.max(unique_latitudes)
    regular_longitudes = np.arange(min_longitude, max_longitude, .04, dtype = float)
    regular_latitudes = np.arange(min_latitude, max_latitude, .04, dtype = float)
    return regular_longitudes, regular_latitudes

def find_nearest(a, value):
    idx = np.abs(a - value).argmin()
    return a.flat[idx]

def irregular_neighbors(regular_longitudes, regular_latitudes):

    unique_longitudes, unique_latitudes = return_unique_longitudes_and_latitudes()
    closest_irregular_longitudes = [float(find_nearest(unique_longitudes, regular_longitudes[i])) for i in range(regular_longitudes.shape[0])]
    closest_irregular_latitudes = [float(find_nearest(unique_latitudes, regular_latitudes[i])) for i in range(regular_latitudes.shape[0])]
    return closest_irregular_longitudes, closest_irregular_latitudes


def visualize_spatial_locations():

    loc = (RSdata["loc"]).to_numpy()
    longitudes = loc[:,0]
    #longitudes (32 to 43) east-west
    latitudes = loc[:,1]
    fig, ax = plt.subplots()
    plt.scatter(longitudes, latitudes, marker = 1)
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.savefig("RedSeaMap.png")

def visualize_temperature(date, i, figname):
    loc = (RSdata["loc"]).to_numpy()
    longitudes = loc[:,0]
    #longitudes (32 to 43) east-west
    latitudes = loc[:,1]
    data = (RSdata["data"]).to_numpy()
    temperatures = data[i,:]

    fig, ax = plt.subplots()
    im = ax.scatter(x = longitudes, y = latitudes, c = temperatures, vmin = 15, vmax = 35)
    plt.colorbar(im)
    ax.set_title(("Temperature " + str(date)))
    plt.savefig(figname)
    plt.clf()

def convert_time():
    days = (RSdata["day"]).to_numpy()
    months = (RSdata["month"]).to_numpy()
    years = (RSdata["year"]).to_numpy()
    dates = list()
    for i, current_year in enumerate(years):
        current_month = months[i]
        current_day = days[i]
        dates.append(datetime.date(int(current_year[0]), int(current_month[0]), int(current_day[0])))
    return dates



def name_columns_geopandas_dataframe(gdf):

    dates = convert_time()
    gdf.columns = ([str(date) for date in dates] + ["geometry"])

def return_dates(gdf):

    return gdf.columns[:-1]

def create_geopandas_dataframe(data_type):
    if(data_type == "raw"):
        data = RSdata["data"]
    elif(data_type == "residuals1"):
        data = load_residuals1()
    else:
        data = load_residuals2()
    longitudes, latitudes = return_longitudes_and_latitudes()
    gdf = gpd.GeoDataFrame(
    ((data).T), geometry=gpd.points_from_xy(longitudes, latitudes), crs="EPSG:4326")
    name_columns_geopandas_dataframe(gdf)
    return gdf

def plot_geopandas_dataframe_data(gdf):
    ax = gdf.plot(column = "data", markersize=.01, cmap = "jet")
    plt.autoscale(False)
    world = gpd.read_file(gpd.datasets.get_path('naturalearth_lowres'))
    world.to_crs(gdf.crs).plot(ax=ax, color='none', edgecolor='black')
    ax.axis('off')



def create_regular_pt_grid(gdf, cell_size):

    xmin, ymin, xmax, ymax= gdf.total_bounds
    grid_cells = []
    for x0 in np.arange(xmin, xmax+cell_size, cell_size ):
        for y0 in np.arange(ymin, ymax+cell_size, cell_size):
            # bounds
            grid_cells.append( shapely.Point(x0, y0)  )
    regular_cell = gpd.GeoDataFrame(grid_cells, columns=['geometry'], crs="EPSG:4326")
    return regular_cell

def create_regular_grid(gdf, cell_size):

    rounding_digit = 2
    xmin, ymin, xmax, ymax= gdf.total_bounds
    grid_cells = []
    print(xmin)
    print(ymin)
    for x0 in np.arange(xmin, xmax+cell_size, cell_size):
        for y0 in np.arange(ymin, ymax+cell_size, cell_size):
            # bounds
            x0 = round(x0,rounding_digit)
            y0 = round(y0, rounding_digit)
            x1 = round(x0-cell_size,rounding_digit)
            y1 = round(y0+cell_size,rounding_digit)
            grid_cells.append( shapely.geometry.box(x0, y0, x1, y1)  )
    regular_cell = gpd.GeoDataFrame(grid_cells, columns=['geometry'], crs="EPSG:4326")
    return regular_cell


def create_large_scale_regular_grid(gdf, cell_size, large_cell_size):

    rounding_digit = 2
    xmin, ymin, xmax, ymax= gdf.total_bounds
    grid_cells = []
    for x0 in np.arange(xmin, xmax, large_cell_size):
        for y0 in np.arange(ymin, ymax, large_cell_size):
            # bounds
            x0 = round(x0,rounding_digit)
            y0 = round(y0, rounding_digit)
            x1 = round(x0-cell_size,rounding_digit)
            y1 = round(y0+cell_size,rounding_digit)
            grid_cells.append( shapely.geometry.box(x0, y0, x1, y1)  )
    regular_cell = gpd.GeoDataFrame(grid_cells, columns=['geometry'], crs="EPSG:4326")
    return regular_cell

def convert_geopandas_dataframe_to_regular_grid(gdf, regular_cell):
    
    regular_gdf = gpd.sjoin(gdf, regular_cell, how='left', op='within')
    return regular_gdf

    

"""
def plot_gdf_data_with_grid(gdf, date):

    ax = gdf.plot(column = date, figsize = (24,16), markersize = .1, cmap = "jet")
    regular_cell = create_regular_grid(gdf, .5)
    regular_cell.plot(ax=ax, facecolor="none", edgecolor='grey')
    plt.autoscale(False)
    ax.axis("off")"""

"""
#date should be in string format
def plot_regular_geopandas_dataframe(regular_gdf, date, cell_size, data_type):

    ax = regular_gdf.plot(column = date, figsize = (24,16), markersize = .5, cmap = "jet")
    gdf = create_geopandas_dataframe(data_type)
    regular_cell = create_regular_grid(gdf, cell_size)
    im = regular_cell.plot(ax=ax, facecolor="none", edgecolor='grey', markersize = .01)
    #plt.autoscale(False)
    #ax.axis("off")"""

def create_regular_grid_gdf(cell_size, data_type):

    gdf = create_geopandas_dataframe(data_type)
    regular_grid = create_regular_grid(gdf, cell_size)
    regular_gdf = gpd.sjoin(regular_grid, gdf, how = 'inner')
    return regular_gdf

def create_large_scale_regular_grid_gdf(cell_size, large_cell_size, data_type):

    gdf = create_geopandas_dataframe(data_type)
    regular_grid = create_large_scale_regular_grid(gdf, cell_size, large_cell_size)
    regular_gdf = gpd.sjoin(regular_grid, gdf, how = 'inner')
    return regular_gdf

def create_irregular_regular_grid_gdf_nearest(cell_size, data_type):
    gdf = create_geopandas_dataframe(data_type)
    regular_grid = create_regular_grid(gdf, cell_size)
    regular_gdf = gpd.sjoin_nearest(regular_grid, gdf, how = 'inner')
    return gdf, regular_gdf



def create_irregular_regular_grid_gdf(cell_size, data_type):

    gdf = create_geopandas_dataframe(data_type)
    regular_grid = create_regular_grid(gdf, cell_size)
    regular_gdf = gpd.sjoin(regular_grid, gdf, how = 'inner')
    return gdf, regular_gdf


def produce_spatial_window(regular_gdf, center_longitude, center_latitude, longitude_window, latitude_window):

    regular_gdf_longitude = (((regular_gdf.geometry).get_coordinates()).x)
    regular_gdf_latitude = (((regular_gdf.geometry).get_coordinates()).y)
    window_longitudes = ((regular_gdf_longitude <= center_longitude+longitude_window) &
                         (regular_gdf_longitude >= center_longitude-longitude_window))
    window_longitudes = window_longitudes[window_longitudes == True]
    window_latitudes = ((regular_gdf_latitude <= center_latitude+latitude_window) &
                         (regular_gdf_latitude >= center_latitude-latitude_window))
    window_latitudes = window_latitudes[window_latitudes == True]
    window_indices = list(set(window_latitudes.index.values.tolist()) & set(window_longitudes.index.values.tolist()))
    window_gdf = regular_gdf.iloc[window_indices]
    return window_gdf

def produce_spatial_window(regular_gdf, center_longitude, center_latitude, longitude_window, latitude_window):

    window_longitude_min = center_longitude-longitude_window
    window_latitude_min = center_latitude-latitude_window
    window_longitude_max = center_longitude+longitude_window
    window_latitude_max = center_latitude+latitude_window
    window_gdf = regular_gdf.cx[window_longitude_min:window_longitude_max,window_latitude_min:window_latitude_max]
    return window_gdf

def plot_window_geopandas_dataframe(regular_gdf, date, cell_size, center_longitude, center_latitude, longitude_window, latitude_window, figname):

    #ax = regular_gdf.plot(column = date, figsize = (24,16), markersize = .5, cmap = "jet")
    #regular_cell = create_regular_grid(gdf, cell_size)
    window_gdf = produce_spatial_window(regular_gdf, center_longitude, center_latitude, longitude_window, latitude_window)
    ax = window_gdf.plot(column = date, figsize = (10,10), markersize = .5, cmap = "viridis")
    im = regular_gdf.boundary.plot(ax=ax, facecolor="none", edgecolor='grey', markersize = .01)
    ax.plot(center_longitude,center_latitude, 'ro', markersize = .4)
    plt.autoscale(False)
    ax.axis("off")
    plt.savefig(figname)
    plt.clf()


def return_polygon_centers_gdf(gdf, cell_size, rounding_digit):

    center_longitudes = []
    center_latitudes = []
    for index, row in gdf.iterrows():
        pts = list(row['geometry'].exterior.coords)
        center_longitudes.append(round(((pts[0])[0]+ (cell_size/2)),rounding_digit))
        center_latitudes.append(round(((pts[0])[1]+ (cell_size/2)),rounding_digit))
    
    center_coords = np.zeros((len(center_longitudes),2))
    center_coords[:,0] = center_longitudes
    center_coords[:,1] = center_latitudes
    center_coords = np.unique(center_coords, axis = 0)    
    return center_coords

def return_nonunique_polygon_centers_gdf(gdf, cell_size, rounding_digit):
    center_longitudes = []
    center_latitudes = []
    for index, row in gdf.iterrows():
        pts = list(row['geometry'].exterior.coords)
        center_longitudes.append(round(((pts[0])[0]+ (cell_size/2)),rounding_digit))
        center_latitudes.append(round(((pts[0])[1]+ (cell_size/2)),rounding_digit))
    
    center_coords = np.zeros((len(center_longitudes),2))
    center_coords[:,0] = center_longitudes
    center_coords[:,1] = center_latitudes
    return center_coords


def return_polygon_points_gdf(gdf, rounding_digit):

    pt_longitudes = []
    pt_latitudes = []
    for index, row in gdf.iterrows():
        pts = list(row['geometry'].exterior.coords)
        for pt in pts:
            pt_longitudes.append(round(((pt)[0]),rounding_digit))
            pt_latitudes.append(round(((pt)[1]),rounding_digit))
    
    pt_coords = np.zeros((len(pt_longitudes),2))
    pt_coords[:,0] = pt_longitudes
    pt_coords[:,1] = pt_latitudes
    pt_coords = np.unique(pt_coords, axis = 0)    
    return pt_coords


def return_spatial_window_coordinates_via_all_centers(all_center_longitudes, all_center_latitudes, window_center, longitude_window, latitude_window):

    longitude_tf = ((np.array(all_center_longitudes) <= window_center[0]+ longitude_window) & (np.array(all_center_longitudes) >= window_center[0] - longitude_window))
    latitude_tf = ((np.array(all_center_latitudes) <= window_center[1]+ latitude_window) & (np.array(all_center_latitudes) >= window_center[1] - latitude_window))
    window_tf = np.logical_and(longitude_tf, latitude_tf)
    window_longitudes = np.array(all_center_longitudes)[window_tf]
    window_latitudes = np.array(all_center_latitudes)[window_tf]
    n = window_latitudes.shape[0]
    window_coordinates = np.zeros((n,2))
    window_coordinates[:,0] = window_longitudes
    window_coordinates[:,1] = window_latitudes
    window_coordinates = np.unique(window_coordinates, axis = 0)
    return window_coordinates

def return_spatial_window_coordinates_via_all_points(all_longitudes, all_latitudes, window_center, longitude_window, latitude_window):

    longitude_tf = ((np.array(all_longitudes) <= window_center[0]+ longitude_window) & (np.array(all_longitudes) >= window_center[0] - longitude_window))
    latitude_tf = ((np.array(all_latitudes) <= window_center[1]+ latitude_window) & (np.array(all_latitudes) >= window_center[1] - latitude_window))
    window_tf = np.logical_and(longitude_tf, latitude_tf)
    window_longitudes = np.array(all_longitudes)[window_tf]
    window_latitudes = np.array(all_latitudes)[window_tf]
    n = window_latitudes.shape[0]
    window_coordinates = np.zeros((n,2))
    window_coordinates[:,0] = window_longitudes
    window_coordinates[:,1] = window_latitudes
    window_coordinates = np.unique(window_coordinates, axis = 0)
    return window_coordinates

def return_values_per_spatial_polygon(spatial_polygon):

    values = spatial_polygon.values[2:]
    return values

def return_center_coords(spatial_polygon, rounding_digits):

    poly_coords = shapely.get_coordinates(shapely.centroid(spatial_polygon.geometry))
    poly_coords = poly_coords.reshape((2))
    poly_coords = np.array([float(round(poly_coords[0],rounding_digits)), float(round(poly_coords[1],rounding_digits))])
    return poly_coords

def return_coords(spatial_polygon, rounding_digits):

    poly_coords = shapely.get_coordinates(spatial_polygon.geometry)
    poly_coords = poly_coords.reshape((2))
    poly_coords = np.array([float(round(poly_coords[0],rounding_digits)), float(round(poly_coords[1],rounding_digits))])
    return poly_coords

def return_matrix_index_given_spatial_coordinates(window_matrix,coords):
    indices = (window_matrix[:,:,0].flatten() == coords[0]) & (window_matrix[:,:,1].flatten() == coords[1])
    n = window_matrix.shape[0]
    array_index = np.where(indices == True,1,0)
    argindex = np.argwhere(array_index)
    if(argindex.size == 0):
        return None
    else:
        array_index = int(np.argwhere(array_index))
        matrix_index = (int(array_index/n),int(array_index%n))
        return matrix_index

def return_values_spatial_window(window_gdf, window_matrix, n, date_numbers, rounding_digits):

    values_matrix = np.zeros((n,n, date_numbers))
    counter = 0
    for index, row in window_gdf.iterrows():
        polycoords = (return_center_coords(row, rounding_digits)).reshape((2))
        plong = polycoords[0]
        plat = polycoords[1]
        matrix_index = return_matrix_index_given_spatial_coordinates(window_matrix,(plong,plat))
        if(type(matrix_index) == type((1,1))):
            val_matrix = return_values_per_spatial_polygon(row)
            values_matrix[matrix_index[0],matrix_index[1],:] = val_matrix
        counter += 1
    return values_matrix


def return_nearest_neighbors(all_longitudes, all_latitudes, window_center, n,
                             intended_max_longitude, intended_min_longitude, intended_max_latitude,
                             intended_min_latitude):
    m = len(all_longitudes)
    all_coordinates = np.concatenate([np.array(all_longitudes).reshape((m,1)),
                                      np.array(all_latitudes).reshape((m,1))], axis = 1)
    wcenter = (np.array([window_center[0],window_center[1]])).reshape((1,2))
    kdt = KDTree(all_coordinates, leaf_size=30, metric='euclidean')
    indices = kdt.query(wcenter, k=n**2, return_distance=False)

    window_coords = (all_coordinates[indices,:]).reshape((n**2,2))
    max_long = round(float(np.max(window_coords[:,0])),2)
    min_long = round(float(np.min(window_coords[:,0])),2)
    max_lat = round(float(np.max(window_coords[:,1])),2)
    min_lat = round(float(np.min(window_coords[:,1])),2)
    if((intended_max_longitude == max_long) & (intended_max_latitude == max_lat) & (intended_min_latitude == min_lat)
       & (intended_min_longitude == min_long)):
        return indices
    else:
        None

def return_kdtree(all_longitudes, all_latitudes):

    m = len(all_longitudes)
    all_coordinates = np.concatenate([np.array(all_longitudes).reshape((m,1)),
                                      np.array(all_latitudes).reshape((m,1))], axis = 1)
    kdt = KDTree(all_coordinates, leaf_size=30, metric='euclidean')
    return kdt

def check_four_corners(indices, all_longitudes, all_latitudes, window_center, cell_size):

    m = len(all_longitudes)
    all_coordinates = np.concatenate([np.array(all_longitudes).reshape((m,1)),
                                      np.array(all_latitudes).reshape((m,1))], axis = 1)
    window_coords = (all_coordinates[indices,:]).reshape((n**2,2))
    intended_max_latitude = round((window_center[1] + int(n/2)*cell_size),2)
    intended_min_latitude = round((window_center[1] - int(n/2)*cell_size),2)
    intended_max_longitude = round((window_center[0] + int(n/2)*cell_size),2)
    intended_min_longitude = round((window_center[0] - int(n/2)*cell_size),2)
    max_long = round(float(np.max(window_coords[:,0])),2)
    min_long = round(float(np.min(window_coords[:,0])),2)
    max_lat = round(float(np.max(window_coords[:,1])),2)
    min_lat = round(float(np.min(window_coords[:,1])),2)
    if((intended_max_longitude == max_long) & (intended_max_latitude == max_lat) & (intended_min_latitude == min_lat)
       & (intended_min_longitude == min_long)):
        return indices
    else:
        return np.array([])
    
def return_nearest_neighbors_across_red_sea(clong, clat, n, cell_size):

    kdtree = return_kdtree(clong, clat)
    for idx in range(len(clong)):
        window_center = (clong[idx], clat[idx])
        wcenter = (np.array([window_center[0],window_center[1]])).reshape((1,2))
        indices = kdtree.query(wcenter, k=n**2, return_distance=False)
        indices = check_four_corners(indices, clong, clat, window_center, cell_size)
        if(indices.size == 0):
            pass
        else:
            print("yes")

def return_spatial_window_coordinates_matrix(regular_gdf, all_longitudes, all_latitudes, window_center, longitude_window,
                                             latitude_window, rounding_digits):

    window_coords = return_spatial_window_coordinates_via_all_points(all_longitudes, all_latitudes, window_center, longitude_window, latitude_window)
    window_gdf = produce_spatial_window(regular_gdf, window_center[0], window_center[1], longitude_window, latitude_window)
    n = float(np.sqrt(window_coords.shape[0]))
    window_longs = np.sort(np.unique(window_coords[:,0]))
    window_lats = np.sort(np.unique(window_coords[:,1]))
    date_numbers = len(list(regular_gdf.columns[2:]))
    if((n.is_integer()) & (len(window_longs) == int(n)) & (len(window_lats) == int(n))):
        n = int(n)
        #long across, lat down
        window_matrix = np.zeros((n,n,(2+date_numbers)))
        window_matrix[:,:,0] = (np.tile(window_longs,n)).reshape((n,n))
        window_matrix[:,:,1] = (np.repeat(window_lats, n)).reshape((n,n))
        window_matrix[:,:,2:] = return_values_spatial_window(window_gdf, window_matrix, n, date_numbers, rounding_digits)      
        return window_matrix
    else:
        return None
    
def populate_spatial_coordinates(window_center, cell_size, n):

    window_matrix = np.zeros((n,n,2))
    if((n%2)==1):
        begin_int = -1*(int(n/2))
        end_int = (int(n/2)+1)
    else:
       begin_int = -1*(int(n/2))
       end_int = int(n/2) 
    window_lats = [round((window_center[1] + round(cell_size*i,1)),2) for i in range(begin_int,end_int)]
    window_longs = [round((window_center[0] + round(cell_size*i,1)),2) for i in range(begin_int,end_int)]
    window_matrix[:,:,0] = (np.tile(window_longs,n)).reshape((n,n))
    window_matrix[:,:,1] = (np.repeat(window_lats, n)).reshape((n,n))
    return window_matrix
    
def return_spatial_window_coordinates_nonsquare_matrix(regular_gdf, window_center, longitude_window,
                                             latitude_window, rounding_digits, n, cell_size):

    window_gdf = produce_spatial_window(regular_gdf, window_center[0], window_center[1], longitude_window, latitude_window)
    date_numbers = len(list(regular_gdf.columns[2:]))
    #first two columns are longitudes and latitudes and third column is land/sea
    window_matrix = np.zeros((n,n,(3+date_numbers)))
    window_matrix[:,:,0:2] = populate_spatial_coordinates(window_center, cell_size, n)
    for index, row in window_gdf.iterrows():
        polycoords = (return_center_coords(row, rounding_digits)).reshape((2))
        indices = return_matrix_index_given_spatial_coordinates(window_matrix,polycoords)
        if(type(indices) == type((1,1))):
            window_matrix[indices[0],indices[1],2] = 1.

    window_matrix[:,:,3:] = return_values_spatial_window(window_gdf, window_matrix, n, date_numbers, rounding_digits)      
    return window_matrix

def return_only_spatial_window_coordinates_nonsquare_matrix(regular_gdf, window_center, longitude_window,
                                             latitude_window, rounding_digits, n, cell_size):

    window_gdf = produce_spatial_window(regular_gdf, window_center[0], window_center[1], longitude_window, latitude_window)
    date_numbers = len(list(regular_gdf.columns[2:]))
    #first two columns are longitudes and latitudes and third column is land/sea
    window_matrix = np.zeros((n,n,(3+date_numbers)))
    window_matrix[:,:,0:2] = populate_spatial_coordinates(window_center, cell_size, n)
    for index, row in window_gdf.iterrows():
        polycoords = (return_center_coords(row, rounding_digits)).reshape((2))
        indices = return_matrix_index_given_spatial_coordinates(window_matrix,polycoords)
        if(type(indices) == type((1,1))):
            window_matrix[indices[0],indices[1],2] = 1.
      
    return window_matrix
    
def return_month_per_year_indices(dates, month_index, year_index):

    month_in_year_list = []
    for idx, date in enumerate(dates):
        month = int(date.month)
        year = int(date.year)
        if((month == month_index) & (year == year_index)):
            month_in_year_list.append(idx)
    return month_in_year_list

def return_year_indices(dates, year_index):

    year_list = []
    for idx, date in enumerate(dates):
        year = date.year
        if((year == year_index)):
            year_list.append(idx)
    return year_list

    
def aggregate_values_window_matrix(window_matrix, aggregation_type, dates):

    n = window_matrix.shape[0]
    years = [i for i in range(1985,2016)]
    months = [i for i in range(1,13)]
    if(aggregation_type == "month"):
        month_matrix = np.zeros((31,12,n,n))
        for year_index in years:
            for month_index in months:
                month_year_indices = return_month_per_year_indices(dates, month_index, year_index)
                month_year_indices = [(2+myi) for myi in month_year_indices]
                month_matrix[(year_index-1985),(month_index-1),:,:] = (np.max(window_matrix[:,:,month_year_indices], axis = (2))).reshape((n,n))
        return month_matrix
    elif(aggregation_type == "year"):
        year_matrix = np.zeros((12,n,n))
        for year_index in years:
                year_indices = return_month_per_year_indices(dates, month_index, year_index)
                year_indices = [(2+yi) for yi in year_indices]
                year_matrix[(year_index-1985),:,:] = (np.max(window_matrix[:,:,year_indices], axis = (2))).reshape((n,n))
        return year_matrix
    else:
        return None
    
def aggregate_values_window_nonsquare_matrix(window_matrix, aggregation_type, dates):

    n = window_matrix.shape[0]
    years = [i for i in range(1985,2016)]
    months = [i for i in range(1,13)]
    if(aggregation_type == "month"):
        month_matrix = np.zeros((31,12,n,n))
        for year_index in years:
            for month_index in months:
                month_year_indices = return_month_per_year_indices(dates, month_index, year_index)
                month_year_indices = [(3+myi) for myi in month_year_indices]
                month_matrix[(year_index-1985),(month_index-1),:,:] = (np.max(window_matrix[:,:,month_year_indices], axis = (2))).reshape((n,n))
        return month_matrix
    elif(aggregation_type == "year"):
        year_matrix = np.zeros((12,n,n))
        for year_index in years:
                year_indices = return_month_per_year_indices(dates, month_index, year_index)
                year_indices = [(3+yi) for yi in year_indices]
                year_matrix[(year_index-1985),:,:] = (np.max(window_matrix[:,:,year_indices], axis = (2))).reshape((n,n))
        return year_matrix
    else:
        return None

    
def visualize_window_matrix_via_matplot_imshow(window_matrix, date_index, mina, maxa, figname):

    fig, ax = plt.subplots()
    ax.imshow(window_matrix[:,:,(date_index+2)], vmin = mina, vmax = maxa)
    plt.savefig(figname)
    plt.clf()

def visualize_window_monthly_matrix_via_matplot_imshow(month_matrix, month_index, year_index, figname):

    n = month_matrix.shape[2]
    fig, ax = plt.subplots()
    mvalues = (month_matrix[(year_index-1985),(month_index-1),:,:]).reshape((n,n))
    im = ax.imshow(mvalues, vmin = np.min(mvalues), vmax = np.max(mvalues))
    plt.colorbar(im)
    plt.savefig(figname)
    plt.clf()

def visualize_multiple_window_monthly_matrix_via_matplot_imshow(month_matrix, figname):

    months = [i for i in range(0,13)]
    years = [i for i in range(1985,2016)]
    for year_index in years:
        for month_index in months:
            current_figname = figname + str(year_index) + "_" + str(month_index) + ".png"
            visualize_window_monthly_matrix_via_matplot_imshow(month_matrix, month_index, year_index, current_figname)

def visualize_window_monthly_nonsquare_matrix_via_matplot_imshow(month_matrix, mask, month_index, year_index, figname):

    n = month_matrix.shape[2]
    fig, ax = plt.subplots()
    mvalues = (month_matrix[(year_index-1985),(month_index-1),:,:]).reshape((n,n))
    im = ax.imshow(mvalues, alpha = mask.astype('float'), vmin = np.min(mvalues), vmax = np.max(mvalues))
    plt.colorbar(im)
    plt.savefig(figname)
    plt.clf()

def visualize_multiple_window_monthly_nonsquare_matrix_via_matplot_imshow(month_matrix, mask, figname):

    months = [i for i in range(0,13)]
    years = [i for i in range(1985,2016)]
    for year_index in years:
        for month_index in months:
            current_figname = figname + str(year_index) + "_" + str(month_index) + ".png"
            visualize_window_monthly_nonsquare_matrix_via_matplot_imshow(month_matrix, mask, month_index, year_index, current_figname)

def visualize_monthly_data_across_redsea(clong, clat, dates, regular_gdf, folder_name, longitude_window, latitude_window, cell_size, rounding_digits, n):

    sparse_clong = [clong[i] for i in range(1000, len(clong), 10)]
    sparse_clat = [clat[i] for i in range(1000, len(clat), 10)]
    for i,clo in enumerate(sparse_clong):
        cla = sparse_clat[i]
        current_folder = (folder_name + "/longitude_" + str(clo) + "_latitude_" + str(cla))
        window_matrix = return_spatial_window_coordinates_nonsquare_matrix(regular_gdf, (clo, cla), longitude_window, latitude_window, rounding_digits, n, cell_size)
        if(type(window_matrix) == type(np.zeros((1,1)))):
            if(os.path.exists(current_folder) == False):
                os.makedirs(current_folder)
            figname = (current_folder + "/map")
            plot_window_geopandas_dataframe(regular_gdf, "1985-01-01", cell_size, clo, cla, longitude_window, latitude_window, figname)
            month_matrix = aggregate_values_window_nonsquare_matrix(window_matrix, "month", dates)
            figname = (current_folder + "/residuals1_")
            mask = window_matrix[:,:,2]
            visualize_multiple_window_monthly_nonsquare_matrix_via_matplot_imshow(month_matrix, mask, figname)


def visualize_window_in_red_sea(location_index, regular_gdf):

    cell_size = .1
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    center_long = center_longitudes[location_index]
    center_lat = center_latitudes[location_index]
    longitude_window = .7
    latitude_window = .7
    plot_window_geopandas_dataframe(regular_gdf, "1985-01-01", cell_size, center_long, center_lat, longitude_window, latitude_window, figname)

def collect_boundary_masks(clong, clat, longitude_window, latitude_window, rounding_digits, n, cell_size):

    boundary_masks = np.zeros((0,n,n))
    regular_gdf = create_regular_grid_gdf(cell_size, "residuals1")
    for i, clo in enumerate(clong):
        print(i)
        cla = clat[i]
        window_matrix = return_only_spatial_window_coordinates_nonsquare_matrix(regular_gdf, (clo, cla), longitude_window,
                                                                           latitude_window, rounding_digits, n, cell_size)
        mask = (window_matrix[:,:,2:3]).reshape((1,n,n))
        if(int(np.sum(mask)) != n**2):
            boundary_masks = np.concatenate([boundary_masks, mask], axis = 0)
    return boundary_masks


def collect_all_boundary_masks(clong, clat, longitude_window, latitude_window, rounding_digits, n, cell_size):

    boundary_masks = np.zeros((0,n,n))
    regular_gdf = create_regular_grid_gdf(cell_size, "residuals1")
    for i, clo in enumerate(clong):
        print(i)
        cla = clat[i]
        window_matrix = return_only_spatial_window_coordinates_nonsquare_matrix(regular_gdf, (clo, cla), longitude_window,
                                                                           latitude_window, rounding_digits, n, cell_size)
        mask = (window_matrix[:,:,2:3]).reshape((1,n,n))
        boundary_masks = np.concatenate([boundary_masks, mask], axis = 0)
    return boundary_masks


def return_monthly_data_across_redsea(center_longitude, center_latitude, dates, regular_gdf, longitude_window, latitude_window, cell_size, rounding_digits, n):


    window_matrix = return_spatial_window_coordinates_nonsquare_matrix(regular_gdf, (center_longitude, center_latitude), longitude_window, latitude_window, rounding_digits, n, cell_size)
    if(type(window_matrix) == type(np.zeros((1,1)))):
        month_matrix = aggregate_values_window_nonsquare_matrix(window_matrix, "month", dates)
        return month_matrix
    
def return_all_centers():

    rounding_digits = 2
    cell_size = .1
    regular_gdf = create_regular_grid_gdf(cell_size, "residuals1")
    allcoords = return_polygon_centers_gdf(regular_gdf, cell_size, rounding_digits)
    clong = allcoords[:,0].tolist()
    clat = allcoords[:,1].tolist()
    return clong, clat


def return_all_large_scale_centers(cell_size, large_cell_size, data_type):

    rounding_digits = 2
    regular_gdf =create_large_scale_regular_grid_gdf(cell_size, large_cell_size, data_type)
    allcoords = return_polygon_centers_gdf(regular_gdf, cell_size, rounding_digits)
    clong = allcoords[:,0].tolist()
    clat = allcoords[:,1].tolist()
    return clong, clat

def return_monthly_data_across_redsea_with_variables(center_longitude, center_latitude):

    longitude_window = .7
    latitude_window = .7
    cell_size = .1
    regular_gdf = create_regular_grid_gdf(cell_size, "residuals1")
    rounding_digits = 2
    n = 15
    dates = convert_time()
    month_matrix = return_monthly_data_across_redsea(center_longitude, center_latitude, dates, regular_gdf,
                                      longitude_window, latitude_window, cell_size, rounding_digits, n)
    return month_matrix



def aggregate_values_per_location(values_per_location, aggregation_type, dates):

    years = [i for i in range(1985,2016)]
    months = [i for i in range(1,13)]
    if(aggregation_type == "month"):
        month_matrix = np.zeros((31,12))
        for year_index in years:
            for month_index in months:
                month_year_indices = return_month_per_year_indices(dates, month_index, year_index)
                month_matrix[(year_index-1985),(month_index-1)] = np.max(values_per_location[month_year_indices])
        return month_matrix

    elif(aggregation_type == "year"):
        year_matrix = np.zeros((31))
        for year_index in years:
            year_indices = return_year_indices(dates, year_index)
            year_matrix[(year_index-1985)] = np.max(values_per_location[year_indices])
        return year_matrix
    
def return_all_nonunique_centers():
    
    rounding_digits = 2
    cell_size = .1
    regular_gdf = create_regular_grid_gdf(cell_size, "residuals1")
    allcoords = return_nonunique_polygon_centers_gdf(regular_gdf, cell_size, rounding_digits)
    clong = allcoords[:,0].tolist()
    clat = allcoords[:,1].tolist()
    return clong, clat


def return_unique_indices():

    nonunique_centers = return_all_nonunique_centers()
    unique_centers = return_all_centers()
    indices = []
    coord_set = set()
    for idx in range(len(nonunique_centers[0])):
        center_longitude = (nonunique_centers[0])[idx]
        center_latitude = (nonunique_centers[1])[idx]
        center_pt = (center_longitude,center_latitude)
        if (center_pt in coord_set):
            pass
        else:
            indices.append(idx)
            coord_set.add(center_pt)
    return indices

def return_monthly_yearly_data_across_redsea_without_window(data_type, cell_size):

    regular_gdf = create_regular_grid_gdf(cell_size, data_type)
    dates = convert_time()
    centers = return_all_centers()
    monthly_maxima = np.zeros((0,31,12))
    yearly_maxima = np.zeros((0,31))
    rounding_digits = 2
    center_longitudes = centers[0]
    center_latitudes = centers[1]
    buffer = .01
    location_indices = return_unique_indices()
    for idx in location_indices:
        spatial_polygon = regular_gdf.iloc[idx]
        values_per_location = return_values_per_spatial_polygon(spatial_polygon)
        monthly_maxima_per_location = aggregate_values_per_location(values_per_location, "month", dates)
        yearly_maxima_per_location = aggregate_values_per_location(values_per_location, "year", dates)
        monthly_maxima = np.concatenate([monthly_maxima, monthly_maxima_per_location.reshape((1,31,12))], axis = 0)
        yearly_maxima = np.concatenate([yearly_maxima, yearly_maxima_per_location.reshape((1,31))], axis = 0)

    return monthly_maxima, yearly_maxima

def return_window_indices(location_index, center_longitudes, center_latitudes, window_size):

    center_window = (center_longitudes[location_index],center_latitudes[location_index])
    center_longitudes = np.array(center_longitudes)
    center_latitudes = np.array(center_latitudes)
    longitude_indices = ((center_longitudes <= (center_window[0]+window_size)) & (center_longitudes >= center_window[0]-window_size))
    latitude_indices = ((center_latitudes <= (center_window[1]+window_size)) & (center_latitudes >= center_window[1]-window_size))
    window_indices = np.arange(len(center_longitudes))[np.logical_and(longitude_indices,latitude_indices)]
    return window_indices

def match_indices_to_coordinates(spatial_coordinates, center_longitudes, center_latitudes, n):

    window_matrix = -1*np.ones((n,n,4))
    for i in range(n):
        for j in range(n):
            long = spatial_coordinates[i,j,0]
            lat = spatial_coordinates[i,j,1]
            long_tf = np.array(center_longitudes == long)
            lat_tf = np.array(center_latitudes == lat)
            window_matrix[i,j,0] = long
            window_matrix[i,j,1] = lat
            value_sum = np.sum(np.logical_and(long_tf,lat_tf))
            values = np.arange(len(center_longitudes))[np.logical_and(long_tf,lat_tf)]
            if(value_sum != 0):
                window_matrix[i,j,2] = int(values)
                window_matrix[i,j,3] = 1.

    return window_matrix


def return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n):

    window_center = (center_longitudes[location_index],center_latitudes[location_index])
    spatial_coordinates = populate_spatial_coordinates(window_center, cell_size, n)
    window_matrix = match_indices_to_coordinates(spatial_coordinates, center_longitudes, center_latitudes, n)
    return window_matrix


def return_large_scale_to_small_scale_window_matrix(location_index, large_center_longitudes, large_center_latitudes,
                                                    center_longitudes, center_latitudes, cell_size, n):

    window_center = (large_center_longitudes[location_index], large_center_latitudes[location_index])
    spatial_coordinates = populate_spatial_coordinates(window_center, cell_size, n)
    window_matrix = match_indices_to_coordinates(spatial_coordinates, center_longitudes, center_latitudes, n)
    return window_matrix


def return_unique_monthly_maxima():

    monthly_matrix = np.load(home_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/maxima/monthly_maxima_residuals1_one_tenth.npy")
    centers = return_all_nonunique_centers()
    ncenters = len(centers[0])
    centers = np.concatenate([(np.array(centers[0])).reshape(ncenters,1),
                              (np.array(centers[1])).reshape((ncenters,1))], axis = 1)
    unique_centers_and_indices = np.unique(centers, return_index = True, return_counts = True, axis = 0)
    unique_indices = unique_centers_and_indices[1]
    unique_monthly_maxima = monthly_matrix[unique_indices,:,:]
    return unique_monthly_maxima

def return_unique_frechet_maxima(time_type, data_type):

    time_matrix = np.load(home_folder +
                          "/masked_neural_likelihood/evaluate_nn/gev_to_frechet/frechet_data/frechet_transformed_"
                          + str(time_type) + "_" + str(data_type) + "_maxima_one_tenth.npy")
    centers = return_all_nonunique_centers()
    ncenters = len(centers[0])
    centers = np.concatenate([(np.array(centers[0])).reshape(ncenters,1),
                              (np.array(centers[1])).reshape((ncenters,1))], axis = 1)
    unique_centers_and_indices = np.unique(centers, return_index = True, return_counts = True, axis = 0)
    unique_indices = unique_centers_and_indices[1]
    unique_monthly_maxima = time_matrix[unique_indices,:,:]
    return unique_monthly_maxima



def return_monthly_maxima_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n, residual_type):

    monthly_matrix = np.log(np.load(home_folder + "/masked_neural_likelihood/evaluate_nn/gev_to_frechet/frechet_data/frechet_transformed_monthly_" + residual_type + "_maxima_one_tenth.npy"))
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    monthly_window = np.zeros((n,n,31,12))
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            idx = int(window_matrix[i,j,2])
            #not observed
            if(idx == -1):
                monthly_window[i,j,:,:] = np.nan
            else:
                monthly_window[i,j,:,:] = monthly_matrix[idx,:,:]
                mask[i,j] = window_matrix[i,j,3]
    return monthly_window, mask


def return_yearly_maxima_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n, residuals_type):
    yearly_matrix = np.log(np.load(home_folder + "/masked_neural_likelihood/evaluate_nn/gev_to_frechet/frechet_data/frechet_transformed_yearly_" + residuals_type + "_maxima_one_tenth.npy"))
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    yearly_window = np.zeros((n,n,31))
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            idx = int(window_matrix[i,j,2])
            if(idx == -1):
                yearly_window[i,j,:] = np.nan
            else:
                yearly_window[i,j,:] = yearly_matrix[idx,:]
                mask[i,j] = window_matrix[i,j,3]
    return yearly_window, mask

def return_yearly_maxima_window_matrix_without_frechet(location_index, center_longitudes, center_latitudes, cell_size, n, residuals_type):
    yearly_matrix = np.load(home_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/maxima/yearly_maxima_" + residuals_type + "_one_tenth.npy")
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    yearly_window = np.zeros((n,n,31))
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            idx = int(window_matrix[i,j,2])
            if(idx == -1):
                yearly_window[i,j,:] = np.nan
            else:
                yearly_window[i,j,:] = yearly_matrix[idx,:]
                mask[i,j] = window_matrix[i,j,3]
    return yearly_window, mask



def return_nontransformed_monthly_maxima_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n):

    monthly_matrix = np.load(home_folder + "/masked_neural_likelihood/evaluate_nn/data/one_tenth/maxima/monthly_maxima_residuals1_one_tenth.npy")
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    monthly_window = np.zeros((n,n,31,12))
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            idx = int(window_matrix[i,j,2])
            monthly_window[i,j,:,:] = monthly_matrix[idx,:,:]
            mask[i,j] = window_matrix[i,j,3]
    return monthly_window, mask

def frechet_transformation_via_rscript(idx, unique_index, residual_type, year_index):
     
     subprocess.run(["Rscript", "gev_to_frechet_per_year.R", str(idx+1), str(unique_index+1), str(residual_type),
                     str(year_index+1)],
                    check = True, capture_output = True, text = False)
     frechet_x = np.load((home_folder + "/masked_neural_likelihood/evaluate_nn/temp_frech.npy"))
     return frechet_x

def frechet_transformation(idx, unique_index, residual_type, year_index):
     
     frechet_values = frechet_transformation_via_rscript(idx, unique_index, residual_type, year_index)
     return frechet_values
     
def return_yearly_maxima_window_matrix_with_frechet_transformation(location_index, center_longitudes, center_latitudes,
                                                                   cell_size, n, residuals_type):

    yearly_matrix = np.load(home_folder + "/masked_neural_likelihood/evaluate_nn/gev_to_frechet/frechet_data/unique_frechet_transformed_yearly_" + residuals_type + "_maxima_one_tenth.npy")
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    yearly_window = np.zeros((n,n,31))
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            idx = int(window_matrix[i,j,2])
            if(idx == -1):
                yearly_window[i,j,:] = np.nan
            else:
                yearly_window[i,j,:] = yearly_matrix[idx,:]
                mask[i,j] = window_matrix[i,j,3]
    return yearly_window, mask

def return_yearly_maxima_window_matrix_with_frechet_transformation_large_scale(location_index, center_longitudes, center_latitudes,
                                                                               large_center_longitudes, large_center_latitudes,
                                                                               cell_size, n, residuals_type):

    yearly_matrix = np.load(home_folder + "/masked_neural_likelihood/evaluate_nn/gev_to_frechet/frechet_data/unique_frechet_transformed_yearly_" + residuals_type + "_maxima_one_tenth.npy")
    window_matrix = return_large_scale_to_small_scale_window_matrix(location_index, large_center_longitudes, large_center_latitudes,
                                                    center_longitudes, center_latitudes, cell_size, n)
    yearly_window = np.zeros((n,n,31))
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            idx = int(window_matrix[i,j,2])
            if(idx == -1):
                yearly_window[i,j,:] = np.nan
            else:
                yearly_window[i,j,:] = yearly_matrix[idx,:]
                mask[i,j] = window_matrix[i,j,3]
    return yearly_window, mask

def return_yearly_maxima_window_matrix_with_frechet_transformation_per_year(location_index, center_longitudes, center_latitudes,
                                                                   cell_size, n, residuals_type, year_index):

    unique_indices = return_unique_indices()
    window_matrix = return_window_matrix(location_index, center_longitudes, center_latitudes, cell_size, n)
    yearly_window = np.zeros((n,n))
    mask = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            idx = int(window_matrix[i,j,2])
            if(idx == -1):
                yearly_window[i,j] = np.nan
            else:
                print(i)
                yearly_window[i,j] = frechet_transformation(idx, unique_indices[idx], residuals_type, year_index)
                print(yearly_window[i,j])
                mask[i,j] = window_matrix[i,j,3]
    return yearly_window, mask

def return_unique_gev_estimates():

    unique_indices = return_unique_indices()
    yearly_residuals1_gev_estimates = np.load("gev_to_frechet/parameter_estimates/yearly_residuals1_maxima_gev_parameter_estimates_one_tenth.npy")
    yearly_residuals2_gev_estimates = np.load("gev_to_frechet/parameter_estimates/yearly_residuals2_maxima_gev_parameter_estimates_one_tenth.npy")
    monthly_residuals1_gev_estimates = np.load("gev_to_frechet/parameter_estimates/monthly_residuals1_maxima_gev_parameter_estimates_one_tenth.npy")
    monthly_residuals2_gev_estimates = np.load("gev_to_frechet/parameter_estimates/monthly_residuals2_maxima_gev_parameter_estimates_one_tenth.npy")

    np.save("gev_to_frechet/parameter_estimates/unique_yearly_residuals1_maxima_gev_parameter_estimates_one_tenth.npy", yearly_residuals1_gev_estimates[unique_indices,:])
    np.save("gev_to_frechet/parameter_estimates/unique_yearly_residuals2_maxima_gev_parameter_estimates_one_tenth.npy", yearly_residuals2_gev_estimates[unique_indices,:])
    np.save("gev_to_frechet/parameter_estimates/unique_monthly_residuals1_maxima_gev_parameter_estimates_one_tenth.npy", monthly_residuals1_gev_estimates[unique_indices,:])
    np.save("gev_to_frechet/parameter_estimates/unique_monthly_residuals2_maxima_gev_parameter_estimates_one_tenth.npy", monthly_residuals2_gev_estimates[unique_indices,:])




