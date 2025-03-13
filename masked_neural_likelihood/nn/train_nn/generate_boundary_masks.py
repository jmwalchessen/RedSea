import numpy as np
import shapely
import pyreadr
import pandas as pd
import geopandas as gpd
import pickle
import datetime
from append_directories import append_directory

def data_folder():
    redsea_folder = append_directory(4)
    return redsea_folder

def load_RSdata():
    redsea_folder = data_folder()
    RSdata = pyreadr.read_r((redsea_folder + "/DATA.Rdata"))
    return RSdata

def load_residuals1():
    redsea_folder = data_folder()
    with open((redsea_folder + '/detrended_residuals1.pkl'), 'rb') as f:
        residuals1 = pickle.load(f)
    return residuals1

def load_residuals2():
    redsea_folder = data_folder()
    with open((redsea_folder + '/detrended_residuals2.pkl'), 'rb') as f:
        residuals2 = pickle.load(f)
    return residuals2

def create_regular_grid(gdf, cell_size):

    xmin, ymin, xmax, ymax= gdf.total_bounds
    grid_cells = []
    for x0 in np.arange(xmin, xmax+cell_size, cell_size ):
        for y0 in np.arange(ymin, ymax+cell_size, cell_size):
            # bounds
            x1 = x0-cell_size
            y1 = y0+cell_size
            grid_cells.append( shapely.geometry.box(x0, y0, x1, y1)  )
    regular_cell = gpd.GeoDataFrame(grid_cells, columns=['geometry'], crs="EPSG:4326")
    return regular_cell

def create_regular_grid_gdf(cell_size, data_type):

    gdf = create_geopandas_dataframe(data_type)
    regular_grid = create_regular_grid(gdf, cell_size)
    regular_gdf = gpd.sjoin(regular_grid, gdf, how = 'inner')
    return regular_gdf

def produce_spatial_window(regular_gdf, center_longitude, center_latitude, longitude_window, latitude_window):

    window_longitude_min = center_longitude-longitude_window
    window_latitude_min = center_latitude-latitude_window
    window_longitude_max = center_longitude+longitude_window
    window_latitude_max = center_latitude+latitude_window
    window_gdf = regular_gdf.cx[window_longitude_min:window_longitude_max,window_latitude_min:window_latitude_max]
    return window_gdf

def populate_spatial_coordinates(window_center, cell_size, n):

    window_matrix = np.zeros((n,n,2))
    if((n%2) == 0):
        begin_int = -1*(int(n/2))
        end_int = int(n/2)
    else:
        begin_int = -1*(int(n/2))
        end_int = int(n/2+1)
    window_lats = [round((window_center[1] + round(cell_size*i,1)),2) for i in range(begin_int,end_int)]
    window_longs = [round((window_center[0] + round(cell_size*i,1)),2) for i in range(begin_int,end_int)]
    window_matrix[:,:,0] = (np.tile(window_longs,n)).reshape((n,n))
    window_matrix[:,:,1] = (np.repeat(window_lats, n)).reshape((n,n))

    return window_matrix

def return_center_coords(spatial_polygon, rounding_digits):

    poly_coords = shapely.get_coordinates(shapely.centroid(spatial_polygon.geometry))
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

#without all observed
def collect_boundary_masks(regular_gdf, clong, clat, longitude_window, latitude_window, rounding_digits, n, cell_size):

    boundary_masks = np.zeros((0,n,n))
    for i in range(len(clat)):
        cla = clat[i]
        clo = clong[i]
        window_matrix = return_only_spatial_window_coordinates_nonsquare_matrix(regular_gdf, (clo, cla), longitude_window,
                                                                           latitude_window, rounding_digits, n, cell_size)
        mask = (window_matrix[:,:,2:3]).reshape((1,n,n))
        if(int(np.sum(mask)) != n**2):
            boundary_masks = np.concatenate([boundary_masks, mask], axis = 0)
    return boundary_masks

def convert_time():

    RSdata = load_RSdata()
    days = (RSdata["day"]).to_numpy()
    months = (RSdata["month"]).to_numpy()
    years = (RSdata["year"]).to_numpy()
    dates = []
    for i, current_year in enumerate(years):
        current_month = months[i]
        current_day = days[i]
        dates.append(datetime.date(int(current_year[0]), int(current_month[0]), int(current_day[0])))
    return dates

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

def return_longitudes_and_latitudes():
    RSdata = load_RSdata()
    loc = (RSdata["loc"]).to_numpy()
    longitudes = loc[:,0]
    #longitudes (32 to 43) east-west
    latitudes = loc[:,1]
    return longitudes, latitudes

def name_columns_geopandas_dataframe(gdf):

    dates = convert_time()
    gdf.columns = ([str(date) for date in dates] + ["geometry"])

def create_geopandas_dataframe(data_type):
    if(data_type == "raw"):
        RSdata = load_RSdata()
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

def save_boundary_masks(n, longitude_window, latitude_window):
    cell_size = .1
    regular_gdf = create_regular_grid_gdf(cell_size, "residuals1")
    #sides are 38.98 by .1 and 17.82 by .1
    #centers are 39.03 by .1 and 17.87 by .1
    rounding_digits = 2
    allcoords = return_polygon_centers_gdf(regular_gdf, cell_size, rounding_digits)
    clong = allcoords[:,0].tolist()
    clat = allcoords[:,1].tolist()
    boundary_masks = collect_boundary_masks(regular_gdf, clong, clat, longitude_window, latitude_window, rounding_digits, n, cell_size)
    folder_name = "data/one_tenth/" + str(n) + "_by_" + str(n)
    np.save((folder_name + "/masks/boundary_masks.npy"), boundary_masks)

def convert_np_array_to_csv(masks):

    masks = masks.reshape((masks.shape[0], masks.shape[1]**2))
    df = pd.DataFrame(masks)
    df.to_csv("data/one_tenth/15_by_15/masks/flattened_boundary_masks.csv")
    

n = 20
longitude_window = 1.
latitude_window = 1.
save_boundary_masks(n, longitude_window, latitude_window)