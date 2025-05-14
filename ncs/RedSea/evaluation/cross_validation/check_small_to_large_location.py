import numpy as np
from append_directories import *


def convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes):
    
    long = large_center_longitudes[large_location_index]
    lat = large_center_latitudes[large_location_index]
    long_tf = np.array(np.abs(np.array(center_longitudes) - long) < .01)
    lat_tf = np.array(np.abs(np.array(center_latitudes)- lat) < .01)
    value_sum = np.sum(np.logical_and(long_tf,lat_tf))
    values = np.arange(len(center_longitudes))[np.logical_and(long_tf,lat_tf)]
    if(value_sum != 0):
        return int(values)
    else:
        return -1
    
def small_to_large_conversion():

    RS_folder = append_directory(3)
    location_indices = np.load("data/cell_size_0.3/NCS_CV_sampled_locations.npy")
    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_0.3_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_0.3_cell_size.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    location_matrix = np.zeros((location_indices.shape[0],2))
    for i,large_location_index in enumerate(location_indices):
        small = convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                    large_center_longitudes, large_center_latitudes)
        location_matrix[i,0] = location_indices[i]
        location_matrix[i,1] = small

    np.save("data/cell_size_0.3/NCS_CV_sampled_locations.npy", location_matrix)


small_to_large_conversion()