import numpy as np
from append_directories import *
RS_folder = append_directory(3)
eval_folder = append_directory(2)
sys.path.append(eval_folder)
import matplotlib.pyplot as plt
import seaborn as sns
from process_red_sea_data import *
from collect_ncs_images import *

def extract_location(location_file):

    print(location_file)
    return int(location_file.split("_")[2])

def index_to_matrix_index(index, n):
    return (int(index / n), int(index % n))

def collect_locations(nl_type, mask_number, cell_size, alpha = None):

    locations = []
    if alpha is None:
        location_files = os.listdir(("data/cell_size_" + str(cell_size) + "/mask" + str(mask_number) + "/" + nl_type))
    else:
        location_files = os.listdir(("data/cell_size_" + str(cell_size) + "/mask" +
                                      str(mask_number) + "/" + nl_type + "/alpha_" + str(alpha)))

    for location_file in location_files:
        if(".png" in location_file):
            pass
        else:
            locations.append(extract_location(location_file))

    return locations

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
    

def produce_large_to_small_location_indices(nl_type, mask_number, cell_size, alpha = None):

    large_locations = collect_locations(nl_type, mask_number, cell_size, alpha = None)
    small_locations = np.zeros((len(large_locations),2))
    large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(cell_size) + "_cell_size.npy"))
    large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(cell_size) + "_cell_size.npy"))
    center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
    center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
    for i,large_location_index in enumerate(large_locations):
        small_location = convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes)
        small_locations[i,0] = large_location_index
        small_locations[i,1] = small_location
    
    return small_locations


nl_type = "mean"
mask_number = 2
cell_size = .3
sl = produce_large_to_small_location_indices(nl_type, mask_number, cell_size, alpha = None)
np.save("data/large_small_scale_.3_.1.npy", sl)