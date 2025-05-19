import numpy as np
import matplotlib.pyplot as plt
import torch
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


large_cell_size = .3
RS_folder = append_directory(3)
all_boundary_masks = np.load((RS_folder + "/data/all_boundary_masks.npy"))
large_center_longitudes = np.load((RS_folder + "/data/center_longitudes_" + str(large_cell_size) + "_cell_size.npy"))
large_center_latitudes = np.load((RS_folder + "/data/center_latitudes_" + str(large_cell_size) + "_cell_size.npy"))
center_longitudes = np.load((RS_folder + "/data/center_longitudes.npy"))
center_latitudes = np.load((RS_folder + "/data/center_latitudes.npy"))
mask_type = "midsparse"
nl_type = "mean"
nrep = 250
large_location_index = 184
p = .025
alpha = None
if alpha is None:
    ncs_file = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/location_index_" +
                str(large_location_index) + "/ncs_images_year_0_" + str(p) + "_" + str(nrep) + "_0.npy")
    mask_file = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/location_index_" +
                str(large_location_index) + "/mask_year_0_.npy")
else:
    ncs_file = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha) + 
                "/location_index_" + str(large_location_index) + "/ncs_images_year_0_" + str(p) + "_"
                + str(nrep) + "_0.npy")
    mask_file = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha) + 
                "/location_index_" + str(large_location_index) + "/mask_year_0_.npy")
    
n = 20
padded_n = 24
missing_index = 211
ncs_images = np.load(ncs_file)
ncs_images = ncs_images[:,:,2:22,2:22]
print(ncs_images.reshape((nrep,n**2))[:,missing_index])
mask = ((np.load(mask_file)).astype(int)).astype(float)
small_location_index = convert_large_to_small_scale_location_index(large_location_index, center_longitudes, center_latitudes,
                                                large_center_longitudes, large_center_latitudes)
boundary_mask = ((all_boundary_masks[small_location_index,:,:]).astype(int)).astype(float)
mask = np.logical_and(mask, boundary_mask)
mask = (mask.astype(int)).astype(float)
n = 20
for i in range(0,250):
    fig, ax = plt.subplots(ncols = 2, nrows = 1)
    ax[0].imshow(ncs_images[i,:,:,:].reshape((n,n)), alpha = mask, vmin = -2, vmax = 6)
    ax[1].imshow(ncs_images[i,:,:,:].reshape((n,n)), vmin = -2, vmax = 6)
    plt.savefig("ncs_viz_" + str(i) + ".png")