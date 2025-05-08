import numpy as np
import matplotlib.pyplot as plt
import os

def extract_location(location_file):
    return int(location_file.split("_")[2])

def index_to_matrix_index(index, n):
    return (int(index / n), int(index % n))

def collect_locations(large_cell_size, nl_type, alpha = None, mask_number = None, mask_type = None):

    locations = []
    if alpha is None:
        if mask_number is not None:
            location_files = os.listdir(("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type))
        else:
            location_files = os.listdir(("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type))

    else:
        if mask_number is not None:
            location_files = os.listdir(("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type
                                         + "/alpha_" + str(alpha)))
        else:
            location_files = os.listdir(("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha)))

    for location_file in location_files:
        if ".png" in location_file:
            pass
        else:
            extr = extract_location(location_file)
            locations.append(extr)

    return locations

def create_lcs_file(large_location_index, year_index, missing_index, large_cell_size,
                    nl_type, alpha = None, mask_number = None, mask_type = None):

    if mask_type is None:
        if alpha is None:
            lcs_file = ("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/location_index_" + 
                        str(large_location_index) + "/univariate_lcs_nugget_1e1_500_year_" + str(year_index)
                          + "_" + str(missing_index+1) + ".npy")
        else:

            lcs_file = ("data/cell_size_" + str(large_cell_size) + "/mask" + str(mask_number) + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + 
                        str(large_location_index) + "/univariate_lcs_nugget_1e1_500_year_" + str(year_index)
                          + "_" + str(missing_index+1) + ".npy")
    else:
        if alpha is None:
            lcs_file = ("data/cell_size_" + str(large_cell_size) + "/" + str(mask_type) + "/" + nl_type + "/location_index_" + 
                        str(large_location_index) + "/univariate_lcs_nugget_1e1_500_year_" + str(year_index)
                          + "_" + str(missing_index+1) + ".npy")
        else:

            lcs_file = ("data/cell_size_" + str(large_cell_size) + "/" + mask_type + "/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + 
                        str(large_location_index) + "/univariate_lcs_nugget_1e1_500_year_" + str(year_index)
                          + "_" + str(missing_index+1) + ".npy")
            
    return lcs_file

def collect_locations_for_missing_lcs(year_index, large_cell_size, nl_type, alpha = None, mask_number = None, mask_type = None):

    large_cv_locations = collect_locations(large_cell_size, nl_type, alpha = alpha, mask_number = mask_number, mask_type = mask_type)
    location_indices = []
    missing_index = 210
    for large_cv_location in large_cv_locations:
        if((large_cv_location != 101) & (large_cv_location != 253)):
            lcs_file = create_lcs_file(large_cv_location, year_index, missing_index, large_cell_size, nl_type, alpha = alpha, mask_number = mask_number, mask_type = mask_type)
            lcs_values = np.load(lcs_file)
            if(lcs_values.size <= 1):
                location_indices.append(large_cv_location)

    return location_indices


large_cell_size = .3
nl_type = "fixed"
alpha = 1.
mask_number = None
mask_type = "sparse"
year_index = 0
collect_locations_for_missing_lcs(year_index, large_cell_size, nl_type, alpha = alpha,
                                                     mask_number = mask_number, mask_type = mask_type)
print(len(location_indices))