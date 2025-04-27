import numpy as np
import os

def extract_location(location_file):

    return int(location_file.split("_")[2])

def collect_locations(nl_type, alpha = None):

    locations = []
    if alpha is None:
        location_files = os.listdir(("data/" + nl_type))
    else:
        location_files = os.listdir(("data/" + nl_type + "/alpha_" + str(alpha)))

    for location_file in location_files:
        locations.append(extract_location(location_file))

    return locations

def convert_files(nrep, year_index, call, nl_type, alpha = None):

   locations = collect_locations(nl_type, alpha)
   for location in locations:
        if alpha is None:
            location_folder = "data/" + nl_type + "/location_index_" + str(location)
        else:
            location_folder = "data/" + nl_type + "/alpha_" + str(alpha) + "/location_index_" + str(location)
        current_file = (location_folder + "/ncs_images_year_" + str(year_index) + "_"
                           + str(nrep) + "_" + str(call) + ".png.npy")

        if os.path.exists(current_file):
            ncs_images = np.load((location_folder + "/ncs_images_year_" + str(year_index) + "_"
                              + str(nrep) + "_" + str(call) + ".png.npy"))
            os.remove(current_file)
            new_file = (location_folder + "/ncs_images_year_" + str(year_index) + "_"
                           + str(nrep) + "_" + str(call) + ".npy")
            np.save(new_file, ncs_images)


nrep = 500
year_index = 0
call = 0
nl_type = "fixed"
alpha = 1.6
convert_files(nrep, year_index, call, nl_type, alpha = alpha)
