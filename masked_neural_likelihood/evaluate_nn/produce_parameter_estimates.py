import numpy as np
from process_red_sea_data import *



def produce_nl_parameter_estimates(nl_surfaces, date_type, increment):

    #assume shape = (31,12,m,m)
    if(date_type == "monthly"):
        total_year = 31
        total_month = 12
        parameter_estimates = np.zeros((total_year, total_month,2))
        for year_index in range(total_year):
            for month_index in range(total_month):
                parameter_estimates[year_index,month_index,:] = produce_nl_parameter_estimate_per_field(nl_surfaces[year_index,month_index,:,:], increment)
        return parameter_estimates
    else:
        total_year = 31
        parameter_estimates = np.zeros((total_year, 2))
        for year_index in range(total_year):
            parameter_estimates[year_index,:] = produce_nl_parameter_estimate_per_field(nl_surfaces[year_index,:,:], increment)
        return parameter_estimates


def produce_nl_parameter_estimate_per_field(nl_field, increment):

    m = nl_field.shape[0]
    max_idx = int(np.argmax(nl_field))
    max_index = np.array([int(max_idx/m), int(max_idx%m)])
    possible_values = [round(i*increment,2) for i in range(1,(m+1))]
    parameter_estimate = (np.array([possible_values[max_index[0]], possible_values[max_index[1]]])).reshape((2))
    return parameter_estimate

def produce_nl_parameter_estimates_per_multiple_fields(nl_fields, date_type, increment):

    total_months = 12
    total_years = 31
    m = nl_fields.shape[2]
    if(date_type == "monthly"):
        log_nl_field = np.sum(np.log(nl_fields.reshape((total_years*total_months,m,m))), axis = 0)
    else:
        log_nl_field = np.sum(np.log(nl_fields.reshape((total_years,m,m))), axis = 0)
    max_idx = int(np.argmax(log_nl_field))
    max_index = np.array([int(max_idx/m), int(max_idx%m)])
    possible_values = [round(i*increment,2) for i in range(1,(m+1))]
    parameter_estimate = (np.array([possible_values[max_index[0]], possible_values[max_index[1]]])).reshape((2))
    return parameter_estimate


def produce_nl_parameter_estimates_across_locations_with_variables():

    version_type = "model2"
    n = 20
    increment = .05
    date_type = "yearly"
    residual_type = "residuals2"
    image_name = str(n) + "_by_" + str(n)
    total_year = 31
    total_month = 12
    centers = return_all_centers()
    number_of_locations = len(centers[0])
    if(date_type == "monthly"):
        parameter_estimates = np.zeros((number_of_locations,total_year,total_month,2))
        for location_index in range(len(centers[0])):
            nl_surfaces = np.load("data/one_tenth/" + image_name + "/" + version_type + "/gumbel_transformed_" + date_type + "__maxima_" + residual_type + "_nl_surfaces_location_" + str(location_index) + ".npy")
            parameter_estimates[location_index,:,:,:] = produce_nl_parameter_estimates(nl_surfaces, date_type, increment)
    else:
        parameter_estimates = np.zeros((number_of_locations,total_year,2))
        for location_index in range(len(centers[0])):
            nl_surfaces = np.load("data/one_tenth/" + image_name + "/" + version_type + "/gumbel_transformed_" + date_type + "_maxima_" + residual_type + "_nl_surfaces_location_" + str(location_index) + ".npy")
            parameter_estimates[location_index,:,:] = produce_nl_parameter_estimates(nl_surfaces, date_type, increment)
    
    np.save("data/one_tenth/" + image_name + "/" + version_type + "/gumbel_transformed_" + date_type + "_maxima_" + residual_type +"_maxima_nl_parameter_estimates.npy", parameter_estimates)


def produce_nl_parameter_estimates_per_multiple_fields_across_locations_with_variables():

    version_type = "model2"
    date_type = "yearly"
    residual_type = "residuals2"
    total_year = 31
    total_month = 12
    n = 20
    image_name = str(n) + "_by_" + str(n)
    centers = return_all_centers()
    number_of_locations = len(centers[0])
    parameter_estimates = np.zeros((number_of_locations,2))
    increment = .05
    for location_index in range(len(centers[0])):
        nl_surfaces = np.load("data/one_tenth/" + image_name + "/" + version_type + "/gumbel_transformed_" + date_type + "_maxima_" + residual_type + "_nl_surfaces_location_" + str(location_index) + ".npy")
        parameter_estimates[location_index,:] = produce_nl_parameter_estimates_per_multiple_fields(nl_surfaces, date_type, increment)
        print(parameter_estimates[location_index,:])
    
    np.save("data/one_tenth/" + image_name + "/" + version_type + "/gumbel_transformed_" + date_type + "_maxima_" + residual_type + "_multiple_nl_parameter_estimates.npy", parameter_estimates)


def produce_calibrated_nl_parameter_estimates_per_multiple_fields_across_locations_with_variables():

    version_type = "model1"
    date_type = "yearly"
    residual_type = "residuals2"
    total_year = 30
    total_month = 12
    n = 20
    image_name = str(n) + "_by_" + str(n)
    centers = return_all_centers()
    number_of_locations = len(centers[0])
    parameter_estimates = np.zeros((number_of_locations,2))
    increment = .05
    for location_index in range(len(centers[0])):
        calibrated_nl_surfaces = np.load("data/one_tenth/" + image_name + "/" + version_type + "/gumbel_transformed_" + date_type + "_maxima_" + residual_type + "_calibrated_nl_surfaces_location_" + str(location_index) + ".npy")
        parameter_estimates[location_index,:] = produce_nl_parameter_estimates_per_multiple_fields(calibrated_nl_surfaces, date_type, increment)
        print(parameter_estimates[location_index,:])
    
    np.save("data/one_tenth/" + image_name + "/" + version_type + "/gumbel_transformed_" + date_type + "_maxima_" + residual_type + "_multiple_calibrated_nl_parameter_estimates.npy", parameter_estimates)


def produce_parameter_estimates_per_fixed_value(fixed_smooth):


    n = 20
    increment = .05
    m = 40
    number_of_locations = 4379
    model_version = "model2"

    image_folder = str(n) + "_by_" + str(n)
    data_folder = "data/one_tenth/" + image_folder + "/" + model_version
    possible_smooths = np.array([round(increment*i,2) for i in range(m)])
    possible_ranges = np.array([round(increment*i,2) for i in range(m)])
    total_years = 31

    ranges_per_fixed_smooth = np.zeros((number_of_locations,total_years))
    nl_difference_per_fixed_smooth = np.zeros((number_of_locations,total_years))
    for location_index in range(number_of_locations):

        #number of locations,years,40,40
        calibrated_nl_surfaces = np.log(np.load((data_folder + "/gumbel_transformed_yearly_maxima_residuals2_calibrated_nl_surfaces_location_" + str(location_index) + ".npy")))
        mx_index = np.argwhere(possible_smooths == fixed_smooth)
        for year_index in range(total_years):
            calibrated_nl_per_smooth = (calibrated_nl_surfaces[year_index,:,mx_index]).reshape((m))
            mx_range_index = np.argmax(calibrated_nl_per_smooth)
            range_value_per_fixed_smooth = possible_ranges[mx_range_index]
            nl_per_fixed_smooth = np.subtract(np.max(calibrated_nl_surfaces[year_index,:,:]),calibrated_nl_per_smooth[mx_range_index])
            ranges_per_fixed_smooth[location_index,year_index] = range_value_per_fixed_smooth
            nl_difference_per_fixed_smooth[location_index,year_index] = nl_per_fixed_smooth

    np.save((data_folder + "/parameter_estimates/calibrated_nl_difference_fixed_smooth_" + str(fixed_smooth) + ".npy"), nl_difference_per_fixed_smooth)
    np.save((data_folder + "/parameter_estimates/calibrated_nl_ranges_fixed_smooth_" + str(fixed_smooth) + ".npy"), ranges_per_fixed_smooth)

def produce_mean_parameter_estimates():

    nl_estimates = np.load("data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_nl_parameter_estimates.npy")
    nlocations = nl_estimates.shape[0]
    mean_estimates = np.zeros((nlocations,2))
    for i in range(nlocations):
        mean_estimates[i,:] = np.array([np.mean(nl_estimates[i,:,0]), np.mean(nl_estimates[i,:,1])])
        print(mean_estimates[i,:])
    np.save("data/one_tenth/20_by_20/gumbel_transformed_yearly_maxima_residuals2_multiple_nl_parameter_estimates.npy", mean_estimates)


