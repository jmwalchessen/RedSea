import numpy as np
from process_red_sea_data import *



def produce_nl_parameter_estimates(nl_surfaces):

    #assume shape = (31,12,m,m)
    total_year = 31
    total_month = 12
    parameter_estimates = np.zeros((total_year, total_month,2))
    for year_index in total_year:
        for month_index in total_month:
            parameter_estimates[year_index,month_index,:] = produce_nl_parameter_estimate_per_field(nl_surfaces[year_index,month_index,:,:])
    return parameter_estimates


def produce_nl_parameter_estimate_per_field(nl_field, increment):

    m = nl_field.shape[0]
    max_idx = int(np.argmax(nl_field))
    max_index = np.array([int(max_idx/m), int(max_idx%m)])
    possible_values = [round(i*increment,2) for i in range(1,(m+1))]
    parameter_estimate = (np.array([possible_values[max_index[0]], possible_values[max_index[1]]])).reshape((2))
    return parameter_estimate

def produce_nl_parameter_estimates_per_multiple_fields(nl_fields, increment):

    total_months = 12
    total_years = 31
    m = nl_fields.shape[2]
    log_nl_field = np.sum(np.log(nl_fields.reshape((total_years*total_months,m,m))), axis = 0)
    max_idx = int(np.argmax(log_nl_field))
    max_index = np.array([int(max_idx/m), int(max_idx%m)])
    possible_values = [round(i*increment,2) for i in range(1,(m+1))]
    parameter_estimate = (np.array([possible_values[max_index[0]], possible_values[max_index[1]]])).reshape((2))
    return parameter_estimate


def produce_nl_parameter_estimates_across_locations_with_variables():

    version_type = "model10"
    nl_surfaces = np.load("data/one_tenth/15_by_15/" + version_type + "/gumbel_transformed_monthly_maxima_nl_surfaces.npy")
    total_year = 30
    total_month = 12
    centers = return_all_centers()
    number_of_locations = len(centers[0])
    parameter_estimates = np.zeros((number_of_locations,total_year,total_month,2))
    for location_index in range(len(centers[0])):
        parameter_estimates[location_index,:,:,:] = produce_nl_parameter_estimates(nl_surfaces[location_index,:,:,:,:])
    
    np.save("data/one_tenth/15_by_15/" + version_type + "/gumbel_transformed_monthly_maxima_nl_parameter_estimates.npy", parameter_estimates)


def produce_nl_parameter_estimates_per_multiple_fields_across_locations_with_variables():

    version_type = "model10"
    total_year = 30
    total_month = 12
    centers = return_all_centers()
    number_of_locations = len(centers[0])
    parameter_estimates = np.zeros((number_of_locations,2))
    increment = .05
    for location_index in range(len(centers[0])):
        nl_surfaces = np.load("data/one_tenth/15_by_15/" + version_type + "/gumbel_transformed_monthly_maxima_nl_surfaces_location_" + str(location_index) + ".npy")
        parameter_estimates[location_index,:] = produce_nl_parameter_estimates_per_multiple_fields(nl_surfaces, increment)
        print(parameter_estimates[location_index,:])
    
    np.save("data/one_tenth/15_by_15/" + version_type + "/gumbel_transformed_monthly_maxima_multiple_nl_parameter_estimates.npy", parameter_estimates)


produce_nl_parameter_estimates_per_multiple_fields_across_locations_with_variables()