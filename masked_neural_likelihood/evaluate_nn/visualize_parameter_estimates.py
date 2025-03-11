import numpy as np
import matplotlib.pyplot as plt

def visualize_parameters_per_location(parameter_estimates, figname):

    number_of_reps = parameter_estimates.shape[0]
    jittered_parameter_estimates = parameter_estimates + np.random.normal(0, .02, (number_of_reps, 2))
    fig, ax = plt.subplots()
    ax.scatter(jittered_parameter_estimates[:,1], jittered_parameter_estimates[:,0],
            s = 1.5, marker = 'o', c = 'lime')
    ax.set_xlim(0,2)
    ax.set_ylim(0,2)
    ax.set_xlabel("smooth")
    ax.set_ylabel("range")
    plt.savefig(figname)
    plt.clf()

def visualize_parameters_across_locations():

    model_version = "model10"
    all_parameter_estimates = np.load("data/one_tenth/15_by_15/" + model_version + "/gumbel_transformed_monthly_maxima_nl_parameter_estimates_1_1000.npy")
    total_month = 12
    total_year = 31
    for location_index in range(all_parameter_estimates.shape[0]):
        figname = "visualizations/" + model_version + "/RedSea/parameter_estimates/nl_parameter_estimates_per_location_" + str(location_index) + ".png"
        visualize_parameters_per_location(all_parameter_estimates[location_index,:,:,:].reshape((total_month*total_year,2)), figname)


visualize_parameters_across_locations()