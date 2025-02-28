import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def generate_br

def load_frechet_transformations():
    monthly_maxima = np.load("frechet_data/frechet_transformed_monthly_maxima_one_tenth_15_by_15.npy")
    yearly_maxima = np.load("frechet_data/frechet_transformed_yearly_maxima_one_tenth_15_by_15.npy")
    return monthly_maxima, yearly_maxima

def visualize_log_frechet_transformation(aggregated_data, location, figname):

    if(len(aggregated_data.shape)==3):
        values_per_location = (aggregated_data[location,:,:]).flatten()
    else:
        values_per_location = (aggregated_data[location,:])
    fig, ax = plt.subplots()
    sns.kdeplot(data = np.log(values_per_location), palette = ["green"], ax = ax)
    plt.savefig(figname)
        

monthly_maxima, yearly_maxima = load_frechet_transformations()
irep = 5000
visualize_log_frechet_transformation(monthly_maxima, irep, ("gumbel_location_" + str(irep) + ".png"))