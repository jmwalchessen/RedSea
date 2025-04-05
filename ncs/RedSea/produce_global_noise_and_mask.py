import numpy as np



def produce_global_noise_per_timestep(number_of_locations):

    global_noise = np.random.normal(loc = 0, scale = 1,
                                    size = number_of_locations)
    return global_noise

def produce_global_noise_across_timesteps():

    number_of_locations = 4379
    N = 1000
    gns = np.zeros((N,number_of_locations))
    for t in range(N):
        gns[t,:] = produce_global_noise_per_timestep(number_of_locations)
    np.save("data/global_noise.npy", gns)

def produce_global_mask(p):

    number_of_locations = 4379
    global_mask = np.random.binomial(number_of_locations, p)
    np.save(("data/global_mask_" + str(p) + ".npy"), global_mask)


p = .05
produce_global_mask(p)