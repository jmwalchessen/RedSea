import numpy as np
import torch


def produce_multi_global_noise_per_timestep(nrep):

    cell_size = .1
    center_longitudes = np.load("data/center_longitudes.npy")
    center_latitudes = np.load('data/center_latitudes.npy')
    max_long = np.max(center_longitudes)+1.5
    max_lat = np.max(center_latitudes)+1.5
    min_long = np.min(center_longitudes)-1.5
    min_lat = np.min(center_latitudes)-1.5
    grid_longitudes = np.arange(min_long, max_long, step = cell_size)
    nlong = grid_longitudes.shape[0]
    grid_latitudes = np.arange(min_lat, max_lat, step = cell_size)
    #np.save("data/grid_longitudes.npy", grid_longitudes)
    #np.save("data/grid_latitudes.npy", grid_latitudes)
    nlat = grid_latitudes.shape[0]
    global_noise = np.random.normal(loc = 0, scale = 1,
                                    size = nrep*nlong*nlat)
    global_noise = global_noise.reshape((nrep,nlat,nlong))
    return global_noise



def produce_multi_global_noise_across_timesteps(nrep):
    print(type(np.load("data/grid_longitudes.npy")))
    nlong = (np.load("data/grid_longitudes.npy")).shape[1]
    nlat = (np.load("data/grid_longitudes.npy")).shape[0]
    N = 1000
    gns = np.zeros((nrep,N,nlat,nlong))
    for t in range(N):
        gns[:,t,:,:] = produce_multi_global_noise_per_timestep(nrep)
    return gns

def produce_global_mask(p):

    number_of_locations = 4379
    global_mask = torch.bernoulli(p*torch.ones((number_of_locations)))
    np.save(("data/global_mask_" + str(p) + ".npy"), global_mask)



def produce_grid():

    cell_size = .1
    center_longitudes = np.load("data/center_longitudes.npy")
    center_latitudes = np.load('data/center_latitudes.npy')
    max_long = np.max(center_longitudes)+1.5
    max_lat = np.max(center_latitudes)+1.5
    min_long = np.min(center_longitudes)-1.5
    min_lat = np.min(center_latitudes)-1.5
    grid_longitudes = np.arange(min_long, max_long, step = cell_size)
    nlong = grid_longitudes.shape[0]
    grid_latitudes = np.arange(min_lat, max_lat, step = cell_size)
    nlat = grid_latitudes.shape[0]
    grid_longlat = np.meshgrid(grid_longitudes,grid_latitudes)
    np.save("data/grid_longitudes.npy", grid_longlat[0])
    np.save("data/grid_latitudes.npy", grid_longlat[1])

