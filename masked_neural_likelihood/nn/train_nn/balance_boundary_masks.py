import numpy as np

def return_masks_by_total_observed(observed_number, n):
    boundary_masks = np.load("data/one_tenth/" + str(n) + "_by_" + str(n) + "/masks/boundary_masks.npy")
    number_of_masks = boundary_masks.shape[0]
    n = boundary_masks.shape[1]
    part1_masks = np.zeros((0,n,n))
    part2_masks = np.zeros((0,n,n))
    for i in range(number_of_masks):
        if(np.sum(boundary_masks[i,:,:]) < observed_number):
            part1_masks = np.concatenate([part1_masks, (boundary_masks[i,:,:]).reshape((1,n,n))], axis = 0)
        else:
            part2_masks = np.concatenate([part2_masks, (boundary_masks[i,:,:]).reshape((1,n,n))], axis = 0)
    return part1_masks,part2_masks

def rebalance_masks(observed_number, total_number, n):

    partmasks = return_masks_by_total_observed(observed_number, n)
    resampled_indices1 = np.random.randint(low = 0, high = partmasks[0].shape[0], size = int(total_number/2))
    resampled_indices2 = np.random.randint(low = 0, high = partmasks[1].shape[0], size = int(total_number/2))
    masks1 = (partmasks[0])[resampled_indices1,:,:]
    masks2 = (partmasks[1])[resampled_indices2,:,:]
    masks = np.concatenate([masks1,masks2], axis = 0)
    return masks


observed_number = 200
total_number = 4000
n = 20
masks = rebalance_masks(observed_number, total_number, n)
np.save("data/one_tenth/20_by_20/masks/rebalanced_boundary_masks_2000_less_than_200_2000_ow.npy", masks)