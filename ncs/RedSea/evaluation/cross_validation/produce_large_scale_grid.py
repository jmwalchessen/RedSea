import torch as torch
import numpy as np
import matplotlib.pyplot as plt
from append_directories import *
import sys
eval_folder = append_directory(2)
sys.path.append(eval_folder)
from process_red_sea_data import *


def produce_near_far_mask(p_near,p_far,n):

    mask = torch.zeros((n,n))
    near_mask = torch.bernoulli(p_near*torch.ones((int(n/2), int(n/2))))
    far_mask = torch.bernoulli(p_far*torch.ones((n,n)))
    mask[int(n/4):int(3*n/4),int(n/4):int(3*n/4)] = near_mask
    mask[0:int(n/4),:] = far_mask[0:int(n/4),:] 
    mask[:,0:int(n/4)] = far_mask[:,0:int(n/4)] 
    mask[int(3*n/4):n,:] = far_mask[int(3*n/4):n,:] 
    mask[:,int(3*n/4):n] = far_mask[:,int(3*n/4):n]
    return mask

def produce_near_far_mask_with_boundary(p_near,p_far,n, boundary_mask):

    near_far_mask = produce_near_far_mask(p_near,p_far,n)
    return torch.logical_and(near_far_mask, boundary_mask)

def return_window_matrices_from_