import numpy as np

def mean_analysis_ps():

    params = np.load("data/one_tenth/20_by_20/model2/gumbel_transformed_yearly_maxima_residuals2_multiple_nl_parameter_estimates.npy")
    nparams = params.shape[0]
    regions = np.zeros((nparams))
    for i in range(nparams):
        region = 0
        nlr = params[i,0]
        nls = params[i,1]
        if(nls < .5):
            region = 15
        elif((nls < 1.) & (nls > .5)):
            region = 10
        elif((nls < 1.5) & (nls > 1.)):
            region = 5
        else:
            region = 0
        
        if(nlr < .25):
            region = region + 0
        elif((nlr > .25) & (nlr < .5)):
            region = region + 1
        elif((nlr < 1.) & (nlr > .5)):
            region = region + 2
        elif((nlr < 1.5) & (nlr > 1.)):
            region = region + 3
        else:
            region = region + 4
        regions[i] = region

    region_counts = np.unique(regions, 
                              return_counts = True)
    print(region_counts)




def fixed_smooth_analysis_ps(smooth):

    if(smooth == .5):
        start = 10
        end = 15
    elif(smooth == 1.):
        start = 5
        end = 10
    else:
        start = 0
        end = 5
    params = np.load("data/one_tenth/20_by_20/model2/parameter_estimates/calibrated_nl_ranges_fixed_smooth_" + str(smooth) + ".npy")
    regions = np.zeros((params.shape[0],2))
    regions[:,0] = start*regions[:,0]
    regions[:,1] = end*regions[:,1]
    for i in range(params.shape[0]):
        nlr = np.mean(params[i])
        print(i)
        region = 0
        if(nlr < .25):
            region = region + 0
        elif((nlr > .25) & (nlr < .5)):
            region = region + 1
        elif((nlr < 1.) & (nlr > .5)):
            region = region + 2
        elif((nlr < 1.5) & (nlr > 1.)):
            region = region + 3
        else:
            region = region + 4
        regions[i,:] =regions[i,:] + region

    region_counts = np.unique(regions[:,0], 
                              return_counts = True)
    print(region_counts)
    region_counts = np.unique(regions[:,1], 
                              return_counts = True)
    print(region_counts)
        



mean_analysis_ps()