import numpy as np

betas = np.linspace(start = .0001, stop = .02, num = 1000)
alphaT = np.prod(1-betas)
#sigma^2 at time T = 1-alphaT
#sqrt(alphaT) = mean at T
print(1-alphaT)
print(np.sqrt(alphaT))