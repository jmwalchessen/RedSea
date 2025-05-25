import matplotlib.pyplot as plt
import numpy as np
import cartopy
from cartopy import crs as ccrs
from cartopy import feature as cfeature
import shapely
from process_red_sea_data import *


one_longs = np.load("ncs/RedSea/data/center_longitudes.npy")
one_lats = np.load("ncs/RedSea/data/center_latitudes.npy")


proj = ccrs.PlateCarree() #let's set the map's projection

fig, ax = plt.subplots(subplot_kw=dict(projection=proj), figsize=(10, 20))#now we need to create a figure with the pre-set projection and a size
#let's limit the coordinates to have only the region of MODIS product

#plt.contourf(lons, lats, data,
             #transform=ccrs.PlateCarree(), cmap = 'summer') #let's add a countor of the data using matplotlib
'''Adding nice cartopy features'''

ax.gridlines(draw_labels=True)#formating the grid


for i in range(len(one_longs)):
    ax.plot(one_longs[i], one_lats[i],  'bo', markersize=1, color = 'red', transform=ccrs.Geodetic())#adding some random marker to the map
ax.set_extent([30,45,10,32], crs=proj)
#ax.add_feature(cartopy.feature.BORDERS)
#ax.add_feature(cfeature.BORDERS, edgecolor='black', linewidth=1) 
plt.show()