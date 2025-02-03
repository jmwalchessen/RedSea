import numpy as np
import pyreadr
import matplotlib.pyplot as plt
import datetime

#ordered dictionary with keys (data, loc, time, year, month, day), time recorded only up to day,month, year
#data is date x location
#longitudes = loc[:,0] (233 unique values 32.38 43.97)
#latitudes = loc[:,1] (359 unique values 12.02 29.92)
def load_RSdata():
    RSdata = pyreadr.read_r("DATA.Rdata")
    return RSdata

def return_unique_longitudes_and_latitudes():
    loc = (RSdata["loc"]).to_numpy()
    unique_longitudes = np.unique(loc[:,0])
    #longitudes (32 to 43) east-west
    unique_latitudes = np.unique(loc[:,1])
    return unique_longitudes, unique_latitudes

def return_longitudes_and_latitudes():
    loc = (RSdata["loc"]).to_numpy()
    longitudes = loc[:,0]
    #longitudes (32 to 43) east-west
    latitudes = loc[:,1]
    return longitudes, latitudes

#ordered dictionary with keys (BS, X, radius, est.par.mean, est.mean, residuals1, est.par.sd, est.sd, residuals2)
def load_detrendedRSdata():
    detrended_RSdata = pyreadr.read_r("Trends_fits.RData")
    return detrended_RSdata

RSdata = load_RSdata()
detrended_RSdata = load_detrendedRSdata()
unique_longitudes, unique_latitudes = return_unique_longitudes_and_latitudes()
longitudes, latitudes = return_longitudes_and_latitudes()

def visualize_spatial_locations():

    loc = (RSdata["loc"]).to_numpy()
    longitudes = loc[:,0]
    #longitudes (32 to 43) east-west
    latitudes = loc[:,1]
    fig, ax = plt.subplots()
    plt.scatter(longitudes, latitudes, marker = 1)
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.savefig("RedSeaMap.png")


def convert_time():
    days = (RSdata["day"]).to_numpy()
    months = (RSdata["month"]).to_numpy()
    years = (RSdata["year"]).to_numpy()
    dates = []
    for i, current_year in enumerate(years):
        current_month = months[i]
        current_day = days[i]
        dates.append(datetime.date(int(current_year[0]), int(current_month[0]), int(current_day[0])))
    return dates

def visualize_temperature(date, i, figname):
    loc = (RSdata["loc"]).to_numpy()
    longitudes = loc[:,0]
    #longitudes (32 to 43) east-west
    latitudes = loc[:,1]
    data = (RSdata["data"]).to_numpy()
    temperatures = data[i,:]

    fig, ax = plt.subplots()
    im = ax.scatter(x = longitudes, y = latitudes, c = temperatures, vmin = 15, vmax = 35)
    plt.colorbar(im)
    ax.set_title(("Temperature " + str(date)))
    plt.savefig(figname)
    plt.clf()

def visualize_temperatures(index_list, figname):

    for index in index_list:
        current_figname = (figname + str(dates[index]) + ".png")
        visualize_temperature(dates[index], index, current_figname)

def visualize_detrended_temperature(date, i, figname):

    loc = (RSdata["loc"]).to_numpy()
    longitudes = loc[:,0]
    #longitudes (32 to 43) east-west
    latitudes = loc[:,1]
    residuals = (detrended_RSdata["residuals1"]).to_numpy()

    fig, ax = plt.subplots()
    im = ax.scatter(x = longitudes, y = latitudes, c = residuals[i,:], vmin = -3, vmax = 3)
    plt.colorbar(im)
    ax.set_title(("Detrended Temperature " + str(date)))
    plt.savefig(figname)
    plt.clf()

def visualize_detrended_temperatures(index_list, figname):

    for index in index_list:
        current_figname = (figname + str(dates[index]) + ".png")
        visualize_detrended_temperature(dates[index], index, current_figname)


def return_indices_spatial_locations(longitudes_list, latitudes_list):

    preprocessed_indices = [np.argwhere((longitudes == longitudes_list[i]) & (latitudes == latitudes_list[i])) for i in len(longitudes_list)]
    print(preprocessed_indices)

def visualize_temperature_block(block_longitudes, block_latitudes):

    pass
    

dates = convert_time()
longitude_list = [35.03,35.08,35.12,35.17]
latitude_list = [15.02,15.07,15.12,15.18]
return_indices_spatial_locations(longitude_list, latitude_list)
