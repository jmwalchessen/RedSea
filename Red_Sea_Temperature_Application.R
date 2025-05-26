##################
### LIBRAIRIES ###
##################


library(parallel)
library(fields)
library(mgcv)


###########################################
### SET WORKING DIRECTORY AND LOAD DATA ###
###########################################


rm(list=ls())
wd <- "~/Dropbox/RedSea_data_for_Julia/"
setwd(wd)


load("DATA.Rdata") ## Loads the original dataset


x <- unique(loc[,1]) ## Longitudes
y <- unique(loc[,2]) ## Latitudes


nx <- length(x) ## number of longitude points
ny <- length(y) ## number of latitude points


n.times <- nrow(data) ## number of time points
n.sites <- ncol(data) ## number of spatial sites
n.years <- length(unique(year)) ## number of years




#######################
### MARGINAL TRENDS ###
#######################


BS <- cSplineDes(c(1:365),knots=quantile(c(1:365),c(0:12)/12),ord=4) ## basis of 12 cyclic cubic splines (one per month) for capturing seasonality


par(mfrow=c(3,4))
for(i in 1:ncol(BS)){
  plot(c(1:365),BS[,i],type="l")
}


## to see the chosen knots: attr(BS,"knots")


## Creation of the design matrix (intercept,linear time, 12 cyclic splines)
X <- cbind(1,c(1:n.times)/(365*100))
for(i in 1:ncol(BS)){
  X <- cbind(X,rep(BS[,i],n.years))
}


n.par <- ncol(X) ## number of covariates / regression parameters


## Creation of R objects that contain the resulting fits 
est.par.mean <- matrix(nrow=n.par,ncol=n.sites)
est.mean <- matrix(nrow=n.times,ncol=n.sites)
residuals1 <- matrix(nrow=n.times,ncol=n.sites)
est.par.sd <- matrix(nrow=2,ncol=n.sites)
est.sd <- matrix(nrow=n.times,ncol=n.sites)
residuals2 <- matrix(nrow=n.times,ncol=n.sites)


radius <- 30 ##in km (defines the local neighborhoods for estimating trends)


FUN <- function(j){
  # print(j)
  ind.j <- which(rdist.earth(x1=matrix(loc[j,],ncol=2),x2=loc,miles=FALSE)<=radius)
  data.j <- as.vector(data[,ind.j])
  X.j <- X
  for(i in 1:(length(ind.j)-1)){
    X.j <- rbind(X.j,X)
  }
  X.j.mean <- as.matrix(X.j) #for modeling the mean, we use the intercept, time trend, and 12 cyclic splines for seasonality
  X.j.sd <- as.matrix(X.j[,1:2]) #for modeling the standard deviation, we only use the intercept and time trend
  
  ## Linear model for estimating the mean structure
  fit.mean.j <- lm(data.j~X.j.mean-1)
  res1.est.par.mean <- fit.mean.j$coefficients
  est.mean.j <- fit.mean.j$fitted.values
  residuals1.j <- data.j-est.mean.j
  res2.est.mean <- est.mean.j[nrow(X)*(which(ind.j==j)-1) + c(1:nrow(X))]
  res3.residuals1 <- data[,j]-res2.est.mean
  
  ## negative log-likelihood for estimating the standard deviation
  nllk.j <- function(param,residuals1.j,X.j.sd){
    sds <- exp(X.j.sd%*%param)
    return(sum(log(sds)+0.5*(residuals1.j/sds)^2))
  }
  init <- c(sd(res3.residuals1),0)
  fit.sd.j <- optim(par=init,fn=nllk.j,residuals1.j=residuals1.j,X.j.sd=X.j.sd,method="Nelder-Mead",control=list(maxit=10000),hessian=FALSE)
  
  res4.est.par.sd <- fit.sd.j$par
  est.sd.j <- exp(X.j.sd%*%res4.est.par.sd)
  res5.est.sd <- exp(X[,1:2]%*%res4.est.par.sd)
  residuals2.j <- residuals1.j/est.sd.j
  res6.residuals2 <- res3.residuals1/res5.est.sd
  
  return(list(res1.est.par.mean,res2.est.mean,res3.residuals1,res4.est.par.sd,res5.est.sd,res6.residuals2))
  
  ## Plot estimated trend every 100 locations
  if(j%%100==1){
    par(mfrow=c(1,2))
    plot(time,data[,j],type="l",xlab="Time",ylab="Temperature [ºC]",main=paste("Mean at the ",j,"-th location",sep=""))
    lines(time,est.mean[,j],col="red")
    plot(time,est.sd[,j],type="l",,xlab="Time",ylab="SD of Temperature [ºC]",main=paste("SD at the ",j,"-th location",sep=""))
  }
}


## WARNING: Running this function will take time!!!
res <- mclapply(c(1:n.sites),FUN=FUN,mc.cores=20)
for(j in 1:n.sites){
  est.par.mean[,j] <- res[[j]][[1]]
  est.mean[,j] <- res[[j]][[2]]
  residuals1[,j] <- res[[j]][[3]]
  est.par.sd[,j] <- res[[j]][[4]]
  est.sd[,j] <- res[[j]][[5]]
  residuals2[,j] <- res[[j]][[6]]
}


save(list=c("BS","X","radius","est.par.mean","est.mean","residuals1","est.par.sd","est.sd","residuals2"),file="Trends_fits.RData")
load(file="Trends_fits.RData")
