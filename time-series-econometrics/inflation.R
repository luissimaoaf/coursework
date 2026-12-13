################################################################################
# Breakpoints in the (Augmented) Phillips Curve and several extensions     
# by: Luís Simão Ferreira
# 
# This script uses economic data from the Federal Reserve of Saint Lewis to
# estimate several models relating inflation to unemployment and inflation 
# expectations.
################################################################################

################################################################################
# Importing needed packages
################################################################################

# Data wrangling
library(lubridate)
library(dplyr)

# Linear models
library(lmtest)
library(dynlm)
library(urca)
library(forecast)
library(stats)

# Structural breaks
library(changepoint)
library(strucchange)

################################################################################
# Pre-processing data
################################################################################

# Importing inflation, inflation expectations and unemployment data
# CSV files obtained from the FRED website
cpi = read.csv('data/CORESTICKM159SFRBATL.csv')  # Consumer Price Index
mcpi = read.csv('data/MEDCPIM158SFRBCLE.csv')    # Median CPI
expect = read.csv('data/MICH.csv')               # 1 year inflation expectations
unemp = read.csv('data/UNRATE.csv')              # short term unemployment rate
nrou = read.csv('data/NROU.csv')                 # natural unemployment rate
fedfr = read.csv('data/DFF.csv')                 # federal funds rate

# Checking data structure
head(cpi)
head(mcpi)
head(expect)
head(unemp)
head(nrou)
head(fedfr)

# Descriptive statistics
summary(cpi)
summary(mcpi)
summary(expect)
summary(unemp)
summary(nrou)

# Correctly identifying the date column/index
cpi$DATE <- as.Date(cpi$DATE, "%Y-%m-%d")
mcpi$DATE <- as.Date(mcpi$DATE, "%Y-%m-%d")
expect$DATE <- as.Date(expect$DATE, "%Y-%m-%d")
unemp$DATE <- as.Date(unemp$DATE, "%Y-%m-%d")
nrou$DATE <- as.Date(nrou$DATE, "%Y-%m-%d")
fedfr$DATE <- as.Date(fedfr$DATE, "%Y-%m-%d")

# Converting daily Federal Funds Rate data to monthly averages
fedfr$DATE <- floor_date(fedfr$DATE, "month")
fedfr <- fedfr %>%
  group_by(DATE) %>%
  dplyr::summarize(DFF=mean(DFF)) %>%
  as.data.frame()

# Converting quarterly Natural Rate of Unemployment data to monthly by
# cubic spline interpolation
DATEM <- seq(nrou$DATE[1], tail(nrou$DATE, 1), by='1 month')
nroum <- data.frame(DATE=DATEM, 
                    Interp.Value=spline(nrou, method="natural", xout=DATEM))
nroum <- nroum[, c(1,3)]

# Renaming some columns
colnames(cpi)[2] = 'CPI'
colnames(mcpi)[2] = 'MCPI'
colnames(expect)[2] = 'EXPECT'
colnames(nroum)[2] = 'NROU'

# Using data from the period between January 1983 and February 2020

cpi <- cpi %>% filter(cpi$DATE >= "1983-01-01" & cpi$DATE <= "2020-02-01")

mcpi <- mcpi %>% filter(mcpi$DATE >= "1983-01-01" & mcpi$DATE <= "2020-02-01")

expect <- expect %>% filter(expect$DATE >= "1983-01-01" & 
                            expect$DATE <= "2020-02-01")

unemp <- unemp %>% filter(unemp$DATE >= "1983-01-01" & 
                          unemp$DATE <= "2020-02-01")

nroum <- nroum %>% filter(nroum$DATE >= "1983-01-01" & 
                            nroum$DATE <= "2020-02-01")

fedfr <- fedfr %>% filter(fedfr$DATE >= "1983-01-01" & 
                          fedfr$DATE <= "2020-02-01")

# Converting to time series data format
cpi_ts <- ts(cpi$CPI, start = c(1983,1), frequency = 12)

mcpi_ts <- ts(mcpi$MCPI, start = c(1983, 1), frequency = 12)

expect_ts <- ts(expect$EXPECT, start = c(1983,1), frequency = 12)

unemp_ts <- ts(unemp$UNRATE, start = c(1983,1), frequency = 12)

nrou_ts <- ts(nroum$NROU, start = c(1983,1), frequency = 12)

fedfr_ts <- ts(fedfr$DFF, start = c(1983,1), frequency = 12)

# Unemployment gap
ungap_ts <- unemp_ts - nrou_ts

# Lags for later use
mcpi.l <- stats::lag(mcpi_ts,-1)
mcpi.l <- window(mcpi.l, start=c(1983,2), end=c(2020,2))
mcpi.a <- window(mcpi_ts, start=c(1983,2))
expect.a <- window(expect_ts, start=c(1983,2))
ungap.a <- window(ungap_ts, start=c(1983,2))

################################################################################
# Unit root tests
################################################################################

summary(ur.df(y=cpi_ts, lags=14, type="none", selectlags="BIC"))
summary(ur.df(y=cpi_ts, lags=14, type="drift", selectlags="BIC"))
summary(ur.df(y=cpi_ts, lags=14, type="trend", selectlags="BIC"))

summary(ur.pp(cpi_ts, type="Z-tau", model="constant", lags="short"))
summary(ur.pp(cpi_ts, type="Z-tau", model="constant", lags="long"))
summary(ur.pp(cpi_ts, type="Z-tau", model="trend", lags="short"))
summary(ur.pp(cpi_ts, type="Z-tau", model="trend", lags="long"))

summary(ur.kpss(cpi_ts, type="mu", lags="short"))
summary(ur.kpss(cpi_ts, type="mu", lags="long"))
summary(ur.kpss(cpi_ts, type="tau", lags="short"))
summary(ur.kpss(cpi_ts, type="tau", lags="long"))

# Since CPI is non-stationary, we take differences
dcpi_ts <- diff(cpi_ts)

summary(ur.df(y=dcpi_ts, lags=14, type="none", selectlags="BIC"))
summary(ur.df(y=dcpi_ts, lags=14, type="drift", selectlags="BIC"))
summary(ur.df(y=dcpi_ts, lags=14, type="trend", selectlags="BIC"))

summary(ur.pp(dcpi_ts, type="Z-tau", model="constant", lags="short"))
summary(ur.pp(dcpi_ts, type="Z-tau", model="constant", lags="long"))
summary(ur.pp(dcpi_ts, type="Z-tau", model="trend", lags="short"))
summary(ur.pp(dcpi_ts, type="Z-tau", model="trend", lags="long"))

summary(ur.kpss(dcpi_ts, type="mu", lags="short"))
summary(ur.kpss(dcpi_ts, type="mu", lags="long"))
summary(ur.kpss(dcpi_ts, type="tau", lags="short"))
summary(ur.kpss(dcpi_ts, type="tau", lags="long"))

# Median CPI appears to be stationary
summary(ur.df(y=mcpi_ts, lags=14, type="none", selectlags="BIC"))
summary(ur.df(y=mcpi_ts, lags=14, type="drift", selectlags="BIC"))
summary(ur.df(y=mcpi_ts, lags=14, type="trend", selectlags="BIC"))

summary(ur.pp(mcpi_ts, type="Z-tau", model="constant", lags="short"))
summary(ur.pp(mcpi_ts, type="Z-tau", model="constant", lags="long"))
summary(ur.pp(mcpi_ts, type="Z-tau", model="trend", lags="short"))
summary(ur.pp(mcpi_ts, type="Z-tau", model="trend", lags="long"))

summary(ur.kpss(mcpi_ts, type="mu", lags="short"))
summary(ur.kpss(mcpi_ts, type="mu", lags="long"))
summary(ur.kpss(mcpi_ts, type="tau", lags="short"))
summary(ur.kpss(mcpi_ts, type="tau", lags="long"))

# Inflation expectations appear to be stationary
summary(ur.df(y=expect_ts, lags=14, type="none", selectlags="BIC"))
summary(ur.df(y=expect_ts, lags=14, type="drift", selectlags="BIC"))
summary(ur.df(y=expect_ts, lags=14, type="trend", selectlags="BIC"))

summary(ur.pp(expect_ts, type="Z-tau", model="constant", lags="short"))
summary(ur.pp(expect_ts, type="Z-tau", model="constant", lags="long"))
summary(ur.pp(expect_ts, type="Z-tau", model="trend", lags="short"))
summary(ur.pp(expect_ts, type="Z-tau", model="trend", lags="long"))

summary(ur.kpss(expect_ts, type="mu", lags="short"))
summary(ur.kpss(expect_ts, type="mu", lags="long"))
summary(ur.kpss(expect_ts, type="tau", lags="short"))
summary(ur.kpss(expect_ts, type="tau", lags="long"))

# Unemployment rate
summary(ur.df(y=unemp_ts, lags=14, type="none", selectlags="BIC"))
summary(ur.df(y=unemp_ts, lags=14, type="drift", selectlags="BIC"))
summary(ur.df(y=unemp_ts, lags=14, type="trend", selectlags="BIC"))

summary(ur.pp(unemp_ts, type="Z-tau", model="constant", lags="short"))
summary(ur.pp(unemp_ts, type="Z-tau", model="constant", lags="long"))
summary(ur.pp(unemp_ts, type="Z-tau", model="trend", lags="short"))
summary(ur.pp(unemp_ts, type="Z-tau", model="trend", lags="long"))

summary(ur.kpss(unemp_ts, type="mu", lags="short"))
summary(ur.kpss(unemp_ts, type="mu", lags="long"))
summary(ur.kpss(unemp_ts, type="tau", lags="short"))
summary(ur.kpss(unemp_ts, type="tau", lags="long"))

# Natural rate of unemployment
summary(ur.df(y=nrou_ts, lags=14, type="none", selectlags="BIC"))
summary(ur.df(y=nrou_ts, lags=14, type="drift", selectlags="BIC"))
summary(ur.df(y=nrou_ts, lags=14, type="trend", selectlags="BIC"))

summary(ur.pp(nrou_ts, type="Z-tau", model="constant", lags="short"))
summary(ur.pp(nrou_ts, type="Z-tau", model="constant", lags="long"))
summary(ur.pp(nrou_ts, type="Z-tau", model="trend", lags="short"))
summary(ur.pp(nrou_ts, type="Z-tau", model="trend", lags="long"))

summary(ur.kpss(nrou_ts, type="mu", lags="short"))
summary(ur.kpss(nrou_ts, type="mu", lags="long"))
summary(ur.kpss(nrou_ts, type="tau", lags="short"))
summary(ur.kpss(nrou_ts, type="tau", lags="long"))

# Unemployment gap
summary(ur.df(y=ungap_ts, lags=14, type="none", selectlags="BIC"))
summary(ur.df(y=ungap_ts, lags=14, type="drift", selectlags="BIC"))
summary(ur.df(y=ungap_ts, lags=14, type="trend", selectlags="BIC"))

summary(ur.pp(ungap_ts, type="Z-tau", model="constant", lags="short"))
summary(ur.pp(ungap_ts, type="Z-tau", model="constant", lags="long"))
summary(ur.pp(ungap_ts, type="Z-tau", model="trend", lags="short"))
summary(ur.pp(ungap_ts, type="Z-tau", model="trend", lags="long"))

summary(ur.kpss(ungap_ts, type="mu", lags="short"))
summary(ur.kpss(ungap_ts, type="mu", lags="long"))
summary(ur.kpss(ungap_ts, type="tau", lags="short"))
summary(ur.kpss(ungap_ts, type="tau", lags="long"))

################################################################################
# Model selection
################################################################################

# Original Phillips Curve
phc1 <- lm(cpi_ts ~ unemp_ts)
summary(phc1)

phc2 <- lm(mcpi_ts ~ unemp_ts)
summary(phc2)

# Phillips Curve with unemployment gap
phc_gap1 <- lm(cpi_ts ~ ungap_ts)
summary(phc_gap1)

phc_gap2 <- lm(mcpi_ts ~ ungap_ts)
summary(phc_gap2)

# Expectations augmented Phillips Curve
augphc_cons <- lm(cpi_ts ~ expect_ts + unemp_ts)
summary(augphc_cons)

augphc1 <- lm(cpi_ts ~ expect_ts + unemp_ts + 0)
summary(augphc1)

augphc2 <- lm(mcpi_ts ~ expect_ts + unemp_ts + 0)
summary(augphc2)

# Adaptive expectations
# Very weak fits
adaptphc_cons <- dynlm(dcpi_ts ~ unemp_ts)
summary(adaptphc_cons)

adaptphc <- dynlm(dcpi_ts ~ unemp_ts + 0)
summary(adaptphc)

# Expectations augmented Phillips Curve with unemployment gap
# We favor the model without a constant term, as it was expected
# Median CPI once again performs better as an inflation proxy
augphc_gapcons <- lm(cpi_ts ~ expect_ts + ungap_ts)
summary(augphc_gapcons)

augphc_gap1 <- lm(cpi_ts ~ expect_ts + ungap_ts + 0)
summary(augphc_gap1)

augphc_gap2 <- lm(mcpi_ts ~ expect_ts + ungap_ts + 0)
summary(augphc_gap2)

# Adaptive expectations with unemployment gap
# Very weak regressions
adaptphc_gapcons <- dynlm(dcpi_ts ~ ungap_ts)
summary(adaptphc_gapcons)

adaptphc_gap <- dynlm(dcpi_ts ~ ungap_ts + 0)
summary(adaptphc_gap)

# New Keynesian Phillips Curve
# Since CPI is non-stationary, we need to use MCPI
nk_phc1 <- dynlm(cpi_ts ~ L(cpi_ts, 1) + expect_ts + ungap_ts)
summary(nk_phc1)

nk_phc2 <- dynlm(cpi_ts ~ 0 + L(cpi_ts, 1) + expect_ts + ungap_ts)
summary(nk_phc2)

nk_phc3 <- dynlm(mcpi_ts ~ L(mcpi_ts, 1) + expect_ts + ungap_ts)
summary(nk_phc3)

nk_phc4 <- dynlm(mcpi_ts ~ 0 + L(mcpi_ts, 1) + expect_ts + ungap_ts)
summary(nk_phc4)

################################################################################
# Diagnostic tests for selected models
################################################################################

# Original Phillips curve
phillips_curve <- phc2
summary(phillips_curve)

# Unemployment gap Phillips Curve
phillips_curve_ungap <- phc_gap2
summary(phillips_curve_ungap)

# Augmented Phillips Curve
aug_phillips_curve <- augphc_gap2
summary(aug_phillips_curve)

# New Keynesian Phillips Curve
nk_phillips_curve <- nk_phc4
summary(nk_phillips_curve)

# BP tests for heteroskedasticity
bptest(phillips_curve)
bptest(phillips_curve_ungap)
bptest(aug_phillips_curve)
bptest(nk_phillips_curve)

# Heteroskedasticity-robust t tests
coeftest(phillips_curve, vcov = vcovHC(phillips_curve))
coeftest(phillips_curve_ungap, vcov = vcovHC(phillips_curve_ungap))
coeftest(aug_phillips_curve, vcov = vcovHC(aug_phillips_curve))
coeftest(nk_phillips_curve, vcov = vcovHC(nk_phillips_curve))

# Autocorrelation tests
dwtest(phillips_curve)
bgtest(phillips_curve, 4)
Box.test(phillips_curve$residuals, lag=30, type = "Ljung-Box", fitdf=3)

dwtest(phillips_curve_ungap)
bgtest(phillips_curve_ungap, 4)
Box.test(phillips_curve_ungap$residuals, lag=30, type = "Ljung-Box", fitdf=3)

dwtest(aug_phillips_curve)
bgtest(aug_phillips_curve, 4)
Box.test(aug_phillips_curve$residuals, lag=30, type = "Ljung-Box", fitdf=3)

dwtest(nk_phillips_curve)
bgtest(nk_phillips_curve, 4)
Box.test(nk_phillips_curve$residuals, lag=30, type = "Ljung-Box", fitdf=3)

# Residual plots
par(mfrow = c(2, 2))
plot(phillips_curve)
plot(phillips_curve_ungap)
plot(aug_phillips_curve)
plot(nk_phillips_curve)

tsdisplay(phillips_curve$residuals)
tsdisplay(phillips_curve_ungap$residuals)
tsdisplay(aug_phillips_curve$residuals)
tsdisplay(nk_phillips_curve$residuals)

################################################################################
# Finding breakpoints
################################################################################

# F statistic tests
phc_fs <- Fstats(mcpi_ts ~ unemp_ts)
summary(phc_fs)
plot(phc_fs); lines(breakpoints(phc_fs))

phcg_fs <- Fstats(mcpi_ts ~ ungap_ts)
summary(phcg_fs)
plot(phcg_fs); lines(breakpoints(phcg_fs));

aphc_fs <- Fstats(mcpi_ts ~ 0 + expect_ts + ungap_ts)
summary(aphc_fs) 
plot(aphc_fs); lines(breakpoints(aphc_fs))

nkphc_fs <- Fstats(mcpi.a ~ 0 + mcpi.l + expect.a + ungap.a)
summary(nkphc_fs)
plot(nkphc_fs); lines(breakpoints(nkphc_fs))

# Significance tests
sctest(phc_fs, type = "aveF"); sctest(phc_fs, type = "supF")
sctest(phcg_fs, type = "aveF"); sctest(phcg_fs, type = "supF")
sctest(aphc_fs, type = "aveF"); sctest(aphc_fs, type = "supF")
sctest(nkphc_fs, type = "aveF"); sctest(nkphc_fs, type = "supF")

# Empirical Fluctuation Processes
phc_cusum <- efp(mcpi_ts ~ unemp_ts, type = "OLS-CUSUM")
plot(phc_cusum)

phcg_cusum <- efp(mcpi_ts ~ ungap_ts, type = "OLS-CUSUM")
plot(phcg_cusum)

aphc_cusum <- efp(mcpi_ts ~ expect_ts + ungap_ts, type = "OLS-CUSUM")
plot(aphc_cusum)

nkphc_cusum <- efp(mcpi.a ~ 0 + mcpi.l + expect.a + ungap.a, 
                   type = "OLS-CUSUM")
plot(nkphc_cusum)

# Bay-Perron (2003) tests
phc_bp <- breakpoints(mcpi_ts ~ unemp_ts, breaks = 5)
summary(phc_bp); plot(phc_bp, breaks = 5)

phcg_bp <- breakpoints(mcpi_ts ~ ungap_ts, breaks = 5)
summary(phcg_bp); plot(phcg_bp, breaks = 5)

aphc_bp <- breakpoints(mcpi_ts ~ 0 + expect_ts + ungap_ts, breaks = 5)
summary(aphc_bp); plot(aphc_bp, breaks = 5)

nkphc_bp <- breakpoints(mcpi.a ~ 0 + mcpi.l 
                        + expect.a + ungap.a, breaks = 5)
summary(nkphc_bp); plot(nkphc_bp, breaks = 5)

# Chow tests
sctest(mcpi_ts ~ unemp_ts, type = "Chow", point = 105)
sctest(mcpi_ts ~ unemp_ts, type = "Chow", point = 203)
sctest(mcpi_ts ~ unemp_ts, type = "Chow", point = 336)

sctest(mcpi_ts ~ ungap_ts, type = "Chow", point = 105)
sctest(mcpi_ts ~ ungap_ts, type = "Chow", point = 204)
sctest(mcpi_ts ~ ungap_ts, type = "Chow", point = 336)

sctest(mcpi_ts ~ 0 + expect_ts + ungap_ts, type = "Chow", point = 92)
sctest(mcpi_ts ~ 0 + expect_ts + ungap_ts, type = "Chow", point = 204)

sctest(mcpi.a ~ 0 + mcpi.l + expect.a + ungap.a, type = "Chow", point = 91)
sctest(mcpi.a ~ 0 + mcpi.l + expect.a + ungap.a, type = "Chow", point = 172)

################################################################################
# Separated models
################################################################################

phc1 <- dynlm(mcpi_ts ~ unemp_ts, end = "1991-09-01")
phc2 <- dynlm(mcpi_ts ~ unemp_ts, start = "1991-09-01", end = "1999-11-01")
phc3 <- dynlm(mcpi_ts ~ unemp_ts, start = "1999-11-01", end = "2010-12-01")
phc4 <- dynlm(mcpi_ts ~ unemp_ts, start = "2010-12-01")
summary(phc1)
summary(phc2)
summary(phc3)
summary(phc4)

phcg1 <- dynlm(mcpi_ts ~ ungap_ts, end = "1991-09-01")
phcg2 <- dynlm(mcpi_ts ~ ungap_ts, start = "1991-09-01", end = "1999-12-01")
phcg3 <- dynlm(mcpi_ts ~ ungap_ts, start = "1999-12-01", end = "2010-12-01")
phcg4 <- dynlm(mcpi_ts ~ ungap_ts, start = "2010-12-01")
summary(phcg1)
summary(phcg2)
summary(phcg3)
summary(phcg4)

aphc1 <- dynlm(mcpi_ts ~ expect_ts + ungap_ts + 0, end = "1990-08-01")
aphc2 <- dynlm(mcpi_ts ~ expect_ts + ungap_ts + 0, start = "1990-08-01", 
               end = "2002-12-01")
aphc3 <- dynlm(mcpi_ts ~ expect_ts + ungap_ts + 0, start = "2002-12-01")
summary(aphc1)
summary(aphc2)
summary(aphc3)

nkphc1 <- dynlm(mcpi_ts ~ L(mcpi_ts, 1) + expect_ts + ungap_ts + 0, 
                end = "1990-08-01")
nkphc2 <- dynlm(mcpi_ts ~ L(mcpi_ts, 1) + expect_ts + ungap_ts + 0, 
                start = "1990-08-01", end = "1997-05-01")
nkphc3 <- dynlm(mcpi_ts ~ L(mcpi_ts, 1) + expect_ts + ungap_ts + 0, 
                start = "1997-05-01")
summary(nkphc1)
summary(nkphc2)
summary(nkphc3)
tsdisplay(nkphc3$residuals)
