setwd("C:\\Users\\Komputer\\Desktop\\Univeristy\\Projekty\\SARIMAX")

library(tidyverse)
library(readr)
library(dplyr)
library(tseries)
library(forecast)
library(trend)
library(seastests)
library(Metrics)
library(Hmisc)
library(car)

data <- read_csv2("arimax_data.csv", 
                  col_types = cols(
                    year=col_integer(), 
                    gdp_growth=col_double(), 
                    population_growth=col_double(), 
                    gross_capital_formation=col_double(), 
                    world_gdp_growth=col_double()
                  ))

data

y_ts <- ts(data$gdp_growth, start = 2000, frequency = 1)
y_ts

# Wykres szeregu
plot(y_ts, 
     main="Roczny wzrost PKB Polski", 
     ylab="wzrost PKB (%)", 
     xlab="Rok")

# Diagnostyka szeregu 

## Weryfikacja trendu
print(mk.test(y_ts))     # Mann‑Kendall
print(cs.test(y_ts))     # Cox‑Stuart
print(sens.slope(y_ts))  # nachylenie Sen’a

## Sprawdzenie czy szereg nie jest białym szumem 
print(Box.test(y_ts, lag = 10, type = "Ljung-Box"))

## Badanie stacjonarności 
print(adf.test(y_ts))
print(kpss.test(y_ts))

## Jeśli jest niestacjonarny, różnicujemy i badamy raz jeszcze 
y_d  <- diff(y_ts)
print(adf.test(y_d))
print(kpss.test(y_d))

acf(y_d)
pacf(y_d)      # wizualna podpowiedź rzędu AR/MA

# Zmienne egzogeniczne 
# ramka z trzema kolumnami X
reg <- data %>%
  select(population_growth,
         gross_capital_formation,
         world_gdp_growth)

# test ADF 
adf_p <- sapply(reg, function(z) adf.test(z)$p.value)
print(adf_p)                 # p‑values testu ADF

# Test KPSS
kpss_p <- sapply(reg, function(z) kpss.test(z, null="Level")$p.value)
print(kpss_p)                # p‑values testu KPSS


# Decyzja (na podstawie p‑value):
#   population_growth: różnicujemy
#   gross_capital_formation: różnicujemy 
#   world_gdp_growth: zostawiamy 

df <- data %>%
  arrange(year) %>%
  mutate(
    # jednokrotne różnice
    d_pop  = population_growth - lag(population_growth, 1),
    d_gcf  = gross_capital_formation - lag(gross_capital_formation, 1),
    # lagujemy o jeden rok
    d_pop_l1  = lag(d_pop, 1),
    d_gcf_l1  = lag(d_gcf, 1),
    wgdp_l1   = lag(world_gdp_growth, 1)
  ) %>%
  drop_na(d_pop_l1, d_gcf_l1, wgdp_l1)   # usunięcie pierwszych 2 wierszy z NA

#  podgląd przekształconych zmiennych egzogenicznych
df %>% select(year, d_pop_l1, d_gcf_l1, wgdp_l1) %>% head()

######################################################
#  spójnego wektora y i macierzy X
y <- ts(df$gdp_growth, start = 2002, frequency = 1)
X <- as.matrix(df %>% select(d_pop_l1, d_gcf_l1, wgdp_l1))

# Estymacja ARIMAX

model <- auto.arima(
  y,
  xreg         = X,
  seasonal     = FALSE,   # frequency=1, bo brak sezonowości (dane roczne)
  stepwise     = FALSE,
  approximation= FALSE
)
summary(model)
checkresiduals(model)

# flaga treningu 
train_flag <- df$year < 2024          # od 2002 do 2023

# zbiór treningowy
y_tr <- window(y, end = 2023)
X_tr <- X[train_flag, ]

# dopasowanie na treningu
fit_ho <- auto.arima(y_tr, xreg = X_tr, seasonal = FALSE)

# wartości X dla 2024 (macierz 1×3)
X_2024 <- X[!train_flag, , drop = FALSE]

# prognoza na 2024
fc_2024 <- forecast(fit_ho, h = 1, xreg = X_2024)
print(fc_2024)

# obserwacja rzeczywista 2024
y_obs_2024 <- df$gdp_growth[df$year == 2024]

# metryki
MAE  <- mean(abs(fc_2024$mean - y_obs_2024))
RMSE <- sqrt(mean((fc_2024$mean - y_obs_2024)^2))
c(MAE = MAE, RMSE = RMSE)


# Wykres (in-sample 2000-23 + prognoza 2023-24)

# Przygotowanie pomocniczych obiektów
gdp_hist <- window(y_ts, end = 2023)        # historia 2000‑23
y23      <- tail(gdp_hist, 1)               # ostatnia obserwacja in‑sample
pt       <- as.numeric(fc_2024$mean)        # punktowa prognoza 2024
real     <- y_obs_2024                      # faktyczne 2024

# Większy dolny margines + podniesiona etykieta osi X
par(mar = c(7, 4, 4, 2) + 0.1)
par(mgp = c(3.3, 0.7, 0))

plot(gdp_hist, type = "l",
     xlim = c(2000, 2024.2),
     ylim = range(gdp_hist, pt, real),
     xlab = "Rok", ylab = "% r/r")

lines(c(2023, 2024), c(y23, pt),   col = "blue", lwd = 3)  # prognoza
lines(c(2023, 2024), c(y23, real), col = "red",  lwd = 3)  # faktyczne

par(xpd = NA)  # pozwala rysować poza obszar wykresu
legend(x = 1998.5,
       y = par("usr")[3] - 3,          # trochę pod wykresem
       legend = c("Rzeczywiste 2000-23",
                  "Prognoza 2023-24",
                  "Rzeczywiste 2023-24"),
       col   = c("black", "blue", "red"),
       lty   = 1, lwd = c(1, 3, 3),
       cex   = 0.85, bty = "n")
par(xpd = FALSE) 

# Badamy multikolinearność 
lm_fit <- lm(y ~ d_pop_l1 + d_gcf_l1 + wgdp_l1, data = df)
vif(lm_fit)


# Szacujemy model ARIMA (bez zmiennych egzogenicznych dla porównania) 
fit0 <- auto.arima(y_tr,          # te same dane treningowe
                   seasonal = FALSE)

# punktowa prognoza 2024 z modelu bez X
fc0  <- forecast(fit0, h = 1)     # bez xreg

# błędy
mae0  <- mean(abs(fc0$mean - y_obs_2024))
rmse0 <- sqrt(mean((fc0$mean - y_obs_2024)^2))

## Porównanie
bench <- rbind(
  ARIMA  = c(MAE = mae0,  RMSE = rmse0),
  ARIMAX = c(MAE = MAE,   RMSE = RMSE)   # z poprzedniego modelu
)
print(round(bench, 3))

# Koniec 

