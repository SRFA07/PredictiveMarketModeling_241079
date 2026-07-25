# Results summary

Metrics are computed on the chronological hold-out test set (last 20% of each series).


## TCS.NS

- Observations: 2466 (2015-01-01 → 2024-12-30)
- ARIMA order: (3, 1, 2) (AIC 18838.8)
- Hybrid vs ARIMA RMSE: -0.16%

| Model | MAE | RMSE | MAPE (%) | Dir. Acc (%) | R² |
|---|---|---|---|---|---|
| Naive | 30.814 | 43.071 | 0.894 | 0.00 | 0.9888 |
| ARIMA | 31.041 | 43.463 | 0.901 | 50.71 | 0.9886 |
| Hybrid | 31.075 | 43.534 | 0.902 | 50.71 | 0.9885 |

## ^NSEI

- Observations: 2458 (2015-01-02 → 2024-12-30)
- ARIMA order: (3, 1, 3) (AIC 24591.8)
- Hybrid vs ARIMA RMSE: -0.93%

| Model | MAE | RMSE | MAPE (%) | Dir. Acc (%) | R² |
|---|---|---|---|---|---|
| Naive | 117.228 | 167.958 | 0.550 | 0.20 | 0.9958 |
| ARIMA | 117.031 | 167.928 | 0.549 | 48.78 | 0.9958 |
| Hybrid | 118.122 | 169.485 | 0.553 | 50.61 | 0.9957 |
