# Implementation notes

- ESMD: adjacent-extrema midpoint interpolation, two interleaved curves, sifting-number search, residual stopping and component reconstruction.
- PACF: training-period Yule–Walker estimates; monthly lags 1–20 and ten-day lags 1–60.
- Forecasting: BP, RF, ELM and LSTM; separate component forecasts are summed within each learner. Model settings are in `config/default.json`.
- Entropy fusion: normalized training predictions and fixed entropy weights.
- EnKF: training-NSE reference selection, three scalar forecast members, identity observation operator, reference residual variance, Gaussian perturbations and updated ensemble mean.
- Evaluation: NSE, RMSE, MAE, MAPE and squared Pearson correlation. Training ends in 2012; testing covers 2013–2022.

This package is a reimplementation. Configuration values are implementation defaults, not established original experimental settings. Numerical reproduction of the reported study results has not been established. ESMD uses full-record decomposition before splitting, so the workflow is retrospective and can contain future information; it is not a history-only operational forecasting protocol.
