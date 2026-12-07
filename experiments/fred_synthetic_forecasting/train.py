"""Run the Kalman experiment with reproducible initialization on Windows."""

import torch

from experiments.kalman_ml_forecasting.train import main


if __name__ == '__main__':
    torch.manual_seed(123)
    torch.set_float32_matmul_precision('high')
    main()
