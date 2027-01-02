## Outcomes

Verdicts are counts of runs; false confidence is a claim that the errors contradict, with Wilson's 95 % interval in per cent.

| family | method | runs | exact | close | wrong | right refusal | needless refusal | not converged | error | skipped | false confidence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chain | `tree` | 120 | 112 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 0/112 [0, 3] |
| chain | `kalman_smoother` | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0/120 [0, 3] |
| chain | `kalman_smoother scan` | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0/120 [0, 3] |
| chain | `smooth_chain` | 120 | 116 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 4/120 [1, 8] |
| chain | `dense` | 120 | 114 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 6/120 [2, 10] |
| chain | `flooding` | 120 | 48 | 0 | 0 | 0 | 0 | 0 | 0 | 72 | 0/48 [0, 7] |
| chain | `local` | 120 | 0 | 0 | 120 | 0 | 0 | 0 | 0 | 0 | 0/120 [0, 3] |
| chain | `RxInfer` | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0/120 [0, 3] |
| singular | `tree` | 180 | 140 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 40/180 [17, 29] |
| singular | `kalman_smoother` | 180 | 169 | 11 | 0 | 0 | 0 | 0 | 0 | 0 | 11/180 [3, 11] |
| singular | `kalman_smoother scan` | 180 | 180 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0/180 [0, 2] |
| singular | `smooth_chain` | 180 | 60 | 63 | 57 | 0 | 0 | 0 | 0 | 0 | 100/180 [48, 63] |
| singular | `dense` | 180 | 67 | 46 | 67 | 0 | 0 | 0 | 0 | 0 | 113/180 [56, 70] |
| clamp | `hard` | 40 | 20 | 0 | 0 | 20 | 0 | 0 | 0 | 0 | 0/40 [0, 9] |
| clamp | `soft` | 40 | 0 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 40/40 [91, 100] |

A run that did not converge is counted under its verdict as well.

## chain

| case | method | ok | mean | sd | logz | sweeps | ms | compile ms | MB allocated |
|---|---|---|---|---|---|---|---|---|---|
| T=10;mask=all | `tree` | 10/10 | 8e-15 [2e-15, 2e-14] | 6e-16 | 4e-15 [0, 5e-15] | 1 | 4.6 [4.2, 5] | – | 2.3 |
| T=10;mask=all | `kalman_smoother` | 10/10 | 4e-15 [1e-15, 6e-15] | 6e-16 | 3e-15 [0, 4e-15] | – | 0.55 [0.53, 0.59] | – | 0.14 |
| T=10;mask=all | `kalman_smoother scan` | 10/10 | 7e-15 [2e-15, 2e-14] | 9e-16 | 4e-15 [2e-15, 4e-15] | – | 0.94 [0.91, 1.1] | – | 0.39 |
| T=10;mask=all | `smooth_chain` | 10/10 | 1e-14 [3e-15, 2e-14] | 6e-16 | 4e-14 [2e-15, 4e-13] | – | 0.16 [0.15, 0.23] | – | 0.071 |
| T=10;mask=all | `dense` | 10/10 | 2e-14 [5e-15, 4e-14] | 1e-15 | 1e-13 [4e-15, 7e-13] | – | 0.054 [0.049, 0.094] | – | 0.034 |
| T=10;mask=all | `flooding` | 10/10 | 8e-15 [2e-15, 2e-14] | 6e-16 | 4e-15 [0, 5e-15] | 25 | 37 [36, 39] | – | 25 |
| T=10;mask=all | `local` | 10/10 | 4 [2.6, 5.6] | 3.2 | – | – | 0.027 [0.025, 0.03] | – | 0.017 |
| T=10;mask=all | `RxInfer` | 10/10 | 5e-13 [1e-13, 1e-12] | 7e-14 | 2e-14 [1e-14, 7e-14] | – | 4.5 [4.3, 4.9] | – | 1.2 |
| T=10;mask=half | `tree` | 10/10 | 6e-15 [2e-15, 1e-14] | 5e-16 [5e-16, 6e-16] | 2e-15 [0, 1e-14] | 1 | 5.2 [4.6, 6.7] | 1e+03 | 25 [22, 43] |
| T=10;mask=half | `kalman_smoother` | 10/10 | 3e-15 [2e-15, 5e-15] | 6e-16 [4e-16, 8e-16] | 0 [0, 3e-15] | – | 0.66 [0.58, 0.69] | – | 0.14 |
| T=10;mask=half | `kalman_smoother scan` | 10/10 | 5e-15 [2e-15, 8e-15] | 7e-16 [5e-16, 9e-16] | 9e-16 [0, 4e-15] | – | 0.94 [0.88, 0.98] | – | 0.39 |
| T=10;mask=half | `smooth_chain` | 10/10 | 1e-14 [4e-15, 4e-14] | 7e-16 [6e-16, 2e-15] | 3e-14 [2e-15, 1e-13] | – | 0.17 [0.16, 0.18] | – | 0.069 [0.068, 0.069] |
| T=10;mask=half | `dense` | 10/10 | 1e-14 [5e-15, 5e-14] | 2e-15 [1e-15, 5e-15] | 8e-14 [1e-14, 8e-13] | – | 0.049 [0.043, 0.052] | – | 0.03 [0.03, 0.031] |
| T=10;mask=half | `flooding` | 10/10 | 6e-15 [2e-15, 1e-14] | 5e-16 [5e-16, 6e-16] | 2e-15 [0, 1e-14] | 24 [22, 25] | 24 [20, 1e+02] | 1.8e+02 | 24 [21, 27] |
| T=10;mask=half | `local` | 10/10 | 8.3 [3, 28] | 13 [7.5, 18] | – | – | 0.023 [0.017, 0.027] | – | 0.012 [0.011, 0.013] |
| T=10;mask=half | `RxInfer` | 10/10 | 4e-13 [1e-13, 1e-12] | 5e-14 [4e-14, 8e-14] | 3e-14 [5e-15, 1e-13] | – | 3.7 [3.4, 4.1] | – | 0.93 [0.67, 1] |
| T=10;mask=gap | `tree` | 10/10 | 6e-15 [2e-15, 2e-14] | 2e-15 | 5e-15 [4e-15, 7e-15] | 1 | 2.9 [2.7, 3] | 6.3e+02 | 1.4 |
| T=10;mask=gap | `kalman_smoother` | 10/10 | 3e-15 [1e-15, 5e-15] | 9e-16 | 9e-16 [9e-16, 2e-15] | – | 0.56 [0.48, 0.58] | – | 0.14 |
| T=10;mask=gap | `kalman_smoother scan` | 10/10 | 4e-15 [2e-15, 6e-15] | 9e-16 | 9e-16 [0, 9e-16] | – | 0.89 [0.85, 0.92] | – | 0.39 |
| T=10;mask=gap | `smooth_chain` | 10/10 | 2e-14 [6e-15, 5e-14] | 2e-15 | 3e-14 [8e-15, 1e-13] | – | 0.16 [0.15, 0.17] | – | 0.067 |
| T=10;mask=gap | `dense` | 10/10 | 2e-14 [6e-15, 4e-14] | 2e-15 | 7e-14 [9e-15, 4e-13] | – | 0.048 [0.044, 0.051] | – | 0.028 |
| T=10;mask=gap | `flooding` | 10/10 | 6e-15 [2e-15, 2e-14] | 2e-15 | 5e-15 [4e-15, 7e-15] | 25 | 14 [13, 14] | 1.6e+02 | 7.4 |
| T=10;mask=gap | `local` | 10/10 | 8.9 [3.6, 18] | 12 | – | – | 0.018 [0.016, 0.02] | – | 9e-03 |
| T=10;mask=gap | `RxInfer` | 10/10 | 2e-13 [4e-14, 4e-13] | 4e-14 | 9e-15 [4e-15, 2e-14] | – | 3.2 [3.1, 3.4] | – | 0.82 |
| T=10;mask=last | `tree` | 10/10 | 8e-15 [2e-15, 2e-14] | 2e-15 | 4e-15 [2e-15, 4e-15] | 1 | 2.7 [2.5, 3] | 9.5e+02 | 1.3 |
| T=10;mask=last | `kalman_smoother` | 10/10 | 3e-15 [2e-15, 5e-15] | 1e-15 | 7e-16 [4e-16, 9e-16] | – | 0.55 [0.5, 0.65] | – | 0.14 |
| T=10;mask=last | `kalman_smoother scan` | 10/10 | 5e-15 [3e-15, 8e-15] | 6e-16 | 7e-16 [4e-16, 9e-16] | – | 0.91 [0.82, 1] | – | 0.39 |
| T=10;mask=last | `smooth_chain` | 10/10 | 2e-14 [6e-15, 5e-14] | 2e-15 | 5e-14 [8e-15, 3e-13] | – | 0.17 [0.16, 0.2] | – | 0.067 |
| T=10;mask=last | `dense` | 10/10 | 1e-14 [3e-15, 3e-14] | 4e-15 | 4e-14 [7e-15, 3e-13] | – | 0.043 [0.04, 0.049] | – | 0.027 |
| T=10;mask=last | `flooding` | 10/10 | 8e-15 [2e-15, 2e-14] | 2e-15 | 4e-15 [2e-15, 4e-15] | 25 | 12 [10, 12] | 2.1e+02 | 5.7 |
| T=10;mask=last | `local` | 10/10 | 8.6 [3.3, 18] | 12 | – | – | 0.018 [0.015, 0.019] | – | 8e-03 |
| T=10;mask=last | `RxInfer` | 10/10 | 2e-13 [6e-14, 5e-13] | 5e-14 | 4e-15 [3e-15, 1e-14] | – | 3.3 [3.1, 3.6] | 11 | 0.8 |
| T=100;mask=all | `tree` | 10/10 | 2e-13 [8e-14, 3e-13] | 5e-16 | 2e-13 [6e-14, 3e-13] | 1 | 41 [27, 46] | 5e+03 | 24 |
| T=100;mask=all | `kalman_smoother` | 10/10 | 5e-14 [3e-14, 1e-13] | 6e-16 | 3e-14 [0, 6e-14] | – | 2.2 [1.6, 2.9] | – | 1.2 |
| T=100;mask=all | `kalman_smoother scan` | 10/10 | 1e-13 [5e-14, 2e-13] | 9e-16 | 1e-13 [3e-14, 1e-13] | – | 2.4 [1.7, 2.6] | – | 2.6 |
| T=100;mask=all | `smooth_chain` | 10/10 | 1e-13 [6e-14, 3e-13] | 4e-16 | 5e-11 [2e-11, 7e-11] | – | 0.45 [0.39, 0.57] | – | 0.58 |
| T=100;mask=all | `dense` | 10/10 | 5e-13 [2e-13, 8e-13] | 1e-15 | 3e-10 [6e-11, 1e-09] | – | 1.1 [0.89, 1.3] | – | 1.2 |
| T=100;mask=all | `flooding` | 2/10 | 7e-12 [6e-12, 7e-12] | 5e-16 | 1e-11 [7e-12, 2e-11] | 154 [153, 155] | 2e+03 [2e+03, 3e+03] | 1e+03 | 1e+03 [1e+03, 2e+03] |
| T=100;mask=all | `local` | 10/10 | 6.9 [5.5, 11] | 4.2 | – | – | 0.16 [0.13, 0.19] | – | 0.17 |
| T=100;mask=all | `RxInfer` | 10/10 | 9e-13 [5e-13, 1e-12] | 7e-14 | 9e-14 [3e-14, 5e-13] | – | 28 [21, 35] | 25 | 12 |
| T=100;mask=half | `tree` | 10/10 | 1e-13 [5e-14, 2e-13] | 6e-16 [6e-16, 1e-15] | 1e-13 [1e-14, 3e-13] | 1 | 29 [25, 31] | 4e+03 | 42 [40, 43] |
| T=100;mask=half | `kalman_smoother` | 10/10 | 4e-14 [2e-14, 9e-14] | 7e-16 [6e-16, 1e-15] | 1e-13 [1e-13, 2e-13] | – | 2.2 [2.1, 2.3] | – | 1.2 |
| T=100;mask=half | `kalman_smoother scan` | 10/10 | 6e-14 [4e-14, 2e-13] | 1e-15 [9e-16, 1e-15] | 6e-14 [1e-14, 1e-13] | – | 2.4 [2.3, 2.5] | – | 2.6 |
| T=100;mask=half | `smooth_chain` | 10/10 | 3e-13 [7e-14, 4e-13] | 1e-15 [7e-16, 2e-15] | 4e-11 [1e-11, 8e-11] | – | 0.53 [0.44, 0.57] | – | 0.56 |
| T=100;mask=half | `dense` | 10/10 | 3e-13 [2e-13, 6e-13] | 3e-15 [2e-15, 4e-15] | 2e-11 [8e-12, 8e-11] | – | 1.3 [1.2, 1.3] | – | 1.2 [1.1, 1.2] |
| T=100;mask=half | `flooding` | 2/10 | 4e-12 [6e-14, 9e-12] | 6e-16 [5e-16, 6e-16] | 4e-12 [1e-14, 7e-12] | 196 [187, 205] | 2e+03 | 9e+02 | 1e+03 [9.4e+02, 1e+03] |
| T=100;mask=half | `local` | 10/10 | 1.6e+02 [69, 4.2e+02] | 2.8e+02 [2.6e+02, 3e+02] | – | – | 0.13 [0.11, 0.16] | – | 0.12 [0.11, 0.12] |
| T=100;mask=half | `RxInfer` | 10/10 | 7e-13 [3e-13, 9e-13] | 5e-14 [4e-14, 7e-14] | 1e-13 [3e-14, 2e-13] | – | 26 [23, 31] | 62 | 9.1 [8.7, 9.4] |
| T=100;mask=gap | `tree` | 10/10 | 1e-13 [5e-14, 2e-13] | 2e-15 | 9e-13 [8e-13, 1e-12] | 1 | 16 [15, 17] | 3e+03 | 7.1 |
| T=100;mask=gap | `kalman_smoother` | 10/10 | 5e-14 [3e-14, 1e-13] | 1e-15 | 2e-14 [7e-15, 6e-14] | – | 2.2 [2.1, 2.5] | – | 1.2 |
| T=100;mask=gap | `kalman_smoother scan` | 10/10 | 7e-14 [4e-14, 2e-13] | 1e-15 | 4e-14 [1e-14, 1e-13] | – | 2.6 [2.5, 2.7] | – | 2.6 |
| T=100;mask=gap | `smooth_chain` | 10/10 | 1e-12 [8e-13, 4e-12] | 2e-13 | 8e-12 [5e-12, 1e-10] | – | 0.52 [0.5, 0.55] | – | 0.55 |
| T=100;mask=gap | `dense` | 10/10 | 3e-12 [2e-12, 7e-12] | 3e-13 | 2e-11 [6e-12, 7e-11] | – | 1.1 [1.1, 1.3] | – | 1.1 |
| T=100;mask=gap | `flooding` | 2/10 | 1e-13 [6e-14, 2e-13] | 2e-15 | 9e-13 [8e-13, 1e-12] | 205 | 9.1e+02 [8.9e+02, 9.3e+02] | 6.9e+02 | 5.1e+02 [5e+02, 5.1e+02] |
| T=100;mask=gap | `local` | 10/10 | 86 [23, 2.4e+02] | 1.6e+02 | – | – | 0.1 [0.081, 0.13] | – | 0.087 |
| T=100;mask=gap | `RxInfer` | 10/10 | 1e-12 [6e-13, 2e-12] | 7e-14 | 2e-12 | – | 23 [21, 25] | – | 7.6 |
| T=100;mask=last | `tree` | 10/10 | 8e-14 [4e-14, 1e-13] | 7e-15 | 7e-12 | 1 | 13 [13, 17] | 3e+03 | 12 |
| T=100;mask=last | `kalman_smoother` | 10/10 | 5e-14 [2e-14, 1e-13] | 1e-15 | 3e-14 [2e-14, 3e-14] | – | 1.5 [1.4, 2.3] | – | 1.2 |
| T=100;mask=last | `kalman_smoother scan` | 10/10 | 4e-14 [2e-14, 7e-14] | 2e-15 | 3e-15 [9e-16, 8e-15] | – | 1.7 [1.7, 2.5] | – | 2.6 |
| T=100;mask=last | `smooth_chain` | 10/10 | 6e-12 [2e-12, 1e-11] | 9e-13 | 5e-12 [9e-13, 1e-11] | – | 0.4 [0.37, 0.42] | – | 0.54 |
| T=100;mask=last | `dense` | 10/10 | 1e-11 [5e-12, 2e-11] | 2e-12 | 1e-10 [1e-11, 3e-10] | – | 0.89 [0.87, 0.91] | – | 1.1 |
| T=100;mask=last | `flooding` | 2/10 | 9e-14 [5e-14, 1e-13] | 7e-15 | 7e-12 | 205 | 5e+02 [4.9e+02, 5.1e+02] | 4.8e+02 | 3.5e+02 [3.5e+02, 3.6e+02] |
| T=100;mask=last | `local` | 10/10 | 67 [11, 1.8e+02] | 1.2e+02 | – | – | 0.052 [0.051, 0.067] | – | 0.069 |
| T=100;mask=last | `RxInfer` | 10/10 | 7e-13 [2e-13, 1e-12] | 3e-13 | 1e-11 | – | 12 [12, 14] | – | 7 |
| T=1000;mask=all | `tree` | 10/10 | 3e-12 [1e-12, 1e-11] | 5e-16 | 5e-11 [4e-11, 7e-11] | 1 | 7.5e+02 [5.3e+02, 7.7e+02] | 8e+04 | 3.6e+02 |
| T=1000;mask=all | `kalman_smoother` | 10/10 | 2e-12 [4e-13, 4e-12] | 6e-16 | 1e-12 [5e-13, 3e-12] | – | 18 [11, 19] | – | 12 |
| T=1000;mask=all | `kalman_smoother scan` | 10/10 | 3e-12 [7e-13, 7e-12] | 9e-16 | 3e-12 [5e-13, 2e-11] | – | 11 [10, 36] | – | 23 |
| T=1000;mask=all | `smooth_chain` | 10/10 | 3e-12 [9e-13, 1e-11] | 4e-16 | 5e-07 [2e-08, 1e-06] | – | 3.3 [2.8, 4] | – | 5.6 |
| T=1000;mask=all | `dense` | 10/10 | 3e-12 [9e-13, 1e-11] | 1e-15 | 4e-07 [2e-08, 3e-06] | – | 3e+02 [2.5e+02, 3.1e+02] | – | 98 |
| T=1000;mask=all | `flooding` | 0/10 | – | – | – | – | – | – | – |
| T=1000;mask=all | `local` | 10/10 | 26 [19, 37] | 15 | – | – | 1.3 [0.84, 1.4] | – | 1.6 |
| T=1000;mask=all | `RxInfer` | 10/10 | 3e-12 [2e-12, 8e-12] | 7e-14 | 3e-12 [5e-13, 1e-11] | – | 4.1e+02 [2.9e+02, 4.4e+02] | – | 1.2e+02 |
| T=1000;mask=half | `tree` | 2/10 | 6e-12 [5e-12, 7e-12] | 7e-16 | 1e-11 [9e-12, 1e-11] | 1 | 4.2e+02 [3.7e+02, 4.7e+02] | 7e+04 | 2.4e+02 [2.3e+02, 2.4e+02] |
| T=1000;mask=half | `kalman_smoother` | 10/10 | 1e-12 [4e-13, 3e-12] | 8e-16 [8e-16, 1e-15] | 1e-11 | – | 18 [12, 20] | – | 12 |
| T=1000;mask=half | `kalman_smoother scan` | 10/10 | 2e-12 [6e-13, 5e-12] | 1e-15 | 6e-12 [7e-13, 2e-11] | – | 34 [10, 40] | – | 23 |
| T=1000;mask=half | `smooth_chain` | 10/10 | 7e-12 [1e-12, 1e-11] | 2e-15 [1e-15, 3e-15] | 2e-07 [8e-09, 6e-07] | – | 3.2 [3, 29] | – | 5.4 |
| T=1000;mask=half | `dense` | 10/10 | 1e-11 [4e-12, 4e-11] | 4e-15 [3e-15, 6e-15] | 3e-08 [5e-09, 6e-07] | – | 2.8e+02 [2.7e+02, 2.9e+02] | – | 98 |
| T=1000;mask=half | `flooding` | 0/10 | – | – | – | – | – | – | – |
| T=1000;mask=half | `local` | 10/10 | 4e+03 [2e+03, 7e+03] | 7e+03 | – | – | 1 [0.92, 1.1] | – | 1.2 [1.1, 1.2] |
| T=1000;mask=half | `RxInfer` | 10/10 | 2e-12 [2e-12, 5e-12] | 6e-14 [4e-14, 7e-14] | 2e-12 [7e-13, 1e-11] | – | 2.8e+02 [2.6e+02, 3.3e+02] | – | 91 [90, 91] |
| T=1000;mask=gap | `tree` | 10/10 | 3e-12 [1e-12, 1e-11] | 2e-14 | 2e-09 | 1 | 2e+02 [1.6e+02, 2.6e+02] | 4e+04 | 1.2e+02 |
| T=1000;mask=gap | `kalman_smoother` | 10/10 | 2e-12 [3e-13, 4e-12] | 5e-15 | 4e-12 [2e-12, 4e-12] | – | 16 [11, 19] | – | 12 |
| T=1000;mask=gap | `kalman_smoother scan` | 10/10 | 2e-12 [7e-13, 7e-12] | 3e-15 | 2e-12 [8e-13, 7e-12] | – | 9.8 [7.3, 20] | – | 23 |
| T=1000;mask=gap | `smooth_chain` | 10/10 | 5e-09 [1e-09, 9e-09] | 6e-10 | 4e-08 [1e-08, 4e-07] | – | 5.3 [2.2, 17] | – | 5.3 |
| T=1000;mask=gap | `dense` | 10/10 | 1e-08 [2e-09, 2e-08] | 6e-10 | 3e-07 [2e-08, 3e-06] | – | 2.6e+02 [2.2e+02, 2.9e+02] | – | 98 |
| T=1000;mask=gap | `flooding` | 0/10 | – | – | – | – | – | – | – |
| T=1000;mask=gap | `local` | 10/10 | 2e+03 [7.7e+02, 3e+03] | 3e+03 | – | – | 0.49 [0.38, 0.74] | – | 0.85 |
| T=1000;mask=gap | `RxInfer` | 10/10 | 2e-12 [2e-12, 8e-12] | 7e-14 | 3e-09 | – | 1.4e+02 [1.3e+02, 2.6e+02] | – | 76 |
| T=1000;mask=last | `tree` | 10/10 | 3e-12 [9e-13, 9e-12] | 6e-14 | 3e-09 | 1 | 1.9e+02 [1.6e+02, 2.7e+02] | 5e+04 | 1.5e+02 |
| T=1000;mask=last | `kalman_smoother` | 10/10 | 2e-13 [5e-14, 4e-13] | 7e-15 | 1e-12 | – | 13 [11, 18] | – | 12 |
| T=1000;mask=last | `kalman_smoother scan` | 10/10 | 5e-13 [1e-13, 2e-12] | 3e-15 | 4e-14 [1e-14, 5e-14] | – | 25 [7.1, 83] | – | 23 |
| T=1000;mask=last | `smooth_chain` | 10/10 | 1e-08 [2e-09, 3e-08] | 3e-09 | 2e-08 [4e-09, 1e-07] | – | 2.3 [1.9, 2.7] | – | 5.2 |
| T=1000;mask=last | `dense` | 10/10 | 2e-08 [3e-09, 5e-08] | 4e-09 | 7e-08 [8e-09, 6e-07] | – | 2.4e+02 [2e+02, 2.6e+02] | – | 97 |
| T=1000;mask=last | `flooding` | 0/10 | – | – | – | – | – | – | – |
| T=1000;mask=last | `local` | 10/10 | 5e+02 [2e+02, 1e+03] | 1e+03 | – | – | 0.3 [0.23, 0.51] | – | 0.65 |
| T=1000;mask=last | `RxInfer` | 10/10 | 7e-12 [3e-12, 1e-11] | 3e-12 | 3e-08 | – | 1.3e+02 [1.1e+02, 1.9e+02] | – | 69 |

## singular

| case | method | ok | mean | sd | logz | sweeps | ms | compile ms | MB allocated |
|---|---|---|---|---|---|---|---|---|---|
| motion=1;sensor=1;prior=1 | `tree` | 10/10 | 2e-14 [2e-15, 4e-14] | 6e-16 | 1e-14 [4e-15, 4e-14] | 1 | 5.5 [5, 6.1] | – | 4.7 |
| motion=1;sensor=1;prior=1 | `kalman_smoother` | 10/10 | 7e-15 [2e-15, 1e-14] | 3e-16 | 4e-15 [4e-15, 7e-15] | – | 0.51 [0.44, 0.62] | – | 0.25 |
| motion=1;sensor=1;prior=1 | `kalman_smoother scan` | 10/10 | 8e-15 [3e-15, 4e-14] | 7e-16 | 9e-15 [0, 3e-14] | – | 0.7 [0.66, 1] | – | 0.66 |
| motion=1;sensor=1;prior=1 | `smooth_chain` | 10/10 | 1e-14 [3e-15, 4e-14] | 6e-16 | 4e-13 [1e-14, 3e-12] | – | 0.13 [0.12, 0.2] | – | 0.13 |
| motion=1;sensor=1;prior=1 | `dense` | 10/10 | 2e-14 [5e-15, 8e-14] | 1e-15 | 1e-13 [1e-14, 4e-12] | – | 0.081 [0.068, 0.11] | – | 0.086 |
| motion=1;sensor=1e-6;prior=1 | `tree` | 10/10 | 8e-12 [9e-13, 2e-11] | 3e-16 | 8e-14 [2e-14, 1e-13] | 1 | 5.5 [5.1, 5.9] | – | 4.7 |
| motion=1;sensor=1e-6;prior=1 | `kalman_smoother` | 10/10 | 2e-12 [5e-13, 6e-12] | 8e-14 | 4e-15 [9e-16, 3e-14] | – | 0.45 [0.43, 0.5] | – | 0.25 |
| motion=1;sensor=1e-6;prior=1 | `kalman_smoother scan` | 10/10 | 2e-12 [3e-13, 1e-11] | 8e-16 | 5e-15 [4e-15, 7e-14] | – | 0.69 [0.66, 0.78] | – | 0.66 |
| motion=1;sensor=1e-6;prior=1 | `smooth_chain` | 10/10 | 3e-12 [9e-13, 1e-11] | 3e-16 | 2e-07 [2e-09, 7e-07] | – | 0.13 [0.11, 0.16] | – | 0.13 |
| motion=1;sensor=1e-6;prior=1 | `dense` | 10/10 | 3e-12 [1e-12, 1e-11] | 2e-16 | 2e-07 [2e-09, 4e-07] | – | 0.073 [0.071, 0.13] | – | 0.086 |
| motion=1;sensor=1e-12;prior=1 | `tree` | 10/10 | 4e-09 [1e-09, 2e-08] | 4e-16 | 7e-14 [4e-14, 2e-13] | 1 | 4.9 [4.7, 5.1] | 9.5 | 4.7 |
| motion=1;sensor=1e-12;prior=1 | `kalman_smoother` | 10/10 | 2e-09 [5e-10, 5e-09] | 5e-11 | 5e-15 [4e-15, 1e-14] | – | 0.44 [0.4, 0.54] | – | 0.25 |
| motion=1;sensor=1e-12;prior=1 | `kalman_smoother scan` | 10/10 | 1e-09 [3e-10, 5e-09] | 6e-16 | 8e-15 [2e-15, 2e-14] | – | 0.7 [0.65, 0.79] | – | 0.66 |
| motion=1;sensor=1e-12;prior=1 | `smooth_chain` | 10/10 | 3e-09 [9e-10, 1e-08] | 3e-16 | 0.18 [7e-03, 1.5] | – | 0.12 [0.1, 0.15] | – | 0.13 |
| motion=1;sensor=1e-12;prior=1 | `dense` | 10/10 | 3e-09 [6e-10, 1e-08] | 4e-16 | 0.097 [2e-03, 1.3] | – | 0.07 [0.066, 0.085] | – | 0.086 |
| motion=1e-6;sensor=1;prior=1 | `tree` | 10/10 | 5e-14 [2e-14, 1e-13] | 2e-15 | 1e-10 | 1 | 4.8 [4.7, 5.2] | – | 4.7 |
| motion=1e-6;sensor=1;prior=1 | `kalman_smoother` | 10/10 | 2e-14 [1e-14, 5e-14] | 2e-15 | 4e-15 [0, 1e-14] | – | 0.41 [0.39, 0.44] | – | 0.25 |
| motion=1e-6;sensor=1;prior=1 | `kalman_smoother scan` | 10/10 | 4e-14 [2e-14, 1e-13] | 2e-15 | 3e-14 [4e-15, 6e-14] | – | 0.68 [0.65, 0.72] | – | 0.66 |
| motion=1e-6;sensor=1;prior=1 | `smooth_chain` | 10/10 | 3e-08 [1e-08, 7e-08] | 3e-10 | 5e-07 [1e-07, 4e-06] | – | 0.12 [0.11, 0.13] | – | 0.13 |
| motion=1e-6;sensor=1;prior=1 | `dense` | 10/10 | 2e-08 [9e-09, 5e-08] | 2e-10 | 4e-07 [9e-08, 3e-06] | – | 0.064 [0.063, 0.066] | – | 0.086 |
| motion=1e-6;sensor=1e-6;prior=1 | `tree` | 10/10 | 3e-11 [1e-11, 6e-11] | 5e-12 | 8e-12 [1e-12, 3e-11] | 1 | 5 [4.6, 5.7] | – | 4.7 |
| motion=1e-6;sensor=1e-6;prior=1 | `kalman_smoother` | 10/10 | 5e-12 [3e-12, 2e-11] | 4e-14 | 2e-12 [3e-13, 5e-12] | – | 0.42 [0.39, 0.56] | – | 0.25 |
| motion=1e-6;sensor=1e-6;prior=1 | `kalman_smoother scan` | 10/10 | 1e-11 [5e-12, 2e-11] | 1e-15 | 1e-11 [3e-12, 2e-11] | – | 0.71 [0.65, 0.87] | – | 0.66 |
| motion=1e-6;sensor=1e-6;prior=1 | `smooth_chain` | 10/10 | 3e-11 [2e-11, 9e-11] | 6e-16 | 8e-07 [3e-07, 6e-06] | – | 0.11 [0.1, 0.14] | – | 0.13 |
| motion=1e-6;sensor=1e-6;prior=1 | `dense` | 10/10 | 2e-11 [1e-11, 8e-11] | 1e-15 | 4e-07 [1e-07, 3e-06] | – | 0.071 [0.063, 0.077] | – | 0.086 |
| motion=1e-6;sensor=1e-12;prior=1 | `tree` | 10/10 | 7e-09 [3e-09, 2e-08] | 8e-11 | 1e-10 [4e-11, 4e-10] | 1 | 4.9 [4.8, 5.3] | – | 4.7 |
| motion=1e-6;sensor=1e-12;prior=1 | `kalman_smoother` | 10/10 | 3e-09 [1e-09, 5e-09] | 1e-13 | 7e-12 [6e-12, 1e-11] | – | 0.44 [0.4, 0.47] | – | 0.25 |
| motion=1e-6;sensor=1e-12;prior=1 | `kalman_smoother scan` | 10/10 | 4e-09 [1e-09, 5e-09] | 9e-16 | 1e-11 [3e-12, 5e-11] | – | 0.67 [0.63, 0.92] | – | 0.66 |
| motion=1e-6;sensor=1e-12;prior=1 | `smooth_chain` | 10/10 | 4e-09 [1e-09, 1e-08] | 2e-16 | 0.081 [0.012, 1.1] | – | 0.13 [0.11, 0.17] | – | 0.13 |
| motion=1e-6;sensor=1e-12;prior=1 | `dense` | 10/10 | 3e-09 [3e-09, 1e-08] | 2e-16 | 0.11 [5e-03, 1.6] | – | 0.08 [0.072, 0.11] | – | 0.086 |
| motion=1e-12;sensor=1;prior=1 | `tree` | 10/10 | 3e-14 [2e-14, 8e-14] | 1e-15 | 2e-03 | 1 | 5 [4.9, 7.4] | – | 4.7 |
| motion=1e-12;sensor=1;prior=1 | `kalman_smoother` | 10/10 | 3e-14 [1e-14, 6e-14] | 9e-16 | 4e-15 [0, 7e-15] | – | 0.43 [0.39, 0.59] | – | 0.25 |
| motion=1e-12;sensor=1;prior=1 | `kalman_smoother scan` | 10/10 | 3e-14 [2e-14, 9e-14] | 2e-15 | 9e-15 [4e-15, 1e-14] | – | 0.66 [0.65, 1.1] | – | 0.66 |
| motion=1e-12;sensor=1;prior=1 | `smooth_chain` | 10/10 | 0.012 [5e-03, 0.033] | 2e-04 | 0.15 [0.036, 0.94] | – | 0.18 [0.16, 0.3] | – | 0.13 |
| motion=1e-12;sensor=1;prior=1 | `dense` | 10/10 | 0.12 [0.057, 0.31] | 1e-03 | 2.7 [0.59, 18] | – | 0.089 [0.07, 0.11] | – | 0.086 |
| motion=1e-12;sensor=1e-6;prior=1 | `tree` | 10/10 | 4e-11 [3e-11, 1e-10] | 2e-12 | 5e-10 [4e-10, 5e-10] | 1 | 6.5 [4.9, 9.5] | – | 4.7 |
| motion=1e-12;sensor=1e-6;prior=1 | `kalman_smoother` | 10/10 | 3e-11 [2e-11, 7e-11] | 8e-15 | 2e-12 [9e-14, 8e-12] | – | 0.53 [0.42, 0.73] | – | 0.25 |
| motion=1e-12;sensor=1e-6;prior=1 | `kalman_smoother scan` | 10/10 | 5e-11 [3e-11, 1e-10] | 2e-15 | 2e-11 [6e-12, 3e-11] | – | 0.76 [0.68, 1.3] | – | 0.66 |
| motion=1e-12;sensor=1e-6;prior=1 | `smooth_chain` | 10/10 | 7e-06 [3e-06, 2e-05] | 1e-10 | 0.037 [8e-03, 0.22] | – | 0.16 [0.13, 0.22] | – | 0.13 |
| motion=1e-12;sensor=1e-6;prior=1 | `dense` | 10/10 | 1e-05 [8e-06, 3e-05] | 9e-10 | 0.19 [0.071, 1.1] | – | 0.076 [0.065, 0.12] | – | 0.086 |
| motion=1e-12;sensor=1e-12;prior=1 | `tree` | 10/10 | 6e-05 [9e-06, 1e-04] | 4e-05 | 2e-05 [5e-06, 3e-05] | 1 | 4.8 [4.7, 6.2] | – | 4.7 |
| motion=1e-12;sensor=1e-12;prior=1 | `kalman_smoother` | 10/10 | 5e-09 [3e-09, 2e-08] | 8e-11 | 2e-09 [6e-10, 4e-09] | – | 0.41 [0.37, 0.51] | – | 0.25 |
| motion=1e-12;sensor=1e-12;prior=1 | `kalman_smoother scan` | 10/10 | 9e-09 [3e-09, 2e-08] | 8e-16 | 6e-09 [2e-09, 3e-08] | – | 0.67 [0.64, 0.68] | – | 0.66 |
| motion=1e-12;sensor=1e-12;prior=1 | `smooth_chain` | 10/10 | 2e-08 [7e-09, 6e-08] | 4e-16 | 0.42 [0.13, 2.9] | – | 0.11 [0.11, 0.12] | – | 0.13 |
| motion=1e-12;sensor=1e-12;prior=1 | `dense` | 10/10 | 2e-08 [1e-08, 6e-08] | 2e-15 | 0.41 [0.071, 3.8] | – | 0.064 [0.062, 0.09] | – | 0.086 |
| motion=1;sensor=1;prior=1e12 | `tree` | 10/10 | 6e-05 [8e-06, 1e-04] | 4e-05 | 2e-05 [4e-06, 3e-05] | 1 | 5.1 [4.7, 5.7] | – | 4.7 |
| motion=1;sensor=1;prior=1e12 | `kalman_smoother` | 10/10 | 3e-11 [4e-12, 5e-11] | 2e-11 | 2e-11 [5e-12, 3e-11] | – | 0.41 [0.4, 0.72] | – | 0.25 |
| motion=1;sensor=1;prior=1e12 | `kalman_smoother scan` | 10/10 | 9e-15 [3e-15, 3e-14] | 1e-15 | 1e-14 [0, 4e-14] | – | 0.77 [0.61, 1.9] | – | 0.66 |
| motion=1;sensor=1;prior=1e12 | `smooth_chain` | 10/10 | 2e-14 [2e-15, 4e-14] | 5e-16 | 4e-13 [1e-14, 4e-12] | – | 0.14 [0.11, 0.25] | – | 0.13 |
| motion=1;sensor=1;prior=1e12 | `dense` | 10/10 | 2e-14 [5e-15, 6e-14] | 2e-15 | 4e-13 [1e-14, 1e-12] | – | 0.07 [0.064, 0.1] | – | 0.086 |
| motion=1;sensor=1e-6;prior=1e12 | `tree` | 10/10 | 6e-12 [9e-13, 2e-11] | 2e-14 | 6e-14 [4e-14, 2e-13] | 1 | 5.2 [5, 5.7] | – | 4.8 |
| motion=1;sensor=1e-6;prior=1e12 | `kalman_smoother` | 10/10 | 5e-12 [9e-13, 7e-12] | 8e-13 | 2e-12 [2e-12, 6e-12] | – | 0.42 [0.39, 0.47] | – | 0.25 |
| motion=1;sensor=1e-6;prior=1e12 | `kalman_smoother scan` | 10/10 | 3e-12 [6e-13, 1e-11] | 1e-15 | 9e-15 [7e-15, 6e-14] | – | 0.68 [0.67, 0.71] | – | 0.66 |
| motion=1;sensor=1e-6;prior=1e12 | `smooth_chain` | 10/10 | 4e-12 [3e-13, 5e-12] | 3e-16 | 7e-08 [2e-09, 2e-06] | – | 0.12 [0.11, 0.16] | – | 0.13 |
| motion=1;sensor=1e-6;prior=1e12 | `dense` | 10/10 | 4e-12 [6e-13, 1e-11] | 5e-16 | 9e-08 [4e-09, 8e-07] | – | 0.074 [0.073, 0.077] | – | 0.086 |
| motion=1;sensor=1e-12;prior=1e12 | `tree` | 10/10 | 4e-09 [1e-09, 2e-08] | 2e-14 | 1e-13 [1e-14, 4e-13] | 1 | 5.3 [4.9, 5.9] | – | 4.8 |
| motion=1;sensor=1e-12;prior=1e12 | `kalman_smoother` | 10/10 | 2e-09 [3e-10, 5e-09] | 5e-11 | 7e-15 [0, 3e-14] | – | 0.41 [0.39, 0.46] | – | 0.25 |
| motion=1;sensor=1e-12;prior=1e12 | `kalman_smoother scan` | 10/10 | 1e-09 [3e-10, 5e-09] | 6e-16 | 4e-15 [0, 1e-14] | – | 0.68 [0.65, 0.71] | – | 0.66 |
| motion=1;sensor=1e-12;prior=1e12 | `smooth_chain` | 10/10 | 3e-09 [6e-10, 1e-08] | 3e-16 | 0.12 [5e-03, 2.3] | – | 0.12 [0.11, 0.13] | – | 0.13 |
| motion=1;sensor=1e-12;prior=1e12 | `dense` | 10/10 | 3e-09 [6e-10, 1e-08] | 5e-16 | 0.068 [4e-03, 1] | – | 0.073 [0.07, 0.074] | – | 0.086 |
| motion=1e-6;sensor=1;prior=1e12 | `tree` | 10/10 | 4e-08 [3e-08, 1e-07] | 1e-08 | 8e-09 [3e-09, 8e-08] | 1 | 4.7 [4.6, 4.8] | – | 4.7 |
| motion=1e-6;sensor=1;prior=1e12 | `kalman_smoother` | 10/10 | 5e-12 [3e-12, 1e-11] | 2e-12 | 6e-12 [3e-12, 2e-11] | – | 0.4 [0.37, 0.43] | – | 0.25 |
| motion=1e-6;sensor=1;prior=1e12 | `kalman_smoother scan` | 10/10 | 4e-14 [2e-14, 1e-13] | 1e-15 | 2e-14 [0, 5e-14] | – | 0.66 [0.65, 0.74] | – | 0.66 |
| motion=1e-6;sensor=1;prior=1e12 | `smooth_chain` | 10/10 | 3e-08 [1e-08, 7e-08] | 3e-10 | 5e-07 [1e-07, 4e-06] | – | 0.11 [0.11, 0.15] | – | 0.13 |
| motion=1e-6;sensor=1;prior=1e12 | `dense` | 10/10 | 4e-08 [2e-08, 9e-08] | 7e-10 | 7e-07 [1e-07, 5e-06] | – | 0.07 [0.064, 0.091] | – | 0.086 |
| motion=1e-6;sensor=1e-6;prior=1e12 | `tree` | 10/10 | 1e-11 [6e-12, 4e-11] | 6e-16 | 6e-12 [1e-12, 3e-11] | 1 | 5 [4.8, 5.6] | – | 4.8 |
| motion=1e-6;sensor=1e-6;prior=1e12 | `kalman_smoother` | 10/10 | 2e-07 [2e-08, 3e-07] | 1e-07 | 1e-07 [3e-08, 2e-07] | – | 0.41 [0.37, 0.48] | – | 0.25 |
| motion=1e-6;sensor=1e-6;prior=1e12 | `kalman_smoother scan` | 10/10 | 1e-11 [5e-12, 2e-11] | 1e-15 | 8e-12 [3e-12, 2e-11] | – | 0.71 [0.64, 0.78] | – | 0.66 |
| motion=1e-6;sensor=1e-6;prior=1e12 | `smooth_chain` | 10/10 | 3e-11 [1e-11, 9e-11] | 5e-16 | 8e-07 [2e-07, 7e-06] | – | 0.12 [0.11, 0.14] | – | 0.13 |
| motion=1e-6;sensor=1e-6;prior=1e12 | `dense` | 10/10 | 2e-11 [1e-11, 5e-11] | 2e-15 | 4e-07 [8e-08, 1e-06] | – | 0.062 [0.06, 0.068] | – | 0.086 |
| motion=1e-6;sensor=1e-12;prior=1e12 | `tree` | 10/10 | 7e-09 [3e-09, 2e-08] | 4e-16 | 4e-11 [2e-11, 1e-10] | 1 | 5.7 [5, 6.5] | – | 4.8 |
| motion=1e-6;sensor=1e-12;prior=1e12 | `kalman_smoother` | 10/10 | 3e-09 [1e-09, 5e-09] | 3e-10 | 9e-10 [8e-10, 2e-09] | – | 0.46 [0.41, 0.62] | – | 0.25 |
| motion=1e-6;sensor=1e-12;prior=1e12 | `kalman_smoother scan` | 10/10 | 4e-09 [1e-09, 5e-09] | 6e-16 | 1e-11 [5e-12, 3e-11] | – | 0.74 [0.64, 1.2] | – | 0.66 |
| motion=1e-6;sensor=1e-12;prior=1e12 | `smooth_chain` | 10/10 | 3e-09 [1e-09, 1e-08] | 2e-16 | 0.077 [0.011, 1] | – | 0.15 [0.12, 0.21] | – | 0.13 |
| motion=1e-6;sensor=1e-12;prior=1e12 | `dense` | 10/10 | 3e-09 [3e-09, 1e-08] | 4e-16 | 0.034 [0.011, 1.7] | – | 0.08 [0.072, 0.097] | – | 0.086 |
| motion=1e-12;sensor=1;prior=1e12 | `tree` | 10/10 | 7e-13 [4e-13, 2e-12] | 2e-13 | 1e-03 | 1 | 4.7 [4.6, 5.1] | – | 4.7 |
| motion=1e-12;sensor=1;prior=1e12 | `kalman_smoother` | 10/10 | 6e-12 [3e-12, 1e-11] | 2e-12 | 6e-12 [3e-12, 2e-11] | – | 0.43 [0.4, 0.45] | – | 0.25 |
| motion=1e-12;sensor=1;prior=1e12 | `kalman_smoother scan` | 10/10 | 3e-14 [2e-14, 7e-14] | 3e-15 | 4e-15 [0, 2e-14] | – | 0.67 [0.62, 0.68] | – | 0.66 |
| motion=1e-12;sensor=1;prior=1e12 | `smooth_chain` | 10/10 | 0.012 [5e-03, 0.033] | 3e-04 | 0.15 [0.037, 0.94] | – | 0.16 [0.15, 0.21] | – | 0.13 |
| motion=1e-12;sensor=1;prior=1e12 | `dense` | 10/10 | 0.14 [0.064, 0.36] | 2e-03 | 3.1 [0.65, 21] | – | 0.072 [0.07, 0.11] | – | 0.086 |
| motion=1e-12;sensor=1e-6;prior=1e12 | `tree` | 10/10 | 3e-10 [8e-11, 8e-10] | 1e-14 | 2e-10 [8e-11, 3e-10] | 1 | 5 [4.9, 6.5] | – | 4.8 |
| motion=1e-12;sensor=1e-6;prior=1e12 | `kalman_smoother` | 10/10 | 2e-07 [1e-07, 5e-07] | 6e-08 | 2e-07 [1e-07, 9e-07] | – | 0.41 [0.39, 0.46] | – | 0.25 |
| motion=1e-12;sensor=1e-6;prior=1e12 | `kalman_smoother scan` | 10/10 | 4e-11 [3e-11, 1e-10] | 2e-15 | 1e-11 [3e-12, 3e-11] | – | 0.69 [0.66, 0.86] | – | 0.66 |
| motion=1e-12;sensor=1e-6;prior=1e12 | `smooth_chain` | 10/10 | 1e-05 [6e-06, 4e-05] | 2e-10 | 0.036 [8e-03, 0.22] | – | 0.11 [0.11, 0.13] | – | 0.13 |
| motion=1e-12;sensor=1e-6;prior=1e12 | `dense` | 10/10 | 1e-05 [7e-06, 3e-05] | 3e-10 | 0.27 [0.062, 1.8] | – | 0.07 [0.068, 0.099] | – | 0.086 |
| motion=1e-12;sensor=1e-12;prior=1e12 | `tree` | 10/10 | 2e-08 [1e-08, 5e-08] | 5e-16 | 8e-09 [3e-09, 3e-08] | 1 | 5.1 [4.9, 5.3] | – | 4.8 |
| motion=1e-12;sensor=1e-12;prior=1e12 | `kalman_smoother` | 10/10 | 8e-05 [1e-05, 1e-04] | 6e-05 | 5e-05 [1e-05, 8e-05] | – | 0.42 [0.39, 0.44] | – | 0.25 |
| motion=1e-12;sensor=1e-12;prior=1e12 | `kalman_smoother scan` | 10/10 | 7e-09 [3e-09, 2e-08] | 8e-16 | 6e-09 [4e-09, 1e-08] | – | 0.67 [0.63, 0.72] | – | 0.66 |
| motion=1e-12;sensor=1e-12;prior=1e12 | `smooth_chain` | 10/10 | 2e-08 [9e-09, 6e-08] | 4e-16 | 0.27 [0.12, 2.8] | – | 0.11 [0.11, 0.13] | – | 0.13 |
| motion=1e-12;sensor=1e-12;prior=1e12 | `dense` | 10/10 | 2e-08 [1e-08, 6e-08] | 2e-15 | 0.2 [0.027, 0.66] | – | 0.071 [0.065, 0.098] | – | 0.086 |

## clamp

| case | method | ok | mean | sd | logz | sweeps | ms | compile ms | MB allocated |
|---|---|---|---|---|---|---|---|---|---|
| clamps=1 | `hard` | 10/10 | 2e-14 [4e-15, 4e-14] | 6e-16 | 2e-14 [7e-15, 3e-14] | 1 | 8.3 [7.8, 9.3] | – | 5.1 |
| clamps=1 | `soft` | 10/10 | 3e-07 [1e-07, 5e-07] | 1e-04 | 3e-07 [1e-08, 9e-07] | 1 | 8.2 [7.5, 8.7] | – | 5.1 |
| clamps=2;difference=0 | `hard` | 10/10 | 2e-14 [4e-15, 3e-14] | 6e-16 | – | 1 | 6.7 [6.4, 7] | 4.4e+02 | 4.5 [4.5, 4.6] |
| clamps=2;difference=0 | `soft` | 10/10 | 1e-07 [5e-08, 2e-07] | 7e-05 | – | 1 | 7.3 [7.1, 7.6] | – | 5.4 |
| clamps=2;difference=1e-6 | `hard` | 0/10 | – | – | – | – | – | – | – |
| clamps=2;difference=1e-6 | `soft` | 10/10 | – | – | – | 1 | 7.1 [7, 7.8] | – | 5.4 |
| clamps=2;difference=1 | `hard` | 0/10 | – | – | – | – | – | – | – |
| clamps=2;difference=1 | `soft` | 10/10 | – | – | – | 1 | 7 [6.9, 7.7] | – | 5.4 |

## Reasons of refusals, errors, skips and warnings

Numbers replaced by `#`.

- chain, `flooding`, ok: warned: factor :f# has no informative inputs when emitting on :a; sending TrivialBelief(); residual below tol
- chain, `tree`, ok: warned: factor :f# has no informative inputs when emitting on :a; sending TrivialBelief()
- chain, `flooding`, skipped: only two seeds: several seconds a run
- chain, `flooding`, skipped: information needs at least # sweeps, the limit is #
- chain, `tree`, skipped: only two seeds: each random mask of T = # is compiled anew
- singular, `tree`, ok: warned: rounding may have moved the beliefs around variable :x# (estimated error: # standard deviations in a mean, # relative in a covariance). Very sm
- singular, `smooth_chain`, ok: warned: the chain is badly conditioned for Float#: relative errors above # are possible. Very small noise beside large uncertainty does this; use `kalman_sm
- singular, `tree`, ok: warned: rounding may have moved the beliefs around variable :x# (estimated error: # standard deviations in a mean, # relative in a covariance). Very sma
- singular, `tree`, ok: warned: rounding may have moved the beliefs around variable :x# (estimated error: # standard deviations in a mean, # relative in a covariance). Very s
- clamp, `hard`, refused: ArgumentError: contradictory hard constraints: they fix a direction to different values (residual #)
