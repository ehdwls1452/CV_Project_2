# seed 반복 요약 (step5_seeds)

평균 ± 표준편차(ddof=1). 시간은 같은 GPU끼리만 비교합니다.

| group | GPU | seeds | Val Macro F1 | 범위 | 16~30 epoch F1 | best epoch | 수렴 epoch | 오답 | 모든 seed 오답 | 학습 파라미터 | epoch당 학습 초 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full@desktop | NVIDIA GeForce RTX 4070 SUPER | 3 | 0.9414 ± 0.0012 | 0.9402~0.9424 | 0.9310 ± 0.0013 | 25.7 ± 7.5 | 7.3 ± 4.2 | 100.3 ± 1.5 | 38 | 11,179,077 | 7.92 ± 0.17 |
| partial@desktop | NVIDIA GeForce RTX 4070 SUPER | 3 | 0.9371 ± 0.0038 | 0.9333~0.9410 | 0.9266 ± 0.0031 | 20.7 ± 7.4 | 4.7 ± 1.2 | 107.7 ± 6.5 | 58 | 8,396,293 | 8.37 ± 0.46 |

## 클래스별 F1 (seed 평균 ± 표준편차)

| group | dress | jacket | pants | skirt | top |
|---|---|---|---|---|---|
| full@desktop | 0.951 ± 0.003 | 0.927 ± 0.013 | 0.970 ± 0.007 | 0.959 ± 0.014 | 0.900 ± 0.012 |
| partial@desktop | 0.948 ± 0.005 | 0.922 ± 0.007 | 0.968 ± 0.003 | 0.953 ± 0.004 | 0.895 ± 0.005 |

## run별

| group | run | seed | GPU | best epoch | Val Macro F1 | 16~30 F1 | 수렴 epoch | 오답 |
|---|---|---|---|---|---|---|---|---|
| full@desktop | 20261204-112616_transfer_full_desktop | 42 | NVIDIA GeForce RTX 4070 SUPER | 30 | 0.9415 | 0.9296 | 4 | 100 |
| full@desktop | 20261204-162755_transfer_full_s43_desktop | 43 | NVIDIA GeForce RTX 4070 SUPER | 17 | 0.9424 | 0.9314 | 12 | 99 |
| full@desktop | 20261204-163312_transfer_full_s44_desktop | 44 | NVIDIA GeForce RTX 4070 SUPER | 30 | 0.9402 | 0.9320 | 6 | 102 |
| partial@desktop | 20261204-112107_transfer_partial_desktop | 42 | NVIDIA GeForce RTX 4070 SUPER | 15 | 0.9333 | 0.9230 | 4 | 114 |
| partial@desktop | 20261204-163818_transfer_partial_s43_desktop | 43 | NVIDIA GeForce RTX 4070 SUPER | 29 | 0.9371 | 0.9281 | 6 | 108 |
| partial@desktop | 20261204-164346_transfer_partial_s44_desktop | 44 | NVIDIA GeForce RTX 4070 SUPER | 18 | 0.9410 | 0.9288 | 4 | 101 |
