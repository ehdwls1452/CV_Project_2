# seed 반복 요약 (full_device_seeds)

평균 ± 표준편차(ddof=1). 시간은 같은 GPU끼리만 비교합니다.

| group | GPU | seeds | Val Macro F1 | 범위 | 16~30 epoch F1 | best epoch | 수렴 epoch | 오답 | 모든 seed 오답 | 학습 파라미터 | epoch당 학습 초 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full@laptop | NVIDIA GeForce RTX 5060 Laptop GPU | 3 | 0.9413 ± 0.0016 | 0.9398~0.9429 | 0.9318 ± 0.0013 | 14.3 ± 5.5 | 8.0 ± 2.6 | 100.7 ± 2.5 | 39 | 11,179,077 | 13.43 ± 0.23 |
| full@desktop | NVIDIA GeForce RTX 4070 SUPER | 3 | 0.9414 ± 0.0012 | 0.9402~0.9424 | 0.9310 ± 0.0013 | 25.7 ± 7.5 | 7.3 ± 4.2 | 100.3 ± 1.5 | 38 | 11,179,077 | 7.92 ± 0.17 |

## 클래스별 F1 (seed 평균 ± 표준편차)

| group | dress | jacket | pants | skirt | top |
|---|---|---|---|---|---|
| full@laptop | 0.949 ± 0.003 | 0.922 ± 0.009 | 0.974 ± 0.002 | 0.961 ± 0.003 | 0.900 ± 0.003 |
| full@desktop | 0.951 ± 0.003 | 0.927 ± 0.013 | 0.970 ± 0.007 | 0.959 ± 0.014 | 0.900 ± 0.012 |

## run별

| group | run | seed | GPU | best epoch | Val Macro F1 | 16~30 F1 | 수렴 epoch | 오답 |
|---|---|---|---|---|---|---|---|---|
| full@laptop | 20261204-141933_transfer_full_laptop | 42 | NVIDIA GeForce RTX 5060 Laptop GPU | 14 | 0.9410 | 0.9333 | 5 | 101 |
| full@laptop | 20261204-162739_transfer_full_s43_laptop | 43 | NVIDIA GeForce RTX 5060 Laptop GPU | 9 | 0.9398 | 0.9312 | 9 | 103 |
| full@laptop | 20261204-164320_transfer_full_s44_laptop | 44 | NVIDIA GeForce RTX 5060 Laptop GPU | 20 | 0.9429 | 0.9308 | 10 | 98 |
| full@desktop | 20261204-112616_transfer_full_desktop | 42 | NVIDIA GeForce RTX 4070 SUPER | 30 | 0.9415 | 0.9296 | 4 | 100 |
| full@desktop | 20261204-162755_transfer_full_s43_desktop | 43 | NVIDIA GeForce RTX 4070 SUPER | 17 | 0.9424 | 0.9314 | 12 | 99 |
| full@desktop | 20261204-163312_transfer_full_s44_desktop | 44 | NVIDIA GeForce RTX 4070 SUPER | 30 | 0.9402 | 0.9320 | 6 | 102 |
