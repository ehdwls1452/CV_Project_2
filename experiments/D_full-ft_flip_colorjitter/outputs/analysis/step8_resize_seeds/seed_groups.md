# seed 반복 요약 (step8_resize_seeds)

평균 ± 표준편차(ddof=1). 시간은 같은 GPU끼리만 비교합니다.

| group | GPU | seeds | Val Macro F1 | 범위 | 16~30 epoch F1 | best epoch | 수렴 epoch | 오답 | 모든 seed 오답 | 학습 파라미터 | epoch당 학습 초 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pad@laptop | NVIDIA GeForce RTX 5060 Laptop GPU | 3 | 0.9413 ± 0.0016 | 0.9398~0.9429 | 0.9318 ± 0.0013 | 14.3 ± 5.5 | 8.0 ± 2.6 | 100.7 ± 2.5 | 39 | 11,179,077 | 13.43 ± 0.23 |
| square@laptop | NVIDIA GeForce RTX 5060 Laptop GPU | 3 | 0.9405 ± 0.0021 | 0.9383~0.9424 | 0.9299 ± 0.0042 | 22.3 ± 2.5 | 7.3 ± 2.5 | 102.0 ± 3.6 | 49 | 11,179,077 | 13.44 ± 0.16 |

## 클래스별 F1 (seed 평균 ± 표준편차)

| group | dress | jacket | pants | skirt | top |
|---|---|---|---|---|---|
| pad@laptop | 0.949 ± 0.003 | 0.922 ± 0.009 | 0.974 ± 0.002 | 0.961 ± 0.003 | 0.900 ± 0.003 |
| square@laptop | 0.947 ± 0.013 | 0.924 ± 0.006 | 0.973 ± 0.002 | 0.957 ± 0.007 | 0.902 ± 0.005 |

## run별

| group | run | seed | GPU | best epoch | Val Macro F1 | 16~30 F1 | 수렴 epoch | 오답 |
|---|---|---|---|---|---|---|---|---|
| pad@laptop | 20261204-141933_transfer_full_laptop | 42 | NVIDIA GeForce RTX 5060 Laptop GPU | 14 | 0.9410 | 0.9333 | 5 | 101 |
| pad@laptop | 20261204-162739_transfer_full_s43_laptop | 43 | NVIDIA GeForce RTX 5060 Laptop GPU | 9 | 0.9398 | 0.9312 | 9 | 103 |
| pad@laptop | 20261204-164320_transfer_full_s44_laptop | 44 | NVIDIA GeForce RTX 5060 Laptop GPU | 20 | 0.9429 | 0.9308 | 10 | 98 |
| square@laptop | 20261204-142713_transfer_full_square_laptop | 42 | NVIDIA GeForce RTX 5060 Laptop GPU | 25 | 0.9424 | 0.9327 | 10 | 99 |
| square@laptop | 20261204-163529_transfer_full_square_s43_laptop | 43 | NVIDIA GeForce RTX 5060 Laptop GPU | 22 | 0.9383 | 0.9251 | 5 | 106 |
| square@laptop | 20261204-165113_transfer_full_square_s44_laptop | 44 | NVIDIA GeForce RTX 5060 Laptop GPU | 20 | 0.9409 | 0.9319 | 7 | 101 |
