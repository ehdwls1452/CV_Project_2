# Val 비교 (step8_resize)

시간 열은 같은 GPU끼리만 비교합니다.

| run | mode | gpu | trainable_params | lr | backbone_lr | weight_decay | best_epoch | val_loss_min_epoch | conv_epoch_f1_within_0.01 | val_macro_f1 | val_acc | train_minus_val_acc_at_best | total_min | train_sec_per_epoch_excl_first |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| transfer_full@laptop | transfer/full | NVIDIA GeForce RTX 5060 Laptop GPU | 11179077 | 0.0010 | 0.0001 | 0.0000 | 14 | 5 | 5 | 0.9410 | 0.9413 | 0.0468 | 7.5511 | 13.1725 |
| transfer_full_square@laptop | transfer/full | NVIDIA GeForce RTX 5060 Laptop GPU | 11179077 | 0.0010 | 0.0001 | 0.0000 | 25 | 1 | 10 | 0.9424 | 0.9425 | 0.0551 | 7.5849 | 13.2501 |

## 클래스별 P / R / F1

| run | dress_p | dress_r | dress_f1 | jacket_p | jacket_r | jacket_f1 | pants_p | pants_r | pants_f1 | skirt_p | skirt_r | skirt_f1 | top_p | top_r | top_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| transfer_full@laptop | 0.946 | 0.957 | 0.951 | 0.929 | 0.906 | 0.917 | 0.988 | 0.959 | 0.973 | 0.949 | 0.972 | 0.960 | 0.897 | 0.910 | 0.903 |
| transfer_full_square@laptop | 0.967 | 0.945 | 0.956 | 0.941 | 0.915 | 0.928 | 0.982 | 0.965 | 0.973 | 0.929 | 0.978 | 0.953 | 0.896 | 0.907 | 0.901 |

## transfer_full@laptop

### 혼동 쌍 상위 8 (비율 = 정답 클래스 안에서)

| pair | n | rate_in_true_class |
|---|---|---|
| jacket→top | 26 | 0.079 |
| top→jacket | 18 | 0.052 |
| pants→skirt | 13 | 0.038 |
| top→dress | 11 | 0.032 |
| dress→top | 9 | 0.026 |
| skirt→pants | 4 | 0.011 |
| jacket→dress | 4 | 0.012 |
| skirt→dress | 3 | 0.008 |

### subcategory 오류율 상위 10 (n≥10)

| class | subcategory | n | err | err_rate | top_wrong_pred |
|---|---|---|---|---|---|
| jacket | fur_jackets | 13 | 3 | 0.231 | top |
| top | shirts | 52 | 9 | 0.173 | jacket |
| top | sleeveless_and_tank_tops | 49 | 7 | 0.143 | dress |
| jacket | casual_jackets | 81 | 11 | 0.136 | top |
| pants | wide-leg_and_palazzo_pants | 56 | 7 | 0.125 | skirt |
| jacket | blazers_and_suit_jackets | 50 | 6 | 0.120 | top |
| top | blouses | 68 | 8 | 0.118 | jacket |
| jacket | waistcoats_and_gilets | 52 | 6 | 0.115 | top |
| pants | skinny_pants | 53 | 6 | 0.113 | skirt |
| top | long_sleeved_tops | 79 | 7 | 0.089 | jacket |

### 같은 상품 안 예측 불일치 (사진 2장인 상품 중 두 사진의 예측 클래스가 다른 상품)

```
{
 "products_with_2_images": 722,
 "images_in_them": 1444,
 "products_with_mixed_preds": 71,
 "mixed_rate": 0.09833795013850416,
 "all_wrong_products": 12
}
```

## transfer_full_square@laptop

### 혼동 쌍 상위 8 (비율 = 정답 클래스 안에서)

| pair | n | rate_in_true_class |
|---|---|---|
| jacket→top | 23 | 0.069 |
| top→jacket | 16 | 0.047 |
| dress→top | 12 | 0.035 |
| pants→skirt | 12 | 0.035 |
| top→dress | 10 | 0.029 |
| top→skirt | 6 | 0.017 |
| skirt→pants | 6 | 0.017 |
| jacket→skirt | 5 | 0.015 |

### subcategory 오류율 상위 10 (n≥10)

| class | subcategory | n | err | err_rate | top_wrong_pred |
|---|---|---|---|---|---|
| jacket | casual_jackets | 81 | 13 | 0.160 | top |
| top | shirts | 52 | 8 | 0.154 | jacket |
| pants | wide-leg_and_palazzo_pants | 56 | 8 | 0.143 | skirt |
| top | long_sleeved_tops | 79 | 9 | 0.114 | jacket |
| top | blouses | 68 | 7 | 0.103 | jacket |
| dress | casual_and_day_dresses | 49 | 5 | 0.102 | top |
| top | sleeveless_and_tank_tops | 49 | 5 | 0.102 | dress |
| jacket | blazers_and_suit_jackets | 50 | 5 | 0.100 | top |
| dress | prom_and_formal_dresses | 59 | 5 | 0.085 | jacket |
| jacket | waistcoats_and_gilets | 52 | 4 | 0.077 | top |

### 같은 상품 안 예측 불일치 (사진 2장인 상품 중 두 사진의 예측 클래스가 다른 상품)

```
{
 "products_with_2_images": 722,
 "images_in_them": 1444,
 "products_with_mixed_preds": 74,
 "mixed_rate": 0.10249307479224377,
 "all_wrong_products": 9
}
```

## run 간 오답 겹침

| A | B | A_wrong | B_wrong | both_wrong | only_A | only_B |
|---|---|---|---|---|---|---|
| transfer_full@laptop | transfer_full_square@laptop | 101 | 99 | 54 | 47 | 45 |