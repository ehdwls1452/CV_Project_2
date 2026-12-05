# Val 비교 (step8_crop_desktop)

시간 열은 같은 GPU끼리만 비교합니다.

| run | mode | gpu | trainable_params | lr | backbone_lr | weight_decay | best_epoch | val_loss_min_epoch | conv_epoch_f1_within_0.01 | val_macro_f1 | val_acc | train_minus_val_acc_at_best | total_min | train_sec_per_epoch_excl_first |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| transfer_full@desktop | transfer/full | NVIDIA GeForce RTX 4070 SUPER | 11179077 | 0.0010 | 0.0001 | 0.0000 | 30 | 1 | 4 | 0.9415 | 0.9419 | 0.0536 | 4.9629 | 7.8198 |
| transfer_full_crop@desktop | transfer/full | NVIDIA GeForce RTX 4070 SUPER | 11179077 | 0.0010 | 0.0001 | 0.0000 | 27 | 5 | 4 | 0.9369 | 0.9373 | 0.0538 | 5.1013 | 7.9876 |

## 클래스별 P / R / F1

| run | dress_p | dress_r | dress_f1 | jacket_p | jacket_r | jacket_f1 | pants_p | pants_r | pants_f1 | skirt_p | skirt_r | skirt_f1 | top_p | top_r | top_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| transfer_full@desktop | 0.940 | 0.957 | 0.948 | 0.941 | 0.915 | 0.928 | 0.988 | 0.950 | 0.969 | 0.935 | 0.989 | 0.961 | 0.908 | 0.895 | 0.902 |
| transfer_full_crop@desktop | 0.933 | 0.962 | 0.947 | 0.945 | 0.885 | 0.914 | 0.976 | 0.965 | 0.970 | 0.956 | 0.964 | 0.960 | 0.879 | 0.907 | 0.892 |

## transfer_full@desktop

### 혼동 쌍 상위 8 (비율 = 정답 클래스 안에서)

| pair | n | rate_in_true_class |
|---|---|---|
| jacket→top | 20 | 0.060 |
| top→jacket | 16 | 0.047 |
| top→dress | 15 | 0.044 |
| pants→skirt | 14 | 0.041 |
| dress→top | 10 | 0.029 |
| jacket→skirt | 4 | 0.012 |
| top→skirt | 4 | 0.012 |
| jacket→dress | 3 | 0.009 |

### subcategory 오류율 상위 10 (n≥10)

| class | subcategory | n | err | err_rate | top_wrong_pred |
|---|---|---|---|---|---|
| top | shirts | 52 | 12 | 0.231 | jacket |
| pants | wide-leg_and_palazzo_pants | 56 | 10 | 0.179 | skirt |
| jacket | fur_jackets | 13 | 2 | 0.154 | top |
| jacket | casual_jackets | 81 | 12 | 0.148 | top |
| top | sleeveless_and_tank_tops | 49 | 7 | 0.143 | dress |
| top | blouses | 68 | 8 | 0.118 | dress |
| jacket | waistcoats_and_gilets | 52 | 5 | 0.096 | top |
| top | long_sleeved_tops | 79 | 7 | 0.089 | jacket |
| dress | casual_and_day_dresses | 49 | 4 | 0.082 | top |
| pants | skinny_pants | 53 | 4 | 0.075 | skirt |

### 같은 상품 안 예측 불일치 (사진 2장인 상품 중 두 사진의 예측 클래스가 다른 상품)

```
{
 "products_with_2_images": 722,
 "images_in_them": 1444,
 "products_with_mixed_preds": 67,
 "mixed_rate": 0.09279778393351801,
 "all_wrong_products": 11
}
```

## transfer_full_crop@desktop

### 혼동 쌍 상위 8 (비율 = 정답 클래스 안에서)

| pair | n | rate_in_true_class |
|---|---|---|
| jacket→top | 32 | 0.097 |
| top→jacket | 15 | 0.044 |
| top→dress | 15 | 0.044 |
| pants→skirt | 10 | 0.029 |
| dress→top | 9 | 0.026 |
| skirt→pants | 7 | 0.019 |
| jacket→dress | 4 | 0.012 |
| skirt→dress | 4 | 0.011 |

### subcategory 오류율 상위 10 (n≥10)

| class | subcategory | n | err | err_rate | top_wrong_pred |
|---|---|---|---|---|---|
| jacket | waistcoats_and_gilets | 52 | 11 | 0.212 | top |
| top | shirts | 52 | 9 | 0.173 | jacket |
| jacket | casual_jackets | 81 | 13 | 0.160 | top |
| jacket | fur_jackets | 13 | 2 | 0.154 | top |
| top | blouses | 68 | 9 | 0.132 | jacket |
| pants | wide-leg_and_palazzo_pants | 56 | 7 | 0.125 | skirt |
| top | sleeveless_and_tank_tops | 49 | 5 | 0.102 | dress |
| jacket | blazers_and_suit_jackets | 50 | 5 | 0.100 | top |
| top | long_sleeved_tops | 79 | 7 | 0.089 | jacket |
| jacket | leather_jackets | 67 | 5 | 0.075 | top |

### 같은 상품 안 예측 불일치 (사진 2장인 상품 중 두 사진의 예측 클래스가 다른 상품)

```
{
 "products_with_2_images": 722,
 "images_in_them": 1444,
 "products_with_mixed_preds": 74,
 "mixed_rate": 0.10249307479224377,
 "all_wrong_products": 13
}
```

## run 간 오답 겹침

| A | B | A_wrong | B_wrong | both_wrong | only_A | only_B |
|---|---|---|---|---|---|---|
| transfer_full@desktop | transfer_full_crop@desktop | 100 | 108 | 48 | 52 | 60 |