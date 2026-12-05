# Val 비교 (step6_final)

시간 열은 같은 GPU끼리만 비교합니다.

| run | mode | gpu | trainable_params | lr | backbone_lr | weight_decay | best_epoch | val_loss_min_epoch | conv_epoch_f1_within_0.01 | val_macro_f1 | val_acc | train_minus_val_acc_at_best | total_min | train_sec_per_epoch_excl_first |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scratch_base@laptop | scratch | NVIDIA GeForce RTX 5060 Laptop GPU | 11179077 | 0.0010 |  | 0.0000 | 23 | 21 | 21 | 0.8848 | 0.8868 | 0.0719 | 7.5637 | 13.1799 |
| transfer_full@desktop | transfer/full | NVIDIA GeForce RTX 4070 SUPER | 11179077 | 0.0010 | 0.0001 | 0.0000 | 30 | 1 | 4 | 0.9415 | 0.9419 | 0.0536 | 4.9629 | 7.8198 |

## 클래스별 P / R / F1

| run | dress_p | dress_r | dress_f1 | jacket_p | jacket_r | jacket_f1 | pants_p | pants_r | pants_f1 | skirt_p | skirt_r | skirt_f1 | top_p | top_r | top_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scratch_base@laptop | 0.886 | 0.939 | 0.912 | 0.824 | 0.846 | 0.835 | 0.964 | 0.938 | 0.951 | 0.906 | 0.956 | 0.930 | 0.851 | 0.749 | 0.797 |
| transfer_full@desktop | 0.940 | 0.957 | 0.948 | 0.941 | 0.915 | 0.928 | 0.988 | 0.950 | 0.969 | 0.935 | 0.989 | 0.961 | 0.908 | 0.895 | 0.902 |

## scratch_base@laptop

### 혼동 쌍 상위 8 (비율 = 정답 클래스 안에서)

| pair | n | rate_in_true_class |
|---|---|---|
| top→jacket | 52 | 0.152 |
| jacket→top | 30 | 0.091 |
| top→dress | 19 | 0.055 |
| pants→skirt | 16 | 0.047 |
| dress→top | 12 | 0.035 |
| jacket→dress | 12 | 0.036 |
| top→skirt | 11 | 0.032 |
| skirt→dress | 7 | 0.019 |

### subcategory 오류율 상위 10 (n≥10)

| class | subcategory | n | err | err_rate | top_wrong_pred |
|---|---|---|---|---|---|
| jacket | fur_jackets | 13 | 6 | 0.462 | top |
| top | shirts | 52 | 23 | 0.442 | jacket |
| top | blouses | 68 | 23 | 0.338 | jacket |
| jacket | waistcoats_and_gilets | 52 | 14 | 0.269 | dress |
| top | short_sleeve_tops | 61 | 12 | 0.197 | jacket |
| pants | wide-leg_and_palazzo_pants | 56 | 11 | 0.196 | skirt |
| top | long_sleeved_tops | 79 | 14 | 0.177 | jacket |
| top | t-shirts | 34 | 6 | 0.176 | jacket |
| top | sleeveless_and_tank_tops | 49 | 8 | 0.163 | dress |
| jacket | casual_jackets | 81 | 13 | 0.160 | top |

### 같은 상품 안 예측 불일치 (사진 2장인 상품 중 두 사진의 예측 클래스가 다른 상품)

```
{
 "products_with_2_images": 722,
 "images_in_them": 1444,
 "products_with_mixed_preds": 121,
 "mixed_rate": 0.16759002770083103,
 "all_wrong_products": 28
}
```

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

## run 간 오답 겹침

| A | B | A_wrong | B_wrong | both_wrong | only_A | only_B |
|---|---|---|---|---|---|---|
| scratch_base@laptop | transfer_full@desktop | 195 | 100 | 60 | 135 | 40 |