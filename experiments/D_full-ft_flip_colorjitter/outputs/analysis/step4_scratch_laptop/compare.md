# Val 비교 (step4_scratch_laptop)

시간 열은 같은 GPU끼리만 비교합니다.

| run | mode | gpu | trainable_params | lr | backbone_lr | weight_decay | best_epoch | val_loss_min_epoch | conv_epoch_f1_within_0.01 | val_macro_f1 | val_acc | train_minus_val_acc_at_best | total_min | train_sec_per_epoch_excl_first |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scratch_base@laptop | scratch | NVIDIA GeForce RTX 5060 Laptop GPU | 11179077 | 0.0010 | None | 0.0000 | 23 | 21 | 21 | 0.8848 | 0.8868 | 0.0719 | 7.5637 | 13.1799 |
| scratch_wd@laptop | scratch | NVIDIA GeForce RTX 5060 Laptop GPU | 11179077 | 0.0010 | None | 0.0001 | 25 | 26 | 25 | 0.8804 | 0.8821 | 0.0388 | 7.5965 | 13.2894 |

## 클래스별 P / R / F1

| run | dress_p | dress_r | dress_f1 | jacket_p | jacket_r | jacket_f1 | pants_p | pants_r | pants_f1 | skirt_p | skirt_r | skirt_f1 | top_p | top_r | top_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scratch_base@laptop | 0.886 | 0.939 | 0.912 | 0.824 | 0.846 | 0.835 | 0.964 | 0.938 | 0.951 | 0.906 | 0.956 | 0.930 | 0.851 | 0.749 | 0.797 |
| scratch_wd@laptop | 0.899 | 0.902 | 0.900 | 0.827 | 0.852 | 0.839 | 0.918 | 0.959 | 0.938 | 0.921 | 0.934 | 0.927 | 0.837 | 0.761 | 0.797 |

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

## scratch_wd@laptop

### 혼동 쌍 상위 8 (비율 = 정답 클래스 안에서)

| pair | n | rate_in_true_class |
|---|---|---|
| top→jacket | 47 | 0.137 |
| jacket→top | 34 | 0.103 |
| top→dress | 19 | 0.055 |
| dress→top | 15 | 0.043 |
| pants→skirt | 13 | 0.038 |
| skirt→pants | 12 | 0.033 |
| jacket→dress | 11 | 0.033 |
| top→skirt | 10 | 0.029 |

### subcategory 오류율 상위 10 (n≥10)

| class | subcategory | n | err | err_rate | top_wrong_pred |
|---|---|---|---|---|---|
| top | blouses | 68 | 24 | 0.353 | jacket |
| top | shirts | 52 | 18 | 0.346 | jacket |
| top | sleeveless_and_tank_tops | 49 | 15 | 0.306 | dress |
| jacket | waistcoats_and_gilets | 52 | 14 | 0.269 | dress |
| jacket | fur_jackets | 13 | 3 | 0.231 | top |
| top | long_sleeved_tops | 79 | 16 | 0.203 | jacket |
| jacket | casual_jackets | 81 | 16 | 0.198 | top |
| pants | wide-leg_and_palazzo_pants | 56 | 9 | 0.161 | skirt |
| jacket | padded_and_down_jackets | 34 | 5 | 0.147 | top |
| dress | casual_and_day_dresses | 49 | 7 | 0.143 | top |

### 같은 상품 안 예측 불일치 (사진 2장인 상품 중 두 사진의 예측 클래스가 다른 상품)

```
{
 "products_with_2_images": 722,
 "images_in_them": 1444,
 "products_with_mixed_preds": 118,
 "mixed_rate": 0.1634349030470914,
 "all_wrong_products": 35
}
```

## run 간 오답 겹침

| A | B | A_wrong | B_wrong | both_wrong | only_A | only_B |
|---|---|---|---|---|---|---|
| scratch_base@laptop | scratch_wd@laptop | 195 | 203 | 113 | 82 | 90 |