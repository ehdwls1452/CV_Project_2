# 패션 상품 이미지 의류 유형 분류 (ResNet18 Scratch vs Transfer)

패션 상품 이미지를 5개 의류 유형(dress, jacket, pants, skirt, top)으로 분류합니다. 같은 ResNet18로 Scratch 학습과 Transfer Learning을 비교하고, 오분류 분석과 VLM 보조 분석을 거쳐 개선 실험을 한 뒤 최종 모델을 선정합니다.

> 모든 수치는 실제 실행 결과입니다. 의사결정 기록 전체는 `docs/decisions.md`, 결과 파일 위치는 `outputs/analysis/README.md`에 있습니다.

## 목차
1. 목적
2. 데이터
3. EDA
4. 전처리
5. 두 방식의 조건과 비교
6. 오류 분석
7. VLM 분석
8. 개선 실험
9. 최종 모델
10. Test 결과
11. 한계
12. 실행 방법

## 1. 목적

출처 표시: **[문서]** 과제·데이터셋 문서, **[집계]** `metadata.csv` 집계(`docs/data_check.md` 3절), **[가설]** 학습 전 추론. 가설은 이미지를 보기 전에 세운 것입니다. STEP 2 EDA에서 확인한 결과는 3절에 있고, 오류 관련 가설은 STEP 6에서 Val로 검증했습니다(6절).

### 1.1 Target과 활용 목적
- Target: `metadata.csv`의 `target_id`(0~4). 입력은 이미지 한 장뿐이고, `category`·`subcategory`·`product_id`·파일 경로는 입력에 쓰지 않습니다. [문서]
- 활용 목적: 상품 등록 시 카테고리 추천, 잘못 등록된 카테고리의 검수 보조 [문서]

### 1.2 클래스
| id | 클래스 | 일반적 의미 [가설] | 포함된 subcategory [집계] |
|---|---|---|---|
| 0 | dress (원피스) | 상의와 하의가 이어진 한 벌 | casual_and_day, cocktail, gowns, maxi_and_long, mini_and_short, prom_and_formal |
| 1 | jacket (재킷) | 다른 옷 위에 겹쳐 입는 아우터 | blazers_and_suit, casual, denim, fur, leather, padded_and_down, waistcoats_and_gilets |
| 2 | pants (바지) | 다리가 나뉜 하의 | cargo, cropped, full_length, harem, leggings, skinny, straight-leg, wide-leg_and_palazzo |
| 3 | skirt (스커트) | 다리가 나뉘지 않은 하의 | knee_length, maxi, mid_length, mini |
| 4 | top (상의) | 겹쳐 입지 않는 상의 | blouses, long_sleeved_tops, shirts, short_sleeve_tops, sleeveless_and_tank_tops, t-shirts |

- jacket에는 소매가 없는 `waistcoats_and_gilets`(281장)가, pants에는 `leggings`와 `wide-leg_and_palazzo_pants`가 포함됩니다. [집계] 이름상 다른 클래스와 경계가 가까운 유형입니다. [가설]

### 1.3 예상 혼동 관계
| 혼동 쌍 | 출처 | 관련 가능성이 있는 subcategory [가설] |
|---|---|---|
| top ↔ dress | [문서] | blouses, long_sleeved_tops ↔ mini_and_short_dresses |
| pants ↔ skirt | [문서] | wide-leg_and_palazzo_pants ↔ maxi_skirts |
| top ↔ jacket | [문서] | sleeveless_and_tank_tops, shirts ↔ waistcoats_and_gilets, casual_jackets |
| dress ↔ skirt | [가설] | Crop이 부정확해 상반신이 잘린 경우 (데이터셋 안내의 "Crop 부정확 가능"에서 추론) |

### 1.4 중요한 오류
- **특정 클래스를 계속 못 맞히는 오류**를 중요한 오류로 봅니다. 한 카테고리에서 추천과 검수를 쓸 수 없게 만들기 때문입니다. 판정은 Macro F1과 클래스별 Recall로 합니다.
- 어떤 오류를 깊게 분석할지는 STEP 6에서 Val 결과를 보고 정하고, 그 근거를 기록합니다. 분석 후보는 1.3의 혼동 쌍, 사진 조건(잘림·배경·착용 사진), 세부 유형(subcategory)입니다.
- threshold로 예측을 보류하는 방식은 과제 범위 밖이므로, 확신이 낮은 예측의 처리는 한계 절에서만 다룹니다.

### 1.5 평가 지표 (학습 전 확정)
- 핵심: **Macro F1**. 특정 클래스의 저하가 평균에 묻히지 않게 클래스별 성능을 같은 비중으로 반영합니다.
- 보조: Accuracy, 클래스별 Precision/Recall/F1, Confusion Matrix
- 모델 비교·오류 분석·개선 판단은 Validation으로만 하고, Test는 최종 모델 확정 뒤 1회만 평가합니다.

## 2. 데이터

자세한 내용과 재현 방법은 `docs/data_check.md` 1~3절에 있습니다.

### 2.1 출처와 이용 조건
- Fashion200K (Han et al., ICCV 2017)에서 상품 겹침과 중복을 정리하고 일부만 고른 교육용 데이터입니다. [문서]
- 원본 이미지의 이용·재배포 조건에 따라 이 저장소에는 이미지와 데이터셋 사진이 들어간 그림을 올리지 않습니다.

### 2.2 구성
- `metadata.csv`(이미지별 메타데이터, `encoding="utf-8-sig"`), `class_mapping.csv`, `class_counts.csv`, `images/{train,val,test}/*.jpg`
- 클래스별 폴더가 없으므로 `metadata.csv`의 `image_path`와 `target_id`를 읽는 **CSV 기반 Dataset**을 씁니다.
- 정답은 `target_id`(0~4)입니다. `category`, `subcategory`, `product_id`/`group_id`, 파일 경로는 모델 입력에 쓰지 않습니다. `subcategory`는 분석에만 씁니다.

### 2.3 분할별 규모 (제공 분할 그대로 사용)
| 분할 | 이미지 | 상품 |
|---|---|---|
| Train | 8,523 | 4,996 |
| Val | 1,722 | 1,000 |
| Test | 2,597 | 1,499 |

| 클래스 | Train | Val | Test |
|---|---|---|---|
| 0 dress | 1,736 | 346 | 533 |
| 1 jacket | 1,615 | 331 | 502 |
| 2 pants | 1,670 | 340 | 503 |
| 3 skirt | 1,834 | 362 | 558 |
| 4 top | 1,668 | 343 | 501 |

- Test 수치는 `class_counts.csv`에 있는 개수를 그대로 인용한 것입니다.
- 상품 수는 클래스마다 train 약 1,000개, val 200개, test 약 300개입니다. train/val 기준으로 상품당 이미지는 1~2장입니다(2장인 상품 4,249개, 1장인 상품 1,747개).

### 2.4 점검 결과 [집계]
- 파일 누락, `image_id` 중복, 경로 폴더와 `split` 불일치: 모두 0건 (test 포함 메타데이터 무결성 점검)
- `product_id`/`group_id`가 여러 분할에 걸친 경우: 0건. 상품 단위로 분할되어 있습니다(`group_id`와 `product_id`는 1:1). 같은 착용 모델이나 브랜드가 분할을 넘나드는지는 보장되지 않고, ID가 달라도 같은 상품으로 추정되는 이미지가 있습니다. 대응 없이 한계로 둡니다(4.1절).
- Val은 모두 Fashion200K 원본 train에서 분리됐습니다. train/val 이미지는 모두 이미 Crop된 상태입니다(`crop_applied=1`).

### 2.5 Test 격리
- Test는 최종 모델을 확정하기 전까지 봉인합니다. EDA, 학습, 튜닝, 오류 분석, VLM 분석에 쓰지 않습니다.
- 최종 평가는 `scripts/final_test.py`에서 1회만 합니다. 데이터 로딩 함수(`src/data.py`)는 기본값으로 train/val만 반환합니다.

## 3. EDA

train/val 10,245장만 사용했습니다. 자세한 수치와 그림 경로는 `docs/data_check.md` 4절에 있습니다. 재현: `python -m scripts.eda`

- 채널은 전부 RGB이고, 클래스 불균형은 이미지 수 기준 최대/최소 1.136(train)입니다. 클래스별 상품 수는 같습니다.
- 종횡비(w/h) 중앙값이 클래스마다 크게 다릅니다: pants 0.41, dress 0.44, skirt 0.63, jacket 0.69, top 0.71. maxi_skirts(0.445)는 pants와 비슷합니다.
- 배경은 거의 모두 밝은 단색의 스튜디오 배경입니다. 착용 사진이 많고(표본 60장 중 31장), 착용 사진에는 대상 외 의류가 함께 찍힌 경우가 있습니다. [육안, 표본]
- Crop으로 길이 정보가 잘린 skirt·top 이미지, 거의 흰 이미지 1장, 라벨 확인 후보가 있습니다. → STEP 3 품질 점검(4.1절)
- 1.3절의 혼동 쌍 중 세 쌍은 표본 육안 비교(subcategory별 10장)에서 가설을 기각할 근거를 찾지 못했습니다. 확인된 것은 아니었고, STEP 6에서 Val로 확인했습니다(6.1절). pants↔skirt(와이드 팬츠 ↔ 맥시스커트)가 가장 비슷해 보였고, dress↔skirt는 판단을 보류했습니다.
- 이 관찰에서 나온 오류 가설(종횡비 단서, 다중 의류, 길이 잘림, 밝기 단서)은 STEP 6에서 Val로 검증했습니다(6.4·6.5절, `docs/decisions.md` 2026-12-03).

![class-wise size distribution](outputs/figures/eda_size_by_class.png)

## 4. 전처리

train/val만 사용했습니다. 자세한 수치는 `docs/data_check.md` 5절, 결정과 근거는 `docs/decisions.md` 2026-12-03 기록에 있습니다. 데이터셋 사진이 들어간 그리드는 저장소에 올리지 않습니다.

### 4.1 데이터 품질 점검
| 항목 | 결과 | 처리 |
|---|---|---|
| 손상(디코딩 실패·크기 불일치) | 0건 | – |
| 완전 중복(MD5) | 0건 | – |
| 거의 단색 이미지 | 1장 (train skirt, 거의 흰색) | 그대로 둠 |
| 저대비(표준편차 < 15) | 117장 (train 102, val 15). 대부분 흰 배경 위의 흰색·연한 옷 [육안] | 손상이 아니라 어려운 사례로 보고 그대로 둠. val 15장의 오류율은 6.5절 |
| 라벨 경계 사례 | dress 3장 (train). 상·하의처럼 보이기도 함 | 2인 육안 판정 "판단하기 어려움". 라벨 오류로 확정하지 않고 그대로 둠 |
| ID가 다른 거의 같은 사진 | val↔train 3쌍(판단 보류 1쌍), val의 0.2% | 그대로 둠. STEP 6 해석에 참고 |

- 제공된 라벨과 분할은 바꾸지 않습니다. 이미지를 제외하거나 학습 데이터를 줄이지 않습니다.
- dress에는 겉모습 기준의 정의가 없습니다. 라벨은 판매 카테고리일 가능성이 높습니다(추정). 1.2절의 정의는 가설입니다.
- ID가 다른 유사 이미지는 ImageNet ResNet18 임베딩의 코사인 유사도로 찾았습니다. 같은 `product_id`인 두 사진의 유사도(중앙값 0.887)가 가장 가까운 다른 상품(0.904)보다 낮습니다. 그래서 이 방법으로는 **거의 같은 사진만** 찾을 수 있고, 다른 각도로 찍은 같은 옷이나 색상 변형은 구분되지 않습니다.
- 사람·브랜드 교차는 메타데이터에 정보가 없고 분할도 바꿀 수 없어서 검토하지 않았습니다. 이 두 가지 때문에 Val·Test 성능은 새 상품에 대한 성능보다 다소 낙관적일 수 있습니다(11절 한계).

### 4.2 입력 전처리 (`src/transforms.py`)
| | Train | Val / Test |
|---|---|---|
| 증강 | `RandomHorizontalFlip(0.5)`, `ColorJitter(밝기·대비·채도 0.1, hue 0)` | 없음 |
| 크기 조정 | 비율 유지 Resize(긴 변 224) + 가운데 **흰색 Padding** → 224×224 | 같음 |
| 정규화 | ImageNet mean/std (`ResNet18_Weights.DEFAULT`에서 값만 가져옴) | 같음 |

- `weights.transforms()`의 CenterCrop은 쓰지 않습니다. 세로로 긴 이미지(종횡비 중앙값 0.57)의 위아래를 약 50% 잘라 밑단·목선이 사라지기 때문입니다.
- 증강은 Padding보다 먼저 적용합니다. 반대로 하면 ColorJitter가 흰 여백의 색까지 바꿉니다.
- 검증: 무작위 200장의 출력은 모두 3×224×224이고, 증강 후에도 Padding 영역 최솟값이 255입니다. train/val 전수에서 `ResizePad` 출력의 내용 영역이 원본 전체 축소본과 다른(잘린) 이미지는 0장입니다(CenterCrop을 넣는 음성 대조에서는 전부 검출). 그리드에서도 밑단·목선·발목이 남은 것을 확인했습니다[육안].
- Dataset(`src/dataset.py`)은 `(이미지, target_id)`만 반환합니다. test 행이 있으면 `allow_test=True`일 때만 만들어집니다.

### 4.3 Padding 색: 흰색
Padding이 맞닿는 이미지 가장자리의 밝기(L, 0~255)는 중앙값 215.6입니다. 각 후보 색과 가장자리의 밝기 차이는 다음과 같습니다.

| 후보 | 밝기 차이 중앙값 | 차이 ≥ 100인 이미지 |
|---|---|---|
| **흰색 (255)** | **39.4** | **6.5%** |
| ImageNet mean 회색 | 98.6 | 48.0% |
| 검정 (0) | 215.6 | 99.2% |

- 검정·회색은 이미지 폭을 드러내는 세로 경계선을 만들어, 종횡비가 지름길 단서가 될 위험(H1)을 키울 수 있습니다. 배경이 순백은 아니지만 대부분 밝아서, 흰색이 경계가 가장 덜 도드라집니다.
- **색마다 학습해서 Val 점수로 고르지 않았습니다.**
  - 종횡비 단서는 val에서도 통하므로, 점수가 높은 색이 지름길을 더 쓰는 색일 수 있습니다.
  - 색에 따른 차이가 seed 노이즈보다 작을 가능성이 큽니다.
  - Scratch와 Transfer를 비교하려면 기준 전처리를 먼저 고정해야 합니다.
- 한계: Padding의 폭(= 종횡비)은 색과 관계없이 남습니다(Padding 비율 pants 0.57, dress 0.55, top 0.29). H1은 STEP 6에서 지지되었고(6.5절), STEP 8에서 크기 조정 방식을 단일 요인 실험으로 비교했습니다(8.1절, Padding 유지).

## 5. 두 방식의 조건과 비교

모든 수치는 Val(1,722장) 기준입니다. 결정 과정은 `docs/decisions.md` 2026-12-03~04 기록에, 표 원본은 `outputs/analysis/`(안내: `outputs/analysis/README.md`)에 있습니다.

### 5.1 공통 조건
| 항목 | 값 |
|---|---|
| 모델 | ResNet18, 출력층 5개 클래스 |
| 전처리·증강 | 4.2절과 같음 (모든 run 동일) |
| 학습 | Adam, batch 32, 최대 30 epoch, seed 42, fp32, cudnn deterministic, early stopping 없음 |
| best 선택 | Val Macro F1이 가장 높은 epoch |
| 환경 | Python 3.14.7, torch 2.11.0+cu128 (`requirements.txt`) |

- 실험 기기가 두 대입니다(노트북 RTX 5060 Laptop 8GB, 데스크탑 RTX 4070 SUPER 12GB). 설정은 8GB 기준으로 정해 두 기기에 똑같이 쓰고, **시간은 같은 기기에서 잰 run끼리만 비교합니다.** 학습 효율은 기기와 무관한 학습 파라미터 수와 수렴 epoch로 해석합니다.
- 최대 epoch 30은 노트북 실측(epoch당 약 13s, 30 epoch 약 7분)을 보고 정했습니다.

### 5.2 Scratch (STEP 4)
- `resnet18(weights=None)` 전체 학습, lr 1e-3. 학습 파라미터 11,179,077개.
- 조건 변경 1회: 기준 run에서 Train loss는 내려가는데 Val loss가 오르는 과적합을 보고 `weight_decay` 0 → 1e-4를 시험했습니다. 같은 노트북에서 돌린 쌍입니다.

| run (노트북) | best epoch | Val Macro F1 | Val Acc | Val loss 최저 (epoch) / 마지막 |
|---|---|---|---|---|
| scratch_base | 23 | **0.8848** | 0.8868 | 0.356 (21) / 0.494 |
| scratch_wd (1e-4) | 25 | 0.8804 | 0.8821 | 0.333 (26) / 0.406 |

- weight decay는 Val loss 상승을 줄였지만 Macro F1은 오르지 않았습니다. 차이 0.004는 epoch 간 흔들림(표준편차 0.02~0.03)보다 작습니다. Scratch 대표는 `scratch_base`로 둡니다.
- 같은 설정을 데스크탑(Python 3.12)에서 돌린 초기 run은 0.8901이었습니다. 기기·환경이 달라도 0.005 정도는 차이가 난다는 참고값입니다.

### 5.3 Transfer (STEP 5)
- `ResNet18_Weights.DEFAULT`로 FE / Partial(`layer4`) / Full을 모두 돌렸습니다(데스크탑). Partial·Full은 학습률을 fc 1e-3, backbone 1e-4로 나눴습니다.
- FE는 `requires_grad=False`에 더해 고정한 층의 BN을 eval로 두었고, 학습 후 `running_mean`이 바뀌지 않았음을 확인했습니다(Partial은 `layer4`만, Full은 전부 변경).

| run (데스크탑) | 학습 파라미터 | best epoch | 수렴 epoch | Val Macro F1 | Val Acc | Train−Val Acc |
|---|---|---|---|---|---|---|
| FE | 2,565 | 14 | 5 | 0.8803 | 0.8810 | 0.011 |
| Partial | 8,396,293 | 15 | 4 | 0.9333 | 0.9338 | 0.055 |
| **Full** | 11,179,077 | 30 | 4 | **0.9415** | **0.9419** | 0.054 |

- 수렴 epoch: Val F1이 최고값 −0.01 안에 처음 들어간 epoch입니다.
- **Full을 Transfer 대표로 골랐습니다.** Macro F1이 가장 높고, 16~30 epoch 평균(Full 0.930, Partial 0.923)과 클래스 5개 모두에서 일관되게 높으며, Val loss가 덜 올랐습니다(마지막 0.283 vs Partial 0.506). 학습 파라미터 수가 Scratch와 같아 비교하기도 좋습니다.
- **seed 반복 (3 seed, 데스크탑):** Full 0.9414 ± 0.0012, Partial 0.9371 ± 0.0038. best F1 범위는 겹치지만, 16~30 epoch 평균은 Full 세 run이 모두 Partial 세 run보다 높고 seed 간 흔들림도 작아서 **Full 선택을 유지**합니다. seed 42 한 번의 차이(0.008)는 평균 차이(0.004)보다 컸습니다. 표: `outputs/analysis/step5_seeds/seed_groups.md`
- 한계: FE와 Partial/Full 사이에는 학습 범위와 backbone 학습률이 함께 다르므로 차이를 학습 범위 하나로 설명하지 않습니다.

### 5.4 Scratch vs Transfer Full (STEP 6)
| | Scratch (노트북) | Transfer Full (데스크탑) |
|---|---|---|
| 학습 파라미터 | 11,179,077 | 11,179,077 |
| 수렴 epoch | 21 | **4** |
| Val Macro F1 | 0.8848 | **0.9415** |
| Val Accuracy | 0.8868 | **0.9419** |
| Train−Val Acc (best) | 0.072 | 0.054 |
| 오답 | 195장 | 100장 |

| 클래스별 F1 | dress | jacket | pants | skirt | top |
|---|---|---|---|---|---|
| Scratch | 0.912 | 0.835 | 0.951 | 0.930 | 0.797 |
| Transfer Full | 0.948 | 0.928 | 0.969 | 0.961 | 0.902 |

![Scratch vs Transfer Full 학습 곡선](outputs/figures/step6_final_curves.png)

- **예측 성능**: 다섯 클래스 모두 Full이 높고, 차이는 jacket(+0.093)과 top(+0.105)에서 큽니다.
- **학습 효율**: 학습 파라미터 수는 같고, Full은 4 epoch 만에 수렴했습니다(Scratch 21). 두 run은 기기가 달라 시간은 비교하지 않습니다.
- **과적합**: Scratch는 21~23 epoch 이후 Val loss가 오르고 F1이 떨어졌습니다(마지막 0.852). Full은 Train loss가 0.015까지 내려가고 Val loss가 1 epoch 최저(0.230) 이후 0.27~0.45 사이를 오르내렸지만, Val F1은 3 epoch 이후 0.908~0.942 사이에서 흔들릴 뿐 내려가는 추세가 없었습니다(마지막 5 epoch 평균 0.930). loss로는 오답에 대한 과신 신호가 있지만, 분류 성능이 나빠지는 과적합은 30 epoch 안에서 보이지 않습니다(`outputs/analysis/step6_final/overfit_check.csv`).
- 판단: Transfer Full이 예측 성능과 학습 효율 모두에서 낫습니다. 두 run은 기기·backbone 학습률이 다르고 seed 반복이 없어서 0.057 차이를 전부 사전학습 가중치 효과로 단정하지는 않습니다. 다만 기기 간 차이(0.005)보다 훨씬 크므로 결론은 유지합니다.

## 6. 오류 분석

Val만 썼습니다. 오분류 그리드는 사진이 들어가므로 저장소에 올리지 않았습니다(`outputs/runs/<run_id>/samples/`).

### 6.1 혼동 쌍
| 정답 → 예측 | Scratch | Transfer Full |
|---|---|---|
| top → jacket | 52 | 16 |
| jacket → top | 30 | 20 |
| top → dress | 19 | 15 |
| pants → skirt | 16 | 14 |
| dress → top | 12 | 10 |
| jacket → dress | 12 | 3 |

- Transfer가 주로 줄인 것은 **상의↔재킷 경계**입니다. **길이(상의↔원피스)와 실루엣(와이드 팬츠↔스커트) 혼동은 두 방식 모두에 남아 있습니다.** 1.3절의 예상 혼동 쌍 세 개가 모두 나타났고, dress↔skirt는 Full에서 dress→skirt 3건, skirt→dress 1건으로 적었습니다(Scratch 4건, 7건).
- Full 오답 100장 중 60장은 Scratch도 틀렸습니다.

### 6.2 세부 유형 (subcategory, Full, 10장 이상)
- 오류율이 높은 유형: shirts 23%(→jacket), wide-leg_and_palazzo_pants 18%(→skirt), casual_jackets 15%(→top), sleeveless_and_tank_tops 14%(→dress)
- Scratch에서 높던 fur_jackets 46%, blouses 34%, waistcoats 27%는 Full에서 15%, 12%, 10%로 줄었습니다.
- 유형별 이미지가 13~81장이라 비율의 불확실성이 큽니다.

### 6.3 같은 상품의 다른 사진
- 사진이 2장인 Val 상품 722개 중 두 사진의 예측이 다른 상품은 Scratch 121개(16.8%), Full 67개(9.3%)입니다.
- **Full 오답 100장 중 65장은 같은 상품의 다른 사진은 맞혔습니다.** (나머지: 같은 상품 사진이 모두 틀림 22장, 사진이 1장뿐인 상품 13장. 처음에는 69장으로 적었다가 정정, `docs/decisions.md` 2026-12-05 기록) 그래서 오류가 "상품 종류"보다 **사진 단위 조건(구도, 잘림, 보이는 범위)**에서 생긴다는 가설을 세웠습니다.

### 6.4 사진 조건별 오류율
- 방법: Val 385장(두 run 중 하나라도 틀린 235장 + 둘 다 맞힌 사진 중 클래스별 30장)에 조건 태그를 붙였습니다. 하위 에이전트 3개가 정답·예측을 모른 채 나눠 붙였고, 공통 20장의 3명 일치율은 cut 0.85, worn 0.90, other_garment 0.90입니다. 정답 표본에 가중치를 두어 Val 전체 오류율로 추정했습니다. 태그는 분석에만 쓰고 모델 입력이나 라벨로 쓰지 않습니다.

| 조건 | 추정 장수 | Full 오류율 | Scratch 오류율 |
|---|---|---|---|
| 잘림 있음 | 283 | **0.162** | **0.243** |
| 잘림 없음 | 1,439 | 0.038 | 0.088 |
| 착용 사진 | 1,135 | 0.053 | 0.123 |
| 상품 단독 | 587 | 0.068 | 0.094 |
| 다른 옷이 보임 | 546 | 0.051 | 0.117 |
| 다른 옷 없음 | 1,176 | 0.061 | 0.111 |

- **잘림**: 다섯 클래스 모두, 두 모델 모두에서 잘린 사진의 오류율이 더 높았습니다. 잘림 비율이 클래스마다 달라서(top 0.30 ~ pants 0.04) 클래스 안에서 다시 나눠 봤고, 그래도 방향이 같았습니다.
- **다른 옷**: 전체로는 차이가 거의 없지만, jacket은 다른 옷이 **안 보일 때** 오류율이 높았습니다(Full 0.172 vs 0.050). 받쳐 입은 상의가 "겉옷"이라는 단서가 된다는 가설을 세웠습니다(검증하지 않음).
- **착용 여부**: 두 모델에서 방향이 일정하지 않고 차이도 작습니다.
- **배경**: 복잡한 배경이 3장뿐이라 분석할 수 없었습니다.
- 한계: 385장 표본의 추정치이고, 클래스별 칸은 13~92장입니다. cut은 일치율이 가장 낮은 태그입니다. 검토는 Claude 판단 위주라 사람 기준과의 일치는 확인하지 못했습니다.

### 6.5 정리
- 오류와 가장 분명하게 관련된 조건은 **잘림·근접 사진**입니다. 6.3(같은 상품의 다른 사진은 맞힘)과 그리드 관찰(옷의 일부만 보이는 근접 사진이 확신도 1.00 근처로 틀림)이 같은 방향입니다.
- **종횡비(H1)는 지지됩니다.** 틀린 사진의 49~60%는 종횡비가 정답 클래스의 Train 중앙값보다 모델이 잘못 고른 클래스의 중앙값에 더 가까웠습니다. 맞힌 사진에서 같은 비교(정답 클래스 vs 2순위 예측 클래스)를 하면 이 비율은 28~29%입니다. 즉 **종횡비가 경쟁 클래스의 전형적인 값과 비슷한 사진일수록 그 클래스로 틀리는 경향**이 있습니다(예: dress 중앙값 0.435, top 0.711이므로 종횡비 0.65인 dress는 top으로 틀리기 쉬움). 잘리지 않은 사진만 봐도 같았습니다(Full 0.519 vs 0.230). 클래스 안에서도 넓은 dress·pants, 좁은 top처럼 다른 클래스 쪽으로 벗어난 사진의 오류율이 높았습니다. 다만 종횡비는 실루엣에서 나오는 정당한 정보이기도 해서, Padding 폭을 지름길로 쓰는 것인지 실루엣이 실제로 비슷한 것인지는 구분하지 못했습니다.
- **밝기(H4)는 약하게 지지됩니다.** 밝은 jacket(Full 오류율 0.145)과 어두운 top(0.157)이 각 클래스의 다른 구간(0.04~0.06)보다 많이 틀렸습니다. 예측 클래스 쪽 비율(52~58%)은 기준선(42~43%)보다 높지만 차이가 종횡비보다 작습니다.
- **저대비 Val 15장**은 Scratch 4장, Full 6장이 틀렸습니다(Val 전체 오류율 0.113, 0.058). 표본이 작아 판단을 보류합니다.
- 결과: `outputs/analysis/step6_hypotheses/`, 재현: `python -m scripts.hypothesis_check` (자세한 내용은 `docs/decisions.md` 2026-12-04 기록)
- 그리드에 거의 같은 사진이 두 번 나온 경우가 있어, 오답 수가 사진 수만큼 부풀 수 있습니다. 상의처럼 보이는 dress 사례가 있지만 사진이 잘린 결과일 수 있어 라벨 오류로 판단하지 않았습니다.

## 7. VLM 분석

VLM 결과는 **가설 도출용**이고, Ground Truth나 확정된 원인으로 쓰지 않습니다.

### 7.1 방법
- 대상: Val 38장. Transfer Full 기준 클래스별 오답 최대 6장(확신도 높은 3 + margin 작은 3, skirt는 오답 4장뿐)과 정답 대조 2장입니다.
- 모델: OpenAI Responses API + Pydantic 선택지형 스키마. 정답·예측 라벨, 파일 이름, subcategory는 보내지 않았습니다.
- 질문 항목: 가장 큰 의류, 밑단 위치, 다리 분리·폭, 앞트임, 깃, 겹쳐 입음, 소매, 잘린 부위, 착용 여부, 배경. STEP 6 가설(잘림, 겹쳐 입음, 길이, 실루엣)을 확인하도록 골랐습니다.
- 데이터 이용 조건: Fashion200K 저장소에는 Apache-2.0만 명시되어 있고, 이미지에도 적용되는지와 외부 서비스 전송 조건은 확인하지 못했습니다. 그래서 범위를 Val 38장으로 제한했고, Test는 보내지 않았습니다.
- 프롬프트·스키마: `outputs/analysis/step7/prompt.txt` / 결과 표: `outputs/analysis/step7/vlm_table.csv`

### 7.2 신뢰도 확인
- 호출 38건 모두 성공했습니다(API 오류·파싱 실패·거부 0건).
- 같은 질문 반복(5장): 가장 큰 의류·밑단 위치·겹쳐 입음·다리 폭은 5/5 같았고, 착용·다리 분리·앞트임·잘린 부위는 4/5, 배경은 3/5였습니다.
- 사람 대조: Claude가 이미지를 보고 VLM 답을 대조했고, 사용자가 검토해 확정했습니다. 가장 큰 의류는 맞음 31 / 모호 6 / 틀림 1, 밑단 위치는 맞음 36 / 틀림 1 / 모호 1입니다.

### 7.3 관찰과 가설
| 관찰 | 연결되는 가설 |
|---|---|
| 밑단이 안 보임: 오답 14/28, 정답 대조 1/10 | 6.4의 "잘린 사진에서 오류가 많다"와 같은 방향. 근접 사진 2장은 VLM도 의류 종류를 unknown으로 답함 |
| VLM도 모델 예측과 같은 의류로 본 오답 4장 (짧은 겉옷→top, 큘롯→skirt, 긴 시스루 상의→dress, 긴 셔츠→dress) | 외형만으로는 경계가 모호한 사례. 라벨 오류로 판단하지 않음 |
| 와이드 팬츠→skirt 2장: VLM은 다리 분리 yes, 폭 wide로 답함 | 넓은 폭이 스커트 실루엣과 비슷하고 다리 사이 간격이 좁게 보임 |
| 잘린 부위 "있음": 오답 19/28, 정답 6/10 | 분류와 상관없는 부위(허리선 등)도 잘림으로 답해서 이 필드만으로는 오답을 가르지 못함. 밑단 위치가 더 잘 구분함 |
| jacket 오답 6장의 겹쳐 입음: yes 2, unknown 3, no 1 | 표본이 작아 6.4의 jacket 가설을 확인도 반박도 못함 |

- 판단: VLM 결과는 STEP 6의 주된 가설(**잘리거나 근접한 사진에서 길이·실루엣 정보가 없어 틀린다**)과 같은 방향입니다. 38장 표본이므로 확정된 원인으로 쓰지 않습니다. 외형이 모호한 4장은 개선으로 줄이기 어려운 오류로 따로 봅니다.
- STEP 8 후보: 잘린·근접 사진에 대한 대응(단일 요인 실험). → 8.2절에서 약한 Crop 증강으로 시험했습니다.

## 8. 개선 실험

### 8.1 크기 조정 방식: 비율 유지 + Padding vs 강제 Resize
- **관찰:** 오답의 절반가량이 정답보다 예측 클래스 쪽 종횡비를 가졌습니다(6.5절, H1).
- **가설:** Padding 여백의 폭(= 종횡비)을 모델이 지름길로 쓴다면, 여백을 없앴을 때 종횡비가 특이한 사진(넓은 dress·pants, 좁은 top)의 오류가 줄 것이다.
- **실험:** Transfer Full에서 크기 조정 방식 하나만 224×224 강제 Resize로 바꿨습니다(`configs/transfer_full_square.json`). 기준 run도 같은 노트북 RTX 5060 Laptop에서 다시 돌려 같은 기기 쌍으로 비교했습니다. 강제 Resize는 짧은 변을 가장 심한 경우 약 5배까지 늘립니다(train/val 중 2.5배 넘게 늘어나는 이미지 18%, pants 중앙값 기준 약 2.5배).

| run (노트북) | Val Macro F1 | Val Acc | 16~30 epoch F1 평균 | 수렴 epoch | 오답 | 전체 시간 |
|---|---|---|---|---|---|---|
| 기준 (Padding) | 0.9410 | 0.9413 | 0.9333 ± 0.0042 | 5 | 101 | 7.6분 |
| 강제 Resize | 0.9424 | 0.9425 | 0.9327 ± 0.0057 | 10 | 99 | 7.6분 |

| 클래스별 F1 | dress | jacket | pants | skirt | top |
|---|---|---|---|---|---|
| 기준 | 0.951 | 0.917 | 0.973 | 0.960 | 0.903 |
| 강제 Resize | 0.956 | 0.928 | 0.973 | 0.953 | 0.901 |

- **결과:**
  - 전체·클래스별 차이는 run 간 변동보다 작습니다. 두 run의 오답 중 54장만 겹쳐서, 같은 설정이라도 틀리는 사진이 꽤 바뀝니다.
  - 오답이 예측 클래스 쪽 종횡비를 갖는 비율은 0.525에서 0.404로 줄었습니다. 그러나 오류가 몰리던 구간의 오답 수는 줄지 않았습니다(넓은 dress 11→13, 넓은 pants 9→9). 오답은 다른 사진으로 옮겨 갔습니다(넓은 top→jacket 5→10).
- **판단:**
  - 여백 폭 지름길이 오류의 주된 원인이라는 가설은 지지되지 않았습니다. 종횡비가 특이한 사진은 실루엣과 보이는 범위 때문에 어려운 것으로 봅니다(단정하지 않음).
  - 성능이 같으므로 옷 모양을 보존하는 **비율 유지 + Padding을 유지**합니다. 이 실험은 성능을 개선하지 못했지만, H1의 원인을 좁혔다는 점에서 기록합니다.
- **seed 반복 (3 seed, 노트북):** Padding 0.9413 ± 0.0016, 강제 Resize 0.9405 ± 0.0021로 범위가 겹칩니다. seed 42에서는 강제 Resize가 높았지만 평균은 Padding이 조금 높습니다. "성능은 같다"는 판단과 Padding 유지는 그대로입니다. 표: `outputs/analysis/step8_resize_seeds/seed_groups.md`
- 한계: 강제 Resize에서도 찌그러진 정도로 종횡비가 일부 남습니다.

### 8.2 잘린·근접 사진 대응: 약한 Crop 증강
- **관찰:** 잘린 사진(cut=1)의 오류율이 다섯 클래스 모두에서 높았고(6.4절), VLM에서도 밑단이 안 보이는 사진이 오답에 몰렸습니다(7절).
- **가설:** 학습 때 약간 확대된 사진을 보여주면 부분 단서를 더 쓰게 되어, 잘린 사진의 오류가 줄 것이다.
- **실험:** Transfer Full의 Train 증강에 약한 Crop 하나를 추가했습니다(`configs/transfer_full_crop.json`). 종횡비를 유지한 채 면적의 85~100%를 무작위 위치에서 잘라낸 뒤 ResizePad를 거칩니다. 규칙상 상한(scale ≥ 0.85)이고, 그리드로 밑단·소매가 남는지 먼저 확인했습니다(`scripts/crop_check.py`). run 1회의 변동이 커서 **두 기기에서 1회씩** 돌려 같은 기기의 기준 run과 비교했습니다.

| 쌍 | run | Val Macro F1 | 16~30 epoch F1 평균 | 오답 | jacket→top | 잘린 사진 오류율 (가중 추정) |
|---|---|---|---|---|---|---|
| 노트북 RTX 5060 Laptop | 기준 | 0.9410 | 0.9333 ± 0.0042 | 101 | 26 | 0.109 |
| 노트북 RTX 5060 Laptop | 약한 Crop | 0.9369 | 0.9273 ± 0.0053 | 108 | 39 | 0.123 |
| 데스크탑 RTX 4070 SUPER | 기준 | 0.9415 | 0.9296 ± 0.0073 | 100 | 20 | 0.162 |
| 데스크탑 RTX 4070 SUPER | 약한 Crop | 0.9369 | 0.9274 ± 0.0063 | 108 | 32 | 0.166 |

- **결과:** 두 기기 모두 Macro F1이 0.004~0.005 낮아졌고, 잘린 사진의 오류는 줄지 않았습니다(노트북 고정 집합 cut=1 오답 31→35). 두 기기에서 같은 방향으로 나타난 변화는 jacket→top 증가입니다.
- **판단:** 가설은 지지되지 않았습니다. 다만 규칙상 확대 강도가 약해서 "이 강도로는 효과 없음"까지만 말합니다. **약한 Crop은 채택하지 않고 기본 증강을 유지**합니다. jacket→top 증가는 가장자리가 잘리며 겉옷 단서가 줄었기 때문일 수 있다는 가설만 남깁니다(확인하지 않음).
- seed 반복 결과(8.1절, 5.3절)로 보면 같은 Full 설정의 seed 간 표준편차는 0.0012~0.0016입니다. 두 기기 모두에서 나온 −0.004~−0.005는 그 3배쯤이라 "약간 나빠졌을 가능성"이 더 그럴듯합니다.
- 한계: 기기마다 run 1회, seed 하나입니다. 잘림 태그는 표본 385장이고, 데스크탑 쌍은 기준 run이 표본을 뽑은 run이라 가중 추정만 썼습니다.

### 8.3 STEP 8 추가 분석: 과적합 완화·강건성·오분류
데이터의 기본 성능이 높아서(Full 3 seed Macro F1 약 0.941), 팀은 성능보다 **과적합 완화, 강건성 검사, 오분류 분석**에 집중하기로 했습니다. 아래는 그 빈칸을 채우려고 STEP 9 전에 추가한 분석입니다. 강의 밖 기법(Val 변형 평가, SLIC, ECE, Grad-CAM)은 사용자 승인 후 `lecture_notes/규칙.md`에 이유와 한계를 적고 분석 도구로만 썼습니다. 기록은 `docs/decisions.md`의 "STEP 8 추가 분석" 항목, 결과 위치는 `outputs/analysis/README.md`에 있습니다.

#### 8.3.1 과적합 완화: Full + weight decay 1e-4
- **관찰:** Full은 Train loss 0.015까지 내려가고 Val loss가 1 epoch 이후 올라, 확신도 높은 오답(과신)이 많았습니다.
- **가설:** weight decay를 넣으면 과신이 줄어 Val loss와 ECE가 나아지고, Macro F1은 크게 바뀌지 않는다.
- **실험:** `weight_decay` 0 → 1e-4 하나만 바꿔 데스크탑에서 seed 42·43·44로 학습하고, 같은 기기의 기존 Full 3 seed와 seed끼리 짝지어 비교했습니다. **결과를 보기 전에 교체 조건을 정했습니다**: ① Macro F1 평균 ≥ 기준 평균 − 2 × 표준편차(0.9390), ② best epoch Val loss가 3쌍 모두 낮음, ③ ECE(15구간)가 3쌍 모두 낮음. 모두 만족하면 최종 모델을 weight decay seed 42로 바꿉니다.

| 조건 (데스크탑, 3 seed) | Macro F1 | best epoch Val loss (s42 / s43 / s44) | ECE (s42 / s43 / s44) | 확신 ≥ 0.95 오답 (평균) |
|---|---|---|---|---|
| Full | 0.9414 ± 0.0012 | 0.283 / 0.261 / 0.344 | 0.037 / 0.037 / 0.046 | 48.3 |
| Full + wd 1e-4 | 0.9393 ± 0.0037 | 0.324 / 0.239 / 0.257 | 0.046 / 0.036 / 0.037 | 45.3 |

- **결과:** ①만 만족(0.9393 ≥ 0.9390)했고, ②·③은 seed 42에서 오히려 나빠져 만족하지 못했습니다. seed 44의 큰 개선은 best epoch가 30 → 15로 당겨진 것과 겹칩니다.
- **판단:** **최종 모델을 바꾸지 않습니다.** 이 강도·방식(Adam의 L2형)의 weight decay로는 Full의 과신이 일관되게 줄지 않았습니다. 사전학습 가중치에서 시작하고 backbone 학습률이 작아 효과가 약했을 가능성이 있습니다(확인하지 않음).

#### 8.3.2 STEP 8 실험의 과적합 지표 (사후 분석)
과적합을 평가 기준으로 삼은 것은 8.1·8.2의 결과를 본 뒤이므로 사후 분석이고, 결정은 바꾸지 않습니다(`outputs/analysis/step8_overfit_posthoc/`).
- 강제 Resize(노트북 3 seed)는 Padding보다 best epoch Val loss(0.31~0.32 vs 0.24~0.26), Train−Val 차이, ECE가 3 seed 모두 조금 높았습니다. Padding 유지와 같은 방향의 근거입니다.
- 약한 Crop(두 기기 각 1 seed)은 Train loss를 올렸지만(덜 외움) Val loss·Train−Val 차이는 나아지지 않았고, ECE와 확신 높은 오답은 두 기기 모두 늘었습니다.

#### 8.3.3 6 run 모두 틀린 사진
Full 6 run(두 기기 × 3 seed)이 모두 틀린 사진은 24장(Val의 1.4%)이고, 한 run이라도 틀린 사진은 236장입니다(`outputs/analysis/step8_always_wrong/`).
- 늘 틀리는 사진은 확신도가 높고(틀린 run 평균 top1 확률 0.94 vs 0.81), STEP 6 라벨 오류 후보 44장 중 16장, STEP 7 "사람도 모호" 4장 중 2장과 겹칩니다. 혼동 쌍 구성은 일부만 틀린 사진과 비슷합니다.
- 유형(육안, 가설용)은 두 갈래입니다: **근접·일부만 보이는 사진 11장**(dress 상반신, 바지 허리, 원단 확대 — dress·pants의 늘 틀림은 전부 이 유형)과 **겉모습이 다른 클래스 쪽인 경계 의류 10장**(무늬 재킷·조끼·셔츠형 재킷 → top, 주머니 셔츠·니트 → jacket, 긴 상의 → dress).
- 판단: 학습 설정 변경으로 줄이기 어려운 오류로 봅니다. 근접 사진은 입력에 정보가 없고, 경계 의류는 라벨 기준(판매 카테고리로 추정) 자체와 관련될 수 있습니다. 오분류만으로 라벨 오류를 확정하지 않습니다.

#### 8.3.4 Grad-CAM: jacket ↔ top
노트북 Full seed 42(최종 후보와 설정은 같고 run은 다름)의 `layer4` 마지막 블록으로 오답·정답 각 8장을 봤습니다(`outputs/analysis/step8_gradcam/`, 그림은 Git 제외).
- CAM 질량 중 Padding에 실린 비율(0.12~0.17)은 Padding 면적(0.22~0.40)보다 작아, 주목은 주로 옷 위에 있습니다.
- **jacket→top 오답 8장 중 5장이 재킷 뒷모습**이었고(블라인드 시점 태그 기준, 8.3.6절. 처음에는 정답·예측을 보고 7장으로 셌으나 정정), jacket 정답은 대부분 앞모습으로 CAM이 칼라·앞여밈에 있었습니다. top→jacket 오답은 칼라·단추 여밈·가슴 주머니가 있는 셔츠가 많았습니다.
- 가설: 모델은 칼라·앞여밈을 jacket의 단서로 쓰며, 그 단서가 없는 재킷 뒷모습에서 틀린다. 이 가설은 8.3.6절에서 앞/뒷모습 블라인드 태깅으로 확인했습니다. 8장씩이고 주목 영역은 원인의 증거가 아니므로 단정하지 않습니다.

#### 8.3.5 강건성: Val 변형 검사 (분석 전용)
학습된 모델에 Val을 일부러 바꿔 넣고 Macro F1 변화와 예측이 바뀐 비율을 봤습니다(`scripts/robustness_check.py`, `outputs/analysis/step8_robust_desktop/`). **모델 선택에는 쓰지 않았습니다.** 변형 강도는 확인 그리드를 보고 정했고, SLIC은 실루엣까지 무너뜨리지 않는 200·800개로 정했습니다.

| 변형 (데스크탑 Full 3 seed) | Macro F1 Δ | 예측 바뀐 비율 | 가장 많이 늘어난 혼동 |
|---|---|---|---|
| 좌우 반전 | −0.006 | 3.1% | (기준선) |
| 밝기 ×0.8 / ×1.2 | −0.008 / −0.021 | 1.9% / 3.3% | pants→skirt |
| 밝기 ×0.6 / ×1.4 | −0.024 / −0.046 | 4.2% / 6.3% | top→jacket / skirt↔pants |
| 가운데 Crop 0.85 | −0.038 | 6.2% | dress→top·skirt, jacket→top |
| 회전 ±5° / ±10° | −0.025~−0.028 / −0.053~−0.055 | 5~9% | jacket→top, 여러 클래스→skirt |
| Grayscale | −0.055 | 8.2% | top→jacket, dress→jacket·top |
| SLIC 세밀 / 거친 | −0.039 / **−0.095** | 6.5% / 13.0% | **jacket→top (+65)** |

- 학습 증강에 있는 좌우 반전에도 예측의 3%가 바뀌므로, 이 정도를 기본 흔들림으로 봅니다.
- 무늬·작은 구조를 지우는 SLIC, 회색조, 10° 회전에서 크게 떨어지고, 하락은 주로 **jacket·top·dress(상체 의류)**에서 나옵니다. pants는 회색조에도 거의 그대로였습니다. 오류 분석의 주된 혼동과 같은 곳입니다.
- 가장자리 8%만 잘라도 dress가 가장 크게 떨어져(F1 −0.068), "길이 정보가 사라지면 틀린다"는 6.4절 가설과 같은 방향입니다.
- SLIC은 무늬와 함께 단추·칼라 같은 작은 구조도 지우므로, "질감 의존"과 "작은 구조 단서 의존"을 구분하지 못합니다.
- weight decay 모델도 하락 폭이 seed 변동 수준에서 비슷해, 강건성을 높였다고 보지 않습니다. 노트북 Full 3 seed와의 차이도 0.01 안입니다.

#### 8.3.6 jacket·top 앞/뒷모습 (블라인드 태깅)
Grad-CAM 사례가 8장뿐이라, Val jacket·top 674장 전부에 시점 태그(front/back/side/detail)를 붙였습니다. 태깅은 하위 에이전트 3개가 **정답·예측·클래스를 모른 채** 번호만 있는 시트를 보고 했습니다(`scripts/view_check.py`, `outputs/analysis/step8_view/`). 공통 20장에서는 3명이 모두 일치했습니다(쉬운 front가 16장이라 일치율이 높게 나왔을 수 있음).

| Full 6 run 평균 | front | back | 
|---|---|---|
| jacket 오류율 (장수) | 0.058 (260) | **0.139** (54) |
| jacket→top 비율 | 0.050 | **0.139** |
| top 오류율 (장수) | 0.098 (236) | 0.069 (85) |
| top→jacket 비율 | 0.057 | 0.035 |

- jacket은 뒷모습에서 오류율이 약 2.4배이고, 늘어난 오답은 거의 모두 top입니다. jacket→top 오답의 약 1/3이 jacket 사진의 16%인 뒷모습에서 나옵니다.
- top은 뒷모습에서 더 나빠지지 않았습니다. 뒷모습 자체보다 **jacket을 구분하는 앞여밈·라펠 단서가 사라지는 것**과 관련 있다는 해석과 맞습니다.
- side·detail(8~15장)과 6 run 모두 틀린 사진(1~6장)은 표본이 작아 판단하지 않습니다. Train 시점 분포는 보지 않았습니다.
- 블라인드 태그로 다시 보면 Grad-CAM의 jacket→top 8장은 back 5장, front 3장입니다(8.3.4의 "7장"은 정답을 보고 판단한 값).
- 태그는 하위 에이전트 판단이고 사람 검토는 일부만 했습니다. 분석에만 쓰고 모델·설정은 바꾸지 않았습니다.

#### 8.3.7 label smoothing 0.1 (데스크탑 3 seed 쌍)
weight decay로 과신이 줄지 않아, 정답 확률을 1로 밀지 않는 label smoothing 0.1을 Full에 넣었습니다(Train 손실에만 적용, Val loss는 일반 CE). 교체 조건은 실험 전에 정했습니다(`outputs/analysis/step8_ls/`).

| 데스크탑 3 seed 평균 | Full | + label smoothing |
|---|---|---|
| Macro F1 | 0.9414 | **0.9464** (3쌍 모두 높음) |
| best epoch Val loss | 0.296 | **0.241** (3쌍 모두 낮음) |
| ECE | 0.040 | 0.076 (3쌍 모두 **나쁨**) |
| 확신 ≥ 0.95 오답 | 48.3 | **1.0** |
| jacket→top / top→jacket | 22.0 / 17.7 | 14.3 / 20.7 |

- F1, Val loss, 과신 오답은 좋아졌지만 맞힌 예측의 확신도까지 0.98 → 0.88로 내려가 **과소 확신**이 되었고, ECE는 오히려 나빠졌습니다.
- 미리 정한 조건 3개 중 ECE를 만족하지 못해 **최종 모델은 바꾸지 않았습니다**. 결과를 본 뒤 조건을 바꾸지 않았습니다.

#### 8.3.8 회전 ±10° + Grayscale 증강 (노트북 3 seed 쌍)
변형 검사(8.3.5)에서 약했던 회전·회색조를 학습 증강에 넣었습니다. 두 요인을 함께 넣었으므로 원인을 하나로 돌리지 않습니다(`outputs/analysis/step8_rotgray/`, `step8_robust_rotgray/`).

| 노트북 3 seed 평균 | Full | + 회전·Gray |
|---|---|---|
| 깨끗한 Val Macro F1 | 0.9412 | 0.9356 (3쌍 모두 낮음, 기준 0.9381 미달) |
| best epoch Val loss | 0.251 | 0.322 |
| Δ 회전 ±10° / Grayscale (학습에 넣은 변형) | −0.048 / −0.056 | **−0.007 / −0.019** |
| Δ SLIC 거친 / Crop 0.85 / 밝기 ×1.4 (넣지 않은 변형) | −0.109 / −0.034 / −0.049 | −0.124 / −0.032 / −0.047 |

- 학습에서 본 회전·회색조에는 강해졌지만, 보지 않은 변형에서는 3 seed 모두 나아진 것이 없었습니다(0/4). "일반적인 강건성"이 좋아졌다고 보지 않습니다.
- 깨끗한 Val 성능이 낮아져 미리 정한 조건을 만족하지 못했으므로 **최종 모델은 바꾸지 않았습니다**.

#### 8.3.9 label smoothing 0.05 (데스크탑 3 seed 쌍)
0.1에서 과소 확신으로 ECE가 나빠져, 0과 0.1의 중간값 **0.05 하나만** 추가로 시험했습니다. 0.1 결과를 본 뒤 정한 실험이라 값을 여러 개 넣지 않았고, 교체 조건은 앞과 같은 세 조건을 그대로 썼습니다(`outputs/analysis/step8_ls005/`).

| seed | Macro F1 (Full → LS 0.05) | best epoch Val loss | ECE | 확신 ≥ 0.95 오답 |
|---|---|---|---|---|
| 42 | 0.9415 → 0.9461 | 0.283 → 0.210 | 0.0370 → **0.0392** | 44 → 5 |
| 43 | 0.9424 → 0.9418 | 0.261 → 0.212 | 0.0371 → 0.0301 | 45 → 15 |
| 44 | 0.9402 → 0.9506 | 0.344 → 0.200 | 0.0460 → 0.0440 | 56 → 4 |

- ① Macro F1 평균 0.9462, ② Val loss 3쌍 모두 낮음은 만족했지만, ③ ECE는 seed 42에서 0.002 높아 만족하지 못했습니다. **최종 모델은 바꾸지 않았습니다.**
- ECE는 Full과 비슷한 수준(평균 0.038 vs 0.040)으로 돌아왔지만 방향은 여전히 약한 과소 확신입니다(평균 확신도 0.91, Accuracy 0.94~0.95). 클래스별 F1은 top(+0.014)·jacket(+0.008)이 올랐고 pants·skirt는 거의 같았습니다.
- seed 42의 차이는 seed 간 변동보다 작아 "보정이 나빠졌다"는 근거는 아닙니다. 그래도 결과를 본 뒤 조건을 바꾸지 않았습니다. **성능이 더 좋은 설정을 미리 정한 기준 때문에 채택하지 않은 사례**이고, Val에 맞춘 선택을 막기 위한 비용으로 받아들였습니다.

### 8.4 개선 실험 정리

| 실험 | 겨냥한 관찰 | 비교 | Val Macro F1 | 결정 |
|---|---|---|---|---|
| 강제 Resize | 종횡비 지름길(H1) | 노트북 3 seed 쌍 | 0.9405 vs 0.9413 | 미채택 (같은 성능, 과신 약간 큼) |
| 약한 Crop | 잘린·근접 사진 | 두 기기 각 1쌍 | −0.004~−0.005 | 미채택 (잘린 사진 오류 그대로, jacket→top 증가) |
| weight decay 1e-4 | Full의 과신 | 데스크탑 3 seed 쌍 | 0.9393 vs 0.9414 | 미채택 (조건 ②③ 불만족) |
| label smoothing 0.1 | Full의 과신 | 데스크탑 3 seed 쌍 | **0.9464** vs 0.9414 | 미채택 (과소 확신, ECE 악화) |
| label smoothing 0.05 | 0.1의 과소 확신 | 데스크탑 3 seed 쌍 | **0.9462** vs 0.9414 | 미채택 (ECE 조건, seed 42) |
| 회전 + Grayscale | 변형 강건성 | 노트북 3 seed 쌍 | 0.9356 vs 0.9412 | 미채택 (깨끗한 Val 기준 미달) |

- 여섯 실험 모두 학습 조건 하나(회전+Grayscale만 둘)를 바꿔 같은 기기의 기준 run과 비교했고, 3 seed 실험의 교체 조건은 결과를 보기 전에 정했습니다.
- 성능은 0.94 근처에서 거의 움직이지 않았습니다. 남은 오류의 중심은 **정보가 없는 근접·잘린 사진**과 **겉모습이 경계에 있는 jacket↔top·top↔dress 의류**이고(8.3.3), 학습 설정 변경으로 줄이기 어려운 종류로 봅니다.
- label smoothing은 F1·Val loss·과신 오답을 분명히 개선했습니다. 보정(ECE)까지 기준으로 삼지 않았다면 채택했을 설정입니다.

## 9. 최종 모델

**Transfer Learning, Full Fine-tuning, seed 42** (`outputs/runs/20261204-112616_transfer_full_desktop/`)

| 항목 | 값 |
|---|---|
| backbone | `resnet18(weights=ResNet18_Weights.DEFAULT)`, 출력층 5개 클래스, 전체 층 학습 |
| 학습 가능한 파라미터 | 11,179,077 |
| 최적화 | Adam, fc lr 1e-3 / backbone lr 1e-4, weight decay 0, batch 32, 30 epoch (early stopping 없음) |
| 전처리 | 비율 유지 Resize(긴 변 224) + 흰색 Padding, ImageNet mean/std |
| Train 증강 | HorizontalFlip 0.5, ColorJitter(밝기·대비·채도 0.1) |
| 체크포인트 | Val Macro F1 최고 epoch(30)의 `best.pt` (Git 제외), SHA256 `954ccb1f8cded6d9b97fe27e5bd187baaaff1330b8dd36e7efd6717a12c1f910` |
| 환경 | NVIDIA GeForce RTX 4070 SUPER, Python 3.14.7, torch 2.11.0+cu128, torchvision 0.26.0+cu128 |
| Val | Macro F1 **0.9415**, Accuracy 0.9419 |

**선정 근거 (모두 Val 기준)**
- **Scratch 대비:** Macro F1 0.9415 vs 0.8848로, 다섯 클래스 모두 높고 jacket(+0.093)·top(+0.105) 차이가 큽니다. 학습 파라미터 수는 같고 수렴 epoch는 4 vs 21입니다(5.4절). 두 run은 기기와 backbone 학습률이 달라 차이 전부를 사전학습 가중치 효과로 단정하지 않지만, 차이가 기기 간 변동(0.005 안팎)보다 훨씬 큽니다.
- **Transfer 방식:** FE 0.8803, Partial 0.9333, Full 0.9415. seed 3개 반복에서도 Full 0.9414 ± 0.0012, Partial 0.9371 ± 0.0038로, Full이 평균이 약간 높고 seed에 덜 흔들립니다(5.3절).
- **개선 실험:** 여섯 실험 모두 미리 정한 판단 기준에서 기준 설정보다 낫다고 볼 수 없었거나, 교체 조건을 만족하지 못했습니다(8.4절).
- **seed 선택:** 같은 설정 3 seed 중 Val이 가장 높은 seed(43)를 고르지 않고, 실험 전에 대표 run으로 정한 seed 42를 그대로 썼습니다. Val에 맞춘 선택을 피하기 위해서입니다.
- **효율:** 학습 가능한 파라미터는 Partial(8.4M)보다 많지만 같은 기기에서 epoch 시간 차이는 없었고(약 8초), 4 epoch 만에 최고값 −0.01 안에 들어옵니다.

## 10. Test 결과

최종 모델을 확정한 뒤, 사용자가 해제를 지시한 시점에 `scripts/final_test.py`로 **1회만** 평가했습니다(2026-12-05, 데스크탑 RTX 4070 SUPER). 스크립트는 체크포인트 SHA256을 확인하고, 결과 폴더(`outputs/final_test/`)가 있으면 다시 실행되지 않습니다. 결과를 본 뒤 재튜닝하거나 모델을 바꾸지 않았고, Test 이미지는 열지 않았습니다.

| 지표 | Val (1,722장, best 선택에 사용) | **Test (2,597장)** |
|---|---|---|
| Macro F1 | 0.9415 | **0.9308** |
| Accuracy | 0.9419 | **0.9315** |
| CE loss | 0.2832 | 0.3102 |
| 오답 | 100 (5.8%) | 178 (6.9%) |
| 확신 ≥ 0.95 오답 비율 | 44% | 42% |

| 클래스 (Test 장수) | Test Precision | Test Recall | F1 (Val → Test) |
|---|---|---|---|
| dress (533) | 0.947 | 0.934 | 0.948 → 0.941 |
| jacket (502) | 0.924 | **0.873** | 0.928 → **0.898** |
| pants (503) | 0.974 | 0.976 | 0.969 → 0.975 |
| skirt (558) | 0.940 | 0.962 | 0.961 → 0.951 |
| top (501) | 0.872 | 0.908 | 0.902 → 0.890 |

Test Confusion Matrix (행: 정답, 열: 예측. 그림은 `outputs/final_test/confusion_matrix.png`)

| | dress | jacket | pants | skirt | top |
|---|---|---|---|---|---|
| **dress** | 498 | 8 | 2 | 12 | 13 |
| **jacket** | 10 | 438 | 0 | 7 | **47** |
| **pants** | 0 | 0 | 491 | 10 | 2 |
| **skirt** | 5 | 0 | 11 | 537 | 5 |
| **top** | 13 | **28** | 0 | 5 | 455 |

- **Val과의 차이:** Test Macro F1은 Val보다 0.011 낮습니다. best epoch를 Val로 골랐으므로 Val 점수가 낙관적으로 치우칠 수 있다고 미리 적어 둔 범위입니다(STEP 6 과적합 점검). 이 run의 Val 16~30 epoch 평균(0.930)과 거의 같습니다.
- **오류 패턴은 Val과 같습니다.** 가장 약한 클래스는 jacket이고, 가장 큰 혼동은 jacket→top(정답 jacket의 9.4%, Val 6.0%)과 top→jacket(5.6%, Val 4.7%)입니다. Val 분석(재킷 뒷모습, 칼라·여밈 단서, 8.3.4·8.3.6절)에서 본 경계 문제가 Test에서도 가장 크게 나타났습니다. 다른 혼동 칸은 10장 안팎이라 방향을 해석하지 않습니다.
- **과신도 그대로입니다.** 오답의 42%가 확신도 0.95 이상이므로, 확신도만으로 검수 대상을 고르면 오답의 상당수를 놓칩니다.
- Scratch와 다른 후보는 Test로 평가하지 않았습니다. Scratch vs Transfer 비교는 Val 결과(5.4절)로만 합니다.

## 11. 한계

**데이터**
- **분할 간 유사 상품:** ID가 다른데 같은 상품으로 보이는 사진이 val에 3~4장 확인됐고, 다른 각도의 같은 옷이나 색상 변형은 찾을 방법이 없습니다. 사람·브랜드 단위 교차도 확인하지 않았습니다. 그래서 Val·Test 성능은 처음 보는 상품에 대한 성능보다 낙관적일 수 있습니다(4.1절).
- **라벨 기준:** 라벨은 판매 카테고리일 가능성이 높아, 겉모습과 어긋나는 사진(긴 상의 → dress, 셔츠형 재킷 등)이 오류인지 기준 차이인지 구분할 수 없습니다. 오분류만으로 라벨 오류를 확정하지 않았습니다.
- **촬영 조건:** Val은 거의 단색 배경의 상품·착용 사진입니다. 회전·회색조·강한 밝기 변화가 있는 사진에서는 성능이 떨어집니다(8.3.5절, 10° 회전 −0.05, 회색조 −0.055). 복잡한 배경은 Val에 거의 없어 확인하지 못했습니다.

**실험 설계**
- **반복 수:** 조건마다 seed 3개(약한 Crop은 1개)라 표준편차 추정이 거칩니다.
- **기기:** 두 기기를 썼으므로 비교는 같은 기기 쌍으로만 했습니다. Scratch 대표(노트북)와 Transfer Full 대표(데스크탑)는 기기가 달라 시간은 비교하지 않았습니다. 같은 Full 설정 3 seed의 기기 간 평균 차이는 0.0001이었습니다.
- **조건 동시 변경:** Scratch·FE와 Partial·Full은 backbone 학습률(1e-4)도 다르고, 회전+Grayscale은 두 요인을 함께 바꿨습니다. 이 차이는 하나의 원인으로 돌리지 않았습니다.
- **선택 편향:** label smoothing 0.05와 STEP 8 추가 분석은 앞선 Val 결과를 본 뒤 정했습니다. 교체 조건을 미리 고정해 줄였지만 없애지는 못했습니다.
- **best epoch:** 최종 run의 best가 마지막 epoch(30)라 더 학습할 여지가 있었을 수 있습니다. 최대 epoch는 고정 조건이라 늘리지 않았습니다.

**분석 도구**
- **태그:** 조건·시점 태그는 하위 에이전트 판단이고 사람 검토는 일부만 했습니다(cut 태그 3명 일치율 0.85).
- **VLM:** 38장 표본이고 결과는 가설 도출용입니다. 이미지 이용 조건이 명시되지 않은 상태에서 Val 이미지를 외부 API로 보냈습니다.
- **Grad-CAM:** 7×7 해상도, 그룹당 8장이고, 최종 모델과 설정은 같지만 다른 run입니다. 주목 영역은 원인의 증거가 아닙니다.
- **확신도 활용:** threshold로 예측을 보류하는 방식은 범위 밖이라 쓰지 않았습니다(1.4절). 최종 모델은 Test 오답의 42%가 확신도 0.95 이상이므로, 확신도가 낮은 예측만 사람이 검수하는 방식으로는 오답의 절반 가까이를 놓칩니다. label smoothing은 이 과신을 줄였지만 보정 조건 때문에 채택하지 않았습니다(8.3.7·8.3.9절).
- **ECE:** 최상위 확신 구간(0.93~1.0)에 Val이 몰려 있어(Full 90% 이상, LS 0.05 약 70%) 상위 구간 몇 장의 차이에 크게 흔들립니다.

**향후 과제**
- Train의 jacket 앞/뒷모습 분포를 확인해 "뒷모습 재킷이 Train에 적어서 틀린다"는 설명을 검증
- 회전과 Grayscale을 나눠 깨끗한 Val 하락의 원인 분리
- label smoothing의 과소 확신을 temperature scaling 같은 사후 보정과 비교 (강의 범위 밖, 승인 필요)

## 12. 실행 방법

데이터셋은 저장소에 포함되지 않습니다 (Fashion200K 이용 조건). `fashion_dataset/`을 저장소 루트에 두세요.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.check_metadata
```

모든 스크립트는 저장소 루트에서 실행하고, train/val만 읽습니다(`scripts.final_test`의 Test 평가만 예외). 사진이 들어간 그림은 `outputs/samples/`와 `outputs/runs/<run_id>/samples/`(Git 제외)에 저장됩니다.

| 스크립트 | 내용 | STEP |
|---|---|---|
| `scripts.check_metadata` | 메타데이터 요약 (분할·상품·크기) | 1 |
| `scripts.eda` | EDA 수치와 그리드 | 2 |
| `scripts.quality_check` | 손상·완전 중복·저대비 점검 | 3 |
| `scripts.padding_check` | Padding 색 근거 (가장자리 밝기) | 3 |
| `scripts.preprocess_check` | 전처리·증강 검증과 그리드 | 3 |
| `scripts.similarity_check` | 임베딩 유사도 점검 (GPU 권장) | 3 |
| `scripts.train` | 학습. 결과는 `outputs/runs/<run_id>/` | 4, 5 |
| `scripts.hypothesis_check` | 종횡비·밝기·저대비 가설 확인 (H1, H4) | 6 |
| `scripts.resize_examples` | 크기 조정 방식 예시 그리드 (사진 포함, Git 제외) | 8 |
| `scripts.crop_check` | 약한 Crop 확인 그리드 (사진 포함, Git 제외) | 8 |
| `scripts.cut_compare` | 잘림 태그 기준 run 비교 (고정 집합·가중 추정) | 8 |
| `scripts.seed_summary` | seed 반복 run의 평균 ± 표준편차 요약 | 5, 8 |
| `scripts.analyze_val` | run 비교, 오분류 사례, 조건 태깅·조건별 오류율. 결과는 `outputs/analysis/<tag>/` | 6 |
| `scripts.vlm_analyze` | VLM 대상 선정, 호출, 결과 표 (`.env`에 `OPENAI_API_KEY`, `VLM_MODEL` 필요) | 7 |
| `scripts.robustness_check` | Val 변형 강건성 검사 (분석 전용, GPU 권장, `--grid`로 확인 그리드) | 8 추가 |
| `scripts.overfit_check` | Val loss·Train−Val 차이·ECE·확신 높은 오답, reliability diagram | 8 추가 |
| `scripts.always_wrong` | 여러 run이 모두 틀린 사진 분석 | 8 추가 |
| `scripts.gradcam` | Grad-CAM (jacket↔top 사례, 그림은 Git 제외) | 8 추가 |
| `scripts.robust_compare` | 변형 검사 결과를 기준 run과 seed 쌍으로 비교 | 8 추가 |
| `scripts.view_check` | jacket·top 시점 태깅 시트(`sheets`)와 시점별 오류율(`analyze`) | 8 추가 |
| `scripts.final_test` | 최종 체크포인트 평가. 기본은 Val 점검(`--split val`), Test는 확인 문구가 있을 때 1회만 | 9 |

```powershell
.\.venv\Scripts\python.exe -m scripts.similarity_check
```

STEP 4~6 재현 예시 (`<run_dir>`은 `outputs/runs/` 아래 생성된 폴더):

```powershell
.\.venv\Scripts\python.exe -m scripts.train --config configs/scratch_base.json
```

```powershell
.\.venv\Scripts\python.exe -m scripts.train --config configs/transfer_full.json
```

```powershell
.\.venv\Scripts\python.exe -m scripts.analyze_val compare --runs <scratch_run_dir> <full_run_dir> --tag step6_final
```

최종 체크포인트 점검 (`best.pt`는 Git 제외입니다. 다시 학습한 체크포인트는 SHA256이 달라 스크립트가 멈춥니다):

```powershell
.\.venv\Scripts\python.exe -m scripts.final_test --split val
```

나머지 옵션(조건 태깅, VLM 단계별 실행)은 각 스크립트 맨 위 설명에 있습니다.
