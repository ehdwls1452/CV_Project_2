# 패션 상품 이미지 기반 의류 유형 분류

ResNet18로 **Scratch 학습과 Transfer Learning을 비교**하고, 오류 분석과 VLM 분석에서 세운 가설을 개선 실험으로 검증해 최종 모델을 선정한 프로젝트입니다.

| 항목 | 내용 |
|---|---|
| 과제 | 상품 이미지 1장 → 5개 의류 유형 분류 (dress · jacket · pants · skirt · top) |
| 모델 | ResNet18 (Scratch: `weights=None` / Transfer: `ResNet18_Weights.DEFAULT`) |
| 핵심 지표 | Validation Macro F1 (학습 전에 결정) |
| 최종 모델 | 실험 A: Partial FT(layer2~4) + Label Smoothing 0.2 + Dropout 0.3 |
| 최종 성능 | Val Macro F1 0.9545 (같은 설정 seed 3개 평균 0.9492 ± 0.0056) → **Test Macro F1 0.9435** (Accuracy 0.9438) |
| 발표 자료 | [`docs/presentation.pptx`](docs/presentation.pptx) |

---

## 1. 문제 정의와 평가 기준

| 항목 | 내용 |
|---|---|
| 분류 대상 | 판매자가 등록한 상품 이미지 1장 → 원피스 · 재킷 · 바지 · 스커트 · 상의 |
| 활용 | 상품 등록 시 카테고리 추천, 잘못 등록된 카테고리 검수 보조 |
| 중요 오류 | 형태가 비슷한 유형 간 혼동: 긴 상의 ↔ 원피스, 와이드 팬츠 ↔ 스커트, 아우터형 상의 ↔ 재킷 |
| 핵심 지표 | **Validation Macro F1**: 어느 유형을 틀려도 똑같이 오등록이므로 5개 클래스를 같은 비중으로 평가. 클래스별 Precision · Recall · F1과 Confusion Matrix를 함께 확인 |

## 2. 데이터

| 항목 | 값 |
|---|---|
| 이미지 / 상품 | 12,842장 / 7,495개 (상품당 1~2장) |
| 세부 유형 | 31개 |
| 분할 (제공 분할 유지) | Train 8,523 · Val 1,722 · Test 2,597 |

| 클래스 | Train | Val | Test | 합계 | 세로/가로 중앙값 |
|---|---:|---:|---:|---:|---:|
| dress | 1,736 | 346 | 533 | 2,615 | 2.28 |
| jacket | 1,615 | 331 | 502 | 2,448 | 1.45 |
| pants | 1,670 | 340 | 503 | 2,513 | 2.46 |
| skirt | 1,834 | 362 | 558 | 2,754 | 1.57 |
| top | 1,668 | 343 | 501 | 2,512 | 1.41 |

![클래스별 실제 이미지](experiments/C_full-ft_minimal_ensemble/figures/eda_class_samples.png)

- 모든 이미지가 옷 영역만 잘라낸 사진이며, **95.6%가 세로로 긴 사진**(세로/가로 중앙값 1.75)
- 클래스 불균형은 작음 (2,448 ~ 2,754장)

### 데이터 품질과 누수 점검
| 항목 | 방법 | 결과 |
|---|---|---|
| 상품 단위 누수 | 같은 상품(`group_id`)이 2개 이상 분할에 있는지 | **0건** (학습 코드에서 assert로 확인) |
| 손상·빈 이미지 | 파일 열기, 픽셀 값 검사 | 빈 이미지 1장 → Train에서 제외 |
| 중복·유사 이미지 | 해시, ImageNet 특징 거리 | 같은 상품 사진끼리 유사도(0.887)가 다른 상품(0.904)보다 낮아, 특징 거리로는 거의 같은 사진만 찾을 수 있음 |

## 3. 전처리

![늘리기·패딩·자르기 비교](experiments/C_full-ft_minimal_ensemble/figures/preprocess_resize_compare.png)

| 적용 | 이유 |
|---|---|
| 제공 분할 유지 | 상품 단위로 이미 분리되어 있음 (누수 0) |
| 비율 유지 패딩 → 224×224 | 늘리면 바지·원피스가 찌그러지고, 자르면 밑단·기장이 사라짐. 클래스를 가르는 단서가 기장과 실루엣 |
| ImageNet 정규화 | 사전학습 조건과 동일, Scratch에도 같게 적용 |
| 증강은 Train에만 | Val·Test는 같은 평가용 전처리 |

## 4. 진행 방식: 4개 실험

같은 데이터·분할·지표로 4개 실험을 나눠 수행하고, 같은 Validation 기준으로 비교해 최종 모델을 선정했습니다.

| 실험 | 기본 설정 | 폴더 |
|---|---|---|
| A (최종) | Partial FT(layer2~4), 배경색 패딩, 좌우 반전 → Label Smoothing · Dropout 튜닝 | **저장소 최상위** (`01~07` 노트북, `results/`, `figures/`) |
| B | Full FT, Cosine 스케줄러, batch 64, 좌우 반전 + ColorJitter → 부분 보기 증강 | `experiments/B_full-ft_cosine/` |
| C | Full FT, 흰색 패딩, **증강·튜닝 없는 최소 baseline** → 하나씩 추가 + 앙상블 분석 | `experiments/C_full-ft_minimal_ensemble/` |
| D | Full FT, 좌우 반전 + ColorJitter → Label Smoothing · 증강 비교 | `experiments/D_full-ft_flip_colorjitter/` |

## 5. Scratch vs Transfer Learning

### 전략별 Val Macro F1
| 실험 | Scratch | Feature Extraction | Partial (layer4) | Partial (layer2~4) | Full FT |
|---|---:|---:|---:|---:|---:|
| A (seed 1) | 0.887 | 0.882 | 0.935 | 0.941 | 0.939 |
| B (seed 1) | 0.857 | 0.867 | 0.934 | - | 0.946 |
| C (seed 3) | 0.863 | 0.880 | 0.931 | - | 0.939 |
| D (seed 3) | 0.885 | 0.880 | 0.937 | - | 0.941 |

- 4개 실험 모두 **Transfer Learning이 Scratch보다 약 +0.05**
- Feature Extraction은 Scratch와 비슷 → 고정된 사전학습 특징만으로는 부족
- backbone을 많이 학습할수록 상승. Partial(layer2~4)과 Full의 차이는 seed 흔들림 수준

### 초기 가설과 검증
- 가설: 옷 사진은 ImageNet과 비슷하고 데이터가 적으므로 Feature Extraction이 유리할 것
- 결과: **불일치**. scratch → FE +0.017, FE → partial +0.051, partial → full +0.008 (실험 C, seed 3개) → 사전학습 특징은 쓸모 있지만, 옷에 맞게 backbone을 고칠수록 좋아짐

### 성능과 학습 효율 (실험 C, seed 42·7·2024, 30 epoch 고정, RTX 5060 Laptop 8GB)
| 전략 | Accuracy | Macro F1 | 학습 파라미터 | 초/epoch | best epoch | best까지 |
|---|---:|---:|---:|---:|---:|---:|
| scratch | 0.864 | 0.863 ± 0.002 | 11.18M (100%) | 21.0 | 18.7 | 6.5분 |
| fe | 0.880 | 0.880 ± 0.004 | 2,565 (0.02%) | 11.4 | 12.3 | 2.3분 |
| fe_mlp | 0.887 | 0.887 ± 0.004 | 132,613 (1.2%) | 11.5 | 18.7 | 3.6분 |
| partial_ft | 0.932 | 0.931 ± 0.002 | 8.40M (75.1%) | 13.1 | 25.0 | 5.5분 |
| full_ft | 0.939 | 0.939 ± 0.003 | 11.18M (100%) | 20.7 | 15.7 | 5.4분 |

- 판정 기준(실험 전에 결정): 평균 차이 > seed 표준편차일 때만 "더 좋다"
- epoch당 시간은 학습 범위를 따라감. partial은 full의 63% 시간에 F1 0.008 차이

### 학습 곡선
- Scratch: 15 epoch 이후 Val Loss 급등·출렁임 → 과적합 + 불안정
- FE: Train 0.23 · Val 0.37에서 정체 → 과소적합
- Partial·Full: Train Loss가 2~3 epoch에 거의 0, Val Loss는 1~3 epoch 최저 후 상승, F1은 0.92~0.94 유지 → 손실 기준 조기 과적합(과신)

## 6. 튜닝

| 학습 방식 | 변경 | Val Macro F1 | 판단 |
|---|---|---|---|
| Scratch (B) | 학습률 고정 → Cosine | 0.857 → 0.893 | 개선 |
| Scratch (D) | weight decay 추가 | 0.885 → 0.881 | 차이 없음 |
| FE head (C) | fc 1층 → fc 2층(512→256→5) | 0.880 → 0.887 (±0.004) | 개선 |
| Full FT (C) | 학습률 고정 → Cosine 주기 30 | 0.9362 → 0.9412 ± 0.0063 | 개선 (일찍 멈춘 seed는 효과 없음) |
| Full FT (C) | 학습률 고정 → Cosine 주기 15 | 0.9362 → 0.9422 ± 0.0026 | 개선, seed 편차도 감소 |
| Partial (A) | Label Smoothing 0 / 0.1 / 0.2 / 0.3 | 0.9409 / 0.9462 / 0.9492 / 0.9441 | 0.2 채택 |

Full FT(C)는 Early Stopping(Val Macro F1, patience 7) 적용, seed 3개.

## 7. 오류 분석

| 오류 쌍 (Val, 실험 C, seed 42) | scratch | fe | partial | full |
|---|---:|---:|---:|---:|
| top ↔ jacket | 96 | 64 | 47 | 38 |
| top ↔ dress | 43 | 45 | 25 | 21 |
| pants → skirt | 27 | 25 | 16 | 10 |
| 주요 3쌍 비중 | 70% | 68% | 75% | 73% |

![재킷인데 상의로 틀린 사진](experiments/C_full-ft_minimal_ensemble/figures/err_matched_wrong_jacket_top.png)

- 전략과 상관없이 같은 세 쌍이 오류의 68~75%, top이 항상 가장 약함
- jacket→top 오답은 **뒷모습이라 앞여밈이 안 보이거나 얇은 캐주얼 재킷**이 많음
- Recall 하위 세부 유형: shirts 0.73 · wide-leg 0.77 · long-sleeved 0.79 · blouses 0.81

## 8. VLM 분석

| 설정 | 내용 |
|---|---|
| 모델 | `gpt-5.6-luna` (OpenAI API) |
| 대상 | Val, 혼동 4방향 × (틀린 사진 10장 + 같은 세부 유형의 맞힌 사진 10장) |
| 방식 | 정답·예측을 숨긴 채 체크리스트(JSON)로 답하게 함 |

| 틀린 사진 (그룹별 10장) | VLM = 정답 | VLM = 모델 예측 | 다른 클래스 |
|---|---:|---:|---:|
| top → jacket | 9 | 1 | 0 |
| jacket → top | 8 | 1 | 1 |
| pants → skirt | 7 | 3 | 0 |
| top → dress | 2 | 7 | 1 |
| 합계 40장 | 26 (65%) | 12 (30%) | 2 |

| 틀린 사진에만 많은 특징 | 틀림 | 맞힘 |
|---|---:|---:|
| jacket→top · 뒷모습 | 0.70 | 0.30 |
| jacket→top · 앞여밈 보임 | 0.30 | 0.70 |
| jacket→top · 두껍고 구조적인 소재 | 0.60 | 0.90 |
| top→jacket · 소매 있음 | 1.00 | 0.50 |
| pants→skirt · 옷 전체가 보임 | 0.30 | 0.60 |

- top↔jacket, pants→skirt: 단서는 사진에 있는데 모델이 놓침 → 개선 대상
- top→dress: VLM도 원피스로 판단(7/10) → 사진만으로 애매하거나 라벨 의심 → 개선 대상에서 제외 (모델·VLM 판단만으로 라벨 오류를 확정하지 않음)
- 한계: 가슴 컷아웃을 "앞여밈"으로 답한 사례, 그룹당 10장. VLM 설명은 원인 확정이 아닌 가설에만 사용

## 9. 개선 실험

### 실험 A~D의 개선 결과 비교 (같은 Val, 각 실험 기준 대비)
| 방법 | 결과 | 판단 |
|---|---|---|
| Label Smoothing | D 0.941 → 0.946 (3 seed 모두 상승) · A 0.941 → 0.949 · C 0.936 → 0.943 | **3개 실험 모두 효과** |
| Cosine 스케줄러 | B baseline에 사용 · C +0.006 (seed 편차 감소) | 효과 |
| Dropout 0.3 | A의 LS 0.2에 추가: 3 seed 평균 +0.001 | 차이 없음 |
| Crop 증강 | D −0.004 (jacket→top 증가) · A aspect crop 0.9435 < 0.9545 | 악화 |
| 회전 + 흑백 | D −0.006 | 악화 |
| Weight Decay | D 0.9393 vs 0.9414 · B 0.9405 | 차이 없음 |
| Random Erasing · 오버샘플링 · Focal | A 0.946 · B 0.942 / 0.945 | 차이 없음 |
| 부분 보기 증강 | B +0.003 (seed 흔들림 0.005 이내) | 차이 없음 |

**공통 결론:** 효과가 있었던 것은 애매한 사진에 대한 과신과 학습의 흔들림을 줄이는 방법(Label Smoothing, Cosine)뿐. 입력을 바꾸는 방법(Crop, 회전, 지우기)은 기장·실루엣 단서를 지워 오히려 떨어짐. 4개 실험 모두 0.94~0.95에서 멈춤 → 한계는 모델보다 데이터의 경계 사례.

### 개선 실험 상세 (실험 C, 한 번에 하나만 변경, seed 3개)
| 실험 | 근거 (관찰) | Val Macro F1 | base 대비 | 판정 |
|---|---|---:|---:|---|
| base (full_ft, 증강 없음) | | 0.9362 ± 0.0035 | | |
| 해상도 224 → 288 | 04 VLM: 단서가 작은 디테일 | 0.9386 ± 0.0027 | +0.0023 | 차이 없음 (jacket→top 33 → 24, pants→skirt 9 → 22) |
| 좌우 뒤집기 | 조기 과적합 | 0.9325 ± 0.0022 | −0.0037 | 악화 |
| Label Smoothing 0.1 | 과신: Val Loss↑, F1 유지 | 0.9430 ± 0.0037 | +0.0068 | 개선 |
| Cosine 15 + LS 0.1 | 두 개선을 합침 | 0.9457 ± 0.0036 | +0.0094 | 개선 (LS 단독 대비 +0.0027 → 차이 없음) |

- LS: Val Loss가 0.25 근처에서 평평 (과신 해소), jacket→top 33 → 21 (seed 42)
- 다른 클래스 변화: pants→skirt 9 → 14, skirt→pants 8 → 3 → 쌍 합계는 그대로, 판단 경계가 skirt 쪽으로 이동. top↔dress는 변화 없음 (VLM에서 제외한 애매·라벨 의심 사례)

### 추가 분석: seed 앙상블 (교안 외)
| Val (실험 C) | 단일 평균 | 앙상블 | 앙상블 이득 | 일부만 틀림 | 모두 틀림 |
|---|---:|---:|---:|---:|---:|
| base | 0.9362 | **0.9533** | +0.0170 | 153 | 41 |
| Cosine 15 | 0.9422 | 0.9492 | +0.0070 | 106 | 52 |
| LS 0.1 | 0.9430 | 0.9468 | +0.0038 | 87 | 57 |
| Cosine 15 + LS | 0.9457 | 0.9491 | +0.0035 | 69 | 61 |

- 실험 전 예측: 흔들림을 줄인 모델일수록 앙상블 이득이 작을 것 → **일치**
- seed마다 다르게 틀린 사진(흔들림)이 줄수록 앙상블 이득도 같은 순서로 감소. LS·Cosine은 모델을 더 정확하게, 동시에 서로 비슷하게 만듦
- 다른 실험에서 앙상블 효과가 작았던 이유(A −0.001, B +0.002)도 같음

## 10. 최종 모델 선정과 Test

### 선정 근거 (Validation 기준)
| 튜닝 경로 (실험 A, seed 42) | Val Macro F1 |
|---|---:|
| baseline: layer2~4 + 좌우 반전 | 0.9409 |
| + Label Smoothing 0.2 | 0.9492 |
| + Dropout 0.3 | 0.9545 |
| 같은 설정 seed 3개 평균 | 0.9492 ± 0.0056 |

| 최종 설정 | 값 |
|---|---|
| 학습 범위 | layer2~4 + fc (Partial FT) |
| 전처리 · 증강 | 비율 유지 + 배경색 패딩 → 224 · 좌우 반전 |
| Optimizer | Adam · fc 1e-3 / backbone 1e-4 · weight decay 1e-4 |
| 손실 · head | CrossEntropy + Label Smoothing 0.2 · Dropout 0.3 |
| 학습 | batch 32 · 최대 30 epoch · Early Stopping |

- 단일 모델 기준 Val 평균 최고, Label Smoothing으로 Val Loss 상승이 사라짐
- 이후 개선 실험(aspect crop, Random Erasing, 어려운 세부 유형 오버샘플링, Superpixel)은 모두 미달 → 이 설정 유지

### Test 결과 (최종 설정 확정 후 1회 평가)
| 지표 | 값 |
|---|---|
| **Test Macro F1** | **0.9435** (baseline 대비 +0.0095, 짝지은 Bootstrap 95% 구간 +0.001 ~ +0.018) |
| Test Accuracy | 0.9438 (오분류 146 / 2,597) |
| Recall 변화 | skirt +0.025 · top +0.014 · jacket +0.008 |
| 남은 오류 | top→jacket 30 · jacket→top 23 · dress→top 21 · pants→skirt 14 |

![Test Confusion Matrix](figures/test_confusion_matrix.png)
![pants→skirt Grad-CAM](figures/gradcam_pants_to_skirt.png)

- pants→skirt Test 오답의 Grad-CAM: 모델이 다리가 아니라 허리 부분에 집중

### 실험별 최종 모델 비교 (참고)
| 실험 | 최종 모델 | Val | Test | Val→Test |
|---|---|---:|---:|---:|
| A (최종) | layer2~4 + LS 0.2 + Dropout 0.3 | 0.9545 | **0.9435** | −0.0110 |
| B | full_ft + Cosine + 부분 보기 증강 | 0.9475 | 0.9416 | −0.0060 |
| C | full_ft seed 3개 앙상블 | **0.9533** | 0.9381 | −0.0152 |
| D | full_ft + flip + ColorJitter | 0.9415 | 0.9308 | −0.0107 |

- 각 실험은 Validation으로 최종 설정을 정한 뒤 Test를 1회 평가
- C는 Val 최고, Test 하락 최대: 출렁이는 곡선에서 best epoch를 고르고, 다시 앙상블 중 최고를 고르면서 Val 점수가 부풀려진 것으로 해석. 곡선이 잔잔한 B가 하락 최소
- A~C의 Test 차이는 seed 흔들림 범위(C 단일 모델 Test 0.9215 ~ 0.9309) 안

## 11. 한계와 추가 개선 방향
**한계**
- 4개 실험 모두 0.94~0.95에서 멈춤. 남은 오류는 jacket↔top, top↔dress 경계 사례
- 윗부분만 찍힌 원피스, 여러 옷이 함께 보이는 사진(재킷 안의 티셔츠 등)은 라벨 기준이 애매
- Val에서 고르는 단계가 많을수록 Test 하락이 큼
- 같은 상품 외의 유사 이미지(같은 착용 모델·브랜드) 교차는 특징 거리로 충분히 찾기 어려움

**추가 개선 방향**
- 옷 전체가 보이는 사진 기준으로 라벨 재검토
- 다양성을 살린 앙상블 (LS 모델 + 서로 다른 증강)
- 확신도가 낮은 사진은 사람 검수로 넘기는 운영 방식

## 12. 실행 방법과 환경
| 항목 | 내용 |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop (8GB), CUDA 12.8 |
| 환경 | 최종 모델(최상위): `pyproject.toml` · `uv.lock` · `.python-version` / 비교 실험은 각 폴더의 `pyproject.toml` · `requirements.txt` |
| 데이터 | 저장소에 포함하지 않음. 최종 모델은 제공 데이터를 `fashion_dataset/`(`images/`, `metadata.csv`)에 배치 |
| 가중치 | 용량 문제로 포함하지 않음 (`*.pt`, `checkpoints/`는 `.gitignore`). 노트북을 실행하면 재생성 |
| API 키 | VLM 분석은 `.env`에 `OPENAI_API_KEY` 필요 (`.env.example` 참고, `.env`는 커밋하지 않음) |

### 최종 모델 재현 (저장소 최상위)
```bash
uv sync
# 01 → 07 순서로 실행
# 01_data_class_distribution → 02_preprocessing_and_training → 03_baseline_comparison
# → 04_hyperparameter_tuning → 05_error_analysis → 06_improvement_experiments → 07_final_test
```
- 공통 함수는 `fashion_utils.py` (데이터 로딩, 학습 루프)
- 07은 최종 설정 확정 후 Test를 1회만 평가

### 결과 대시보드 (도전 실습 C, 선택)
```bash
cd experiments/C_full-ft_minimal_ensemble
uv sync
uv run streamlit run app.py
```
학습 방식 비교, 가설·실험 기록, 앙상블 분석, Test 오류 사진(같은 상품 사진 포함), VLM 분석을 탭별로 확인 (사진은 `data/raw/`에 데이터를 배치한 경우 표시)

### 폴더 구조
```
├── README.md                         # 이 문서 (팀 최종)
├── 01~07_*.ipynb, fashion_utils.py   # 최종 모델(실험 A) 코드
├── results/, figures/                # 최종 모델 결과
├── docs/
│   ├── presentation.pptx             # 발표 자료 (발표자 노트에 대본)
│   └── experiment_A/                 # 실험 A 원본 README
└── experiments/                      # 비교 실험
    ├── B_full-ft_cosine/
    ├── C_full-ft_minimal_ensemble/   # + Streamlit 대시보드 app.py
    └── D_full-ft_flip_colorjitter/
```
