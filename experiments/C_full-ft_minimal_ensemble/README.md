# 패션 상품 이미지 의류 유형 분류 (개인 저장소)

ResNet18로 Scratch와 Transfer Learning을 비교하고, **최소 baseline에서 출발해 조건을 하나씩 더하며** 효과를 검증한 개인 작업 저장소입니다. 팀 최종 결과는 팀 저장소의 `team` 브랜치(CV_Project_2)에 있습니다. 이 저장소는 팀 비교에서 **실험 C**에 해당합니다.

| 항목 | 내용 |
|---|---|
| 과제 | 상품 이미지 1장 → dress · jacket · pants · skirt · top |
| 핵심 지표 | Validation Macro F1 (학습 전에 결정) |
| 판정 규칙 | seed 3개(42 · 7 · 2024) 평균 차이 > 기준 seed 표준편차일 때만 "개선" (실험 전에 결정) |
| 이 저장소의 최종 모델 | Full FT seed 3개 앙상블 · Val 0.9533 → **Test 0.9381** |

## 노트북 순서
| 노트북 | 내용 |
|---|---|
| `01_eda.ipynb` | 데이터 구조, 클래스 분포, 이미지 비율, 품질·누수 점검 |
| `02_preprocessing.ipynb` | 흰색 패딩 vs 늘리기 vs 자르기 비교, DataLoader |
| `03_baseline.ipynb` | Scratch · FE · FE+MLP · Partial · Full × seed 3개, 학습 곡선, CM, 세부 유형 분석 |
| `04_error_analysis_vlm.ipynb` | 오분류 vs 같은 세부 유형의 맞힌 사진, VLM 체크리스트 분석, 개선 가설 |
| `05_improvement_es.ipynb` | Full FT 기준 Early Stopping, Cosine(주기 30), 해상도 288, 좌우 뒤집기 |
| `05b_improvement_ls_cosine.ipynb` | Cosine 주기 15, Label Smoothing 0.1, 조합, 앙상블 비교 |
| `06_final_test.ipynb` | 최종 설정 고정(SHA256) → Test 1회 평가, 클래스별·혼동 쌍·세부 유형·추론 비용 |

## 1. 데이터와 전처리
- 12,842장 / 상품 7,495개, Train 8,523 · Val 1,722 · Test 2,597 (제공 분할 유지, 상품 단위 누수 0건)
- 95.6%가 세로로 긴 사진(중앙값 1.75, pants 2.46 · dress 2.28) → **흰색 패딩으로 비율 유지 → 224**
- 중간점검 피드백에 따라 **baseline에는 증강·튜닝을 넣지 않음** → 이후 하나씩 더해 효과를 분리

![전처리 비교](figures/preprocess_resize_compare.png)

## 2. Scratch vs Transfer Learning (seed 3개, 30 epoch 고정)
| 전략 | Macro F1 | 학습 파라미터 | 초/epoch | best까지 |
|---|---:|---:|---:|---:|
| scratch | 0.863 ± 0.002 | 11.18M | 21.0 | 6.5분 |
| fe | 0.880 ± 0.004 | 2,565 | 11.4 | 2.3분 |
| fe_mlp | 0.887 ± 0.004 | 132,613 | 11.5 | 3.6분 |
| partial_ft | 0.931 ± 0.002 | 8.40M | 13.1 | 5.5분 |
| full_ft | **0.939 ± 0.003** | 11.18M | 20.7 | 5.4분 |

- 초기 가설 "FE가 유리"는 **불일치**: 학습 범위를 넓힐수록 좋아짐 → 사전학습 데이터와의 차이가 생각보다 큼
- fe_mlp(중간점검 제안)는 fe보다 +0.008 (> 0.004) → 개선, 하지만 FT와의 차이는 그대로

## 3. 오류 분석과 VLM
- 주요 3쌍(top↔jacket, top↔dress, pants→skirt)이 모든 전략에서 오류의 68~75%
- VLM(`gpt-5.6-luna`, 정답·예측 비공개, 틀린 10 + 같은 세부 유형의 맞힌 10장씩): top↔jacket·pants→skirt 30장 중 24장은 VLM이 정답 → 단서는 사진에 있음 / top→dress 10장 중 7장은 VLM도 원피스 → 애매·라벨 의심으로 제외
- jacket→top 틀린 사진: 뒷모습 0.70 vs 맞힌 사진 0.30

![jacket→top 오답](figures/err_matched_wrong_jacket_top.png)

## 4. 개선 실험 (Full FT, Early Stopping patience 7, seed 3개)
| 실험 | Val Macro F1 | base 대비 | 판정 |
|---|---:|---:|---|
| base | 0.9362 ± 0.0035 | | |
| Cosine 주기 30 | 0.9412 ± 0.0063 | +0.0049 | 개선 (seed 2024는 학습률 79%에서 조기 종료) |
| 해상도 288 | 0.9386 ± 0.0027 | +0.0023 | 차이 없음 (jacket→top 33 → 24, pants→skirt 9 → 22) |
| 좌우 뒤집기 | 0.9325 ± 0.0022 | −0.0037 | 악화 |
| Cosine 주기 15 | 0.9422 ± 0.0026 | +0.0060 | 개선, 편차 감소 |
| Label Smoothing 0.1 (교안 외) | 0.9430 ± 0.0037 | +0.0068 | 개선 |
| Cosine 15 + LS 0.1 | 0.9457 ± 0.0036 | +0.0094 | 개선 (LS 단독 대비는 차이 없음) |

- LS: Val Loss 상승이 사라짐(과신 해소), jacket→top 33 → 21. pants→skirt는 늘고 skirt→pants는 줄어 쌍 합계는 그대로 (경계 이동)

### 앙상블 분석 (교안 외)
| 실험 | 단일 평균 | 앙상블 | 이득 | 일부만 틀림 |
|---|---:|---:|---:|---:|
| base | 0.9362 | **0.9533** | +0.0170 | 153 |
| Cosine 15 | 0.9422 | 0.9492 | +0.0070 | 106 |
| LS 0.1 | 0.9430 | 0.9468 | +0.0038 | 87 |
| Cosine 15 + LS | 0.9457 | 0.9491 | +0.0035 | 69 |

실험 전 예측("흔들림을 줄인 모델일수록 앙상블 이득이 작다")과 일치.

## 5. 최종 Test (설정을 Val로 고정한 뒤 1회 평가)
| 모델 | Val | Test | Val→Test |
|---|---:|---:|---:|
| 단일 seed 42 / 7 / 2024 | 0.9393 / 0.9330 / 0.9370 | 0.9309 / 0.9229 / 0.9215 | |
| **seed 3개 앙상블 (최종)** | **0.9533** | **0.9381** | −0.0152 |

- 앙상블 효과가 Test에서도 유지 (단일 평균 0.9251 → 0.9381)
- Test 클래스별 F1: pants 0.976 · skirt 0.961 · dress 0.944 · jacket 0.918 · top 0.892
- 주요 3쌍이 Test 오류의 75% (jacket↔top 66, top↔dress 35, pants↔skirt 19)
- Val→Test 하락이 팀 내 최대: 출렁이는 곡선에서 best epoch 선택 + 앙상블 4개 중 Val 최고 선택 → Val 점수가 부풀려진 것으로 해석
- 추론: 단일 0.87 ms/장 → 앙상블 2.60 ms/장
- 17:54 평가가 요약 단계에서 멈춰, 같은 모델(SHA256 일치)·같은 결과(Test F1 일치)로 나머지 분석만 완성 (`results/final/test_report_completed.json`)

## 6. 실행 방법
```bash
uv sync                         # Python 3.11, PyTorch cu128
# data/raw/metadata.csv 와 이미지 폴더를 배치한 뒤 notebooks/ 를 번호 순서대로 실행
```
- 가중치(`models/*.pt`)와 데이터는 저장소에 포함하지 않음
- VLM 분석: `.env`에 `OPENAI_API_KEY` 필요 (`.env`는 커밋하지 않음)
- 환경: RTX 5060 Laptop 8GB, Windows
