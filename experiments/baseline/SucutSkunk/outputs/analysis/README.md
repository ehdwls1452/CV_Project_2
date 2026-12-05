# outputs/analysis 안내

run 비교, 오류 분석, VLM 결과 표가 있는 곳입니다. 모두 **Val만** 썼고, test는 쓰지 않았습니다. Test 결과는 이 폴더 밖 `outputs/final_test/`에 따로 있습니다(STEP 9, 1회). 사진이 들어간 그리드는 Git에서 제외되므로 여기에 없고, `outputs/samples/`와 `outputs/runs/<run_id>/samples/`에 있습니다.

## 먼저 볼 것 (최종본)

| 보고 싶은 것 | 파일 |
|---|---|
| Scratch vs Transfer 최종 비교 (지표, 효율, 클래스별 P/R/F1) | `step6_final/compare.md` |
| Transfer 세 방식(FE / Partial / Full) 비교 | `step5_compare/compare.md` |
| 과적합 점검 (5개 run) | `step6_final/overfit_check.csv` |
| 조건(잘림·착용·다른 의류)별 오류율 | `step6/condition_rates_*.csv` |
| 종횡비(H1)·밝기(H4)·저대비 가설 확인 | `step6_hypotheses/pull_toward_pred.csv` 외 |
| VLM 관찰과 사람 대조 결과 | `step7/vlm_table.csv` |
| STEP 8 크기 조정 방식 비교 (Padding vs 강제 Resize) | `step8_resize/compare.md` |
| STEP 8 약한 Crop 증강 (노트북 쌍 / 데스크탑 쌍) | `step8_crop/compare.md`, `step8_crop_desktop/compare.md` |
| STEP 8 추가: Val 변형 강건성 검사 (분석 전용) | `step8_robust_desktop/summary.csv`(데스크탑 Full·weight decay), `step8_robust_laptop/`(노트북 Full, 검증·기기 간 참고) |
| STEP 8 추가: Full weight decay 실험 (과적합·과신) | `step8_wd/overfit_metrics.csv` |
| STEP 8 추가: 6 run 모두 틀린 사진 | `step8_always_wrong/summary.txt` |
| STEP 8 추가: STEP 8 run 과적합 재분석 (사후 분석) | `step8_overfit_posthoc/overfit_metrics.csv` |
| STEP 8 추가: Grad-CAM (jacket↔top) | `step8_gradcam/summary.txt` |
| STEP 8 추가: label smoothing 0.1 (과적합·보정) | `step8_ls/overfit_metrics.csv`, `step8_ls/per_class_f1.csv` |
| STEP 8 추가: 회전·Grayscale 증강 (강건성·과적합) | `step8_rotgray/robust_summary.csv`, `step8_rotgray/overfit_metrics.csv`, `step8_robust_rotgray/summary.csv` |
| STEP 8 추가: jacket·top 앞/뒷모습 태깅과 시점별 오류율 | `step8_view/summary.txt`, `step8_view/view_rates.csv` |
| STEP 8 추가: label smoothing 0.05 (Full·LS 0.1·LS 0.05 비교) | `step8_ls005/overfit_metrics.csv`, `step8_ls005/per_class_f1.csv` |
| STEP 9: 최종 모델 Test 평가 (1회) | `../final_test/metrics.json` (Val 점검은 `../final_test_valcheck/`) |

해석과 판단은 `docs/decisions.md`의 같은 STEP 기록에 있습니다.

## 폴더별 내용

### `step4_scratch_laptop/` — STEP 4, 중간 비교
- Scratch 기준 run과 `weight_decay` 1e-4 run을 비교합니다. 둘 다 노트북 RTX 5060 Laptop에서 돌린 run입니다.
- `decisions.md`의 "Scratch 조건 변경 결과" 기록이 이 폴더를 인용합니다. 결론은 weight decay를 넣지 않은 기준 run을 Scratch 대표로 둔다는 것입니다.

### `step5_compare/` — STEP 5, 중간 비교
- Transfer 세 방식과 Scratch 기준 run(데스크탑·노트북)을 비교합니다.
- `scratch_base@desktop`은 Python 3.12로 돌린 초기 run이고, 같은 설정을 노트북에서 다시 돌린 `scratch_base@laptop`으로 대체됐습니다. 기록 보존용으로만 남겨 둡니다.
- 데스크탑 run과 노트북 run의 시간 열은 서로 비교하지 않습니다.

### `step6_final/` — STEP 6, 최종 비교
- Scratch 대표(`scratch_base@laptop`)와 Transfer 대표(`transfer_full@desktop`)의 비교입니다. README와 보고서는 이 폴더를 인용합니다.
- `overfit_check.csv`는 5개 run의 `history.csv`에서 계산했습니다. 스크립트로 남기지 않은 일회성 계산입니다.

### `step6/` — STEP 6, 조건 태깅

| 파일 | 내용 |
|---|---|
| `tagging_guide.md` | 태깅 기준 |
| `condition_tags_template.csv` | 태깅 전 빈 표본 (Val 385장, 가중치 포함) |
| `tags_part_A/B/C.csv` | 하위 에이전트 3개가 나눠 붙인 원본 태그 (중간 파일, 일치도 근거) |
| `tagging_agreement.csv` | 공통 20장의 3명 일치율 |
| `review_changes.csv` | 검토에서 바꾼 태그와 이유 |
| `condition_tags.csv` | **최종 태그** (A/B/C 합치기 + 검토 반영) |
| `condition_rates_<run>.csv` | 조건별 가중 오류율. `_strict`는 애매 표시 행을 뺀 값 |
| `condition_prevalence_by_class.csv` | 클래스별 조건 비율 (클래스 교란 확인용) |

- `tags_part_*`의 합치기, `tagging_agreement.csv`, `review_changes.csv`는 스크립트로 남기지 않았습니다. 나머지는 `scripts/analyze_val.py`가 만듭니다.

### `step6_hypotheses/` — STEP 6 보완, H1·H4·저대비 확인
- `scripts/hypothesis_check.py`가 만듭니다. 화면 출력 전체는 `summary.txt`에 있습니다.

| 파일 | 내용 |
|---|---|
| `train_class_medians.csv` | 클래스별 종횡비·밝기 Train 중앙값 (비교 기준) |
| `aspect_within_class_bins.csv`, `brightness_within_class_bins.csv` | 클래스 안 3구간별 오류율 |
| `pull_toward_pred.csv` | 오답이 예측 클래스 쪽 값에 더 가까운 비율과 기준선 |
| `pull_toward_pred_by_cut.csv` | 위 비율을 잘림 태그로 나눈 값 (태그 표본 385장) |
| `low_contrast.csv`, `low_contrast_images.csv` | 저대비 Val 15장의 오류율과 목록 |

### `step7/` — STEP 7, VLM 분석

| 파일 | 내용 |
|---|---|
| `targets.csv` | VLM에 보낸 Val 38장과 선정 이유 (Full run 기준) |
| `prompt.txt` | 프롬프트와 Pydantic 스키마 |
| `vlm_raw.jsonl` | 응답 원문 (반복 호출 포함, 이미지 Base64는 저장하지 않음) |
| `vlm_results.csv` | 응답을 필드별로 펼친 표 (반복 호출 5건 포함, 43행) |
| `vlm_table.csv` | **최종 표**: 정답·예측, VLM 관찰, 분석자 가설, 사람 대조 결과 |

- `scripts/vlm_analyze.py`가 만듭니다. VLM 결과는 가설 도출용이고, Ground Truth로 쓰지 않습니다.

### `step8_resize/`, `step8_resize_hypotheses/` — STEP 8 첫 실험, 크기 조정 방식 비교
- 노트북에서 돌린 기준 Full(Padding)과 강제 Resize Full의 비교입니다. 바꾼 요인은 크기 조정 방식 하나입니다.
- `step8_resize/`는 `analyze_val.py compare`가, `step8_resize_hypotheses/`는 `hypothesis_check.py`(태그 분석 없이)가 만듭니다.
- 예시 그리드(사진 포함)는 `outputs/samples/step8_resize/`에 있습니다(Git 제외, `scripts/resize_examples.py`).

### `step8_crop/`, `step8_crop_desktop/` — STEP 8 두 번째 실험, 약한 Crop 증강
- 같은 기기의 기준 Full과 약한 Crop Full의 비교입니다. 바꾼 요인은 Train 증강의 약한 Crop 하나입니다. 기기마다 한 폴더씩 있습니다.
- `compare.md` 등은 `analyze_val.py compare`가, `cut_*.csv`는 `cut_compare.py`가 만듭니다.
- `step8_crop/cut_fixed_set*.csv`(고정 집합 비교)는 노트북 쌍에서만 유효합니다. 데스크탑 기준 run은 STEP 6 태그 표본을 뽑은 run이라, `step8_crop_desktop/`에서는 `cut_weighted.csv`만 씁니다.
- 확인 그리드(사진 포함)는 `outputs/samples/crop_check/`에 있습니다(Git 제외, `scripts/crop_check.py`).

### `step5_seeds/`, `step8_resize_seeds/`, `full_device_seeds/` — seed 반복 (3 seed)
- `scripts/seed_summary.py`가 만듭니다. `step5_seeds/`는 데스크탑 Full vs Partial, `step8_resize_seeds/`는 노트북 Padding vs 강제 Resize, `full_device_seeds/`는 같은 Full 설정의 노트북 vs 데스크탑(기기 간 재현성)입니다.
- 최종본은 각 폴더의 `seed_groups.md`입니다. seed 42 하나로 만든 `step5_compare/`, `step8_resize/`는 중간 결과로 남겨 둡니다.

### STEP 8 추가 분석 — 과적합 완화·강건성·오분류 (2026-12-04)
- 팀이 성능보다 과적합 완화, 강건성 검사, 오분류 분석에 집중하기로 해서 추가한 분석입니다. 기록은 `decisions.md`의 "STEP 8 추가 분석" 항목들에 있습니다.

| 폴더 | 내용 | 만드는 명령 |
|---|---|---|
| `step8_robust_laptop/`, `step8_robust_desktop/` | Val 변형 14가지(밝기·반전·Crop·회전·Grayscale·SLIC)에서 Macro F1 Δ, 예측 바뀐 비율, 클래스별 F1 Δ(`summary.csv`), 혼동 쌍 Δ(`pairs.csv`), 사진별 예측(`predictions.csv.gz`), none 예측 일치 검증(`check.csv`). **분석 전용, 모델 선택에 쓰지 않음** | `scripts/robustness_check.py` |
| `step8_wd/` | Full vs Full + weight decay 1e-4 (데스크탑 3 seed 쌍): Val loss, Train−Val 차이, ECE, 확신 ≥ 0.95 오답, reliability diagram | `scripts/overfit_check.py` |
| `step8_overfit_posthoc/` | STEP 8 실험 1·2 run의 같은 지표. 결과를 본 뒤 추가한 기준이라 사후 분석 | `scripts/overfit_check.py` |
| `step8_always_wrong/` | Full 6 run(두 기기 × 3 seed)이 모두 틀린 24장 vs 일부만 틀린 212장 | `scripts/always_wrong.py` |
| `step8_gradcam/` | 노트북 Full seed 42의 jacket↔top 오답·정답 각 8장 CAM 수치. 그림은 `outputs/samples/step8_gradcam/`(Git 제외) | `scripts/gradcam.py` |

- 사진이 들어간 확인 그리드: `outputs/samples/robustness_check/`(변형 강도), `outputs/samples/step8_always_wrong/`, `outputs/samples/step8_gradcam/` (모두 Git 제외)

## 관련 위치
- 그림(사진 없음): `outputs/figures/<tag>_curves.png`, `<tag>_class_f1.png`. 이름의 `<tag>`가 이 폴더 이름과 같습니다.
- 오분류 사례 목록: `outputs/runs/20261204-112616_transfer_full_desktop/error_cases.csv` (`analyze_val.py errors`, STEP 7 VLM 대상 후보)
- 만드는 명령: `scripts/analyze_val.py`와 `scripts/vlm_analyze.py`의 맨 위 docstring

### `step8_view/` — STEP 8 추가 실험 (1), jacket·top 앞/뒷모습
- `scripts/view_check.py`가 만듭니다(`sheets` → 태깅 → `analyze`). Val jacket·top 674장, Full 6 run 예측을 씁니다.

| 파일 | 내용 |
|---|---|
| `tagging_guide.md` | 시점 태깅 기준 (결과 전에 고정) |
| `view_template.csv` | 태깅 담당에게 준 양식 (번호·담당만, 라벨·image_id 없음) |
| `view_key.csv` | 번호 → image_id (분석용, 태깅 담당에게 주지 않음) |
| `tags_part_A/B/C.csv` | 하위 에이전트 3개의 원본 태그 (공통 20장 포함) |
| `agreement.txt` | 공통 20장 3명 일치율 |
| `view_tags.csv` | **최종 태그** (공통은 다수결) |
| `view_rates.csv`, `view_rates_sure.csv` | 클래스 × 시점별 오류율 (전체 / unsure 제외) |
| `summary.txt` | 화면 출력 전체 |

- 시트와 검토 시트(사진 포함)는 `outputs/samples/tagging/step8_view/`(Git 제외)에 있습니다.

### `step8_ls/` — STEP 8 추가 실험 (2), label smoothing 0.1
- 데스크탑 Full 3 seed와 label smoothing 3 seed의 쌍 비교입니다. `overfit_metrics.csv`, `calibration_bins.csv`, `reliability_*.png`는 `scripts/overfit_check.py`가 만듭니다.
- `per_class_f1.csv`(클래스별 F1, jacket↔top 혼동 수)는 스크립트로 남기지 않은 일회성 계산입니다.

### `step8_robust_rotgray/`, `step8_rotgray/` — STEP 8 추가 실험 (3), 회전 ±10° + Grayscale 0.1
- `step8_robust_rotgray/`: 회전·Gray 3 run의 변형 검사 원자료(`scripts/robustness_check.py`, 노트북 GPU). 형식은 `step8_robust_laptop/`과 같습니다.
- `step8_rotgray/`: 노트북 Full 3 seed와의 쌍 비교.
  - `robust_pairs.csv`, `robust_summary.csv`, `jt_pairs.csv`, `robust_compare.txt`: `scripts/robust_compare.py`
  - `overfit_metrics.csv`, `calibration_bins.csv`, `reliability_*.png`: `scripts/overfit_check.py`
