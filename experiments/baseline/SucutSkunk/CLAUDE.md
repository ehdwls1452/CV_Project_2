# CLAUDE.md

패션 상품 이미지로 의류 유형 5종을 분류하는 프로젝트입니다. ResNet18 Scratch와 Transfer Learning을 비교하고, 오분류 분석과 VLM 보조 분석을 거쳐 개선 실험을 한 뒤 최종 모델을 근거와 함께 선정합니다.
평가는 성능 숫자보다 **관찰 → 가설 → 실험 → 결과 → 판단**으로 이어지는 의사결정 과정을 봅니다.

- 마감: **2026-12-07 23:59** (제출) / 팀 내부 마감: **2026-12-06 10:00** — 작업 마무리 + README.md 팀 공유
- 저장소: 개인 GitHub의 `main` 브랜치(Public), 팀 통합은 팀장 저장소의 `team` 브랜치

## 문서 안내

필요할 때 필요한 부분만 읽습니다.
- `docs/plan.md`: STEP별 할 일. STEP 작업을 시작하기 전에 해당 항목을 읽습니다.
- `docs/data_check.md`: 데이터에 대한 사실의 기준. 새로 확인한 사실도 여기에 추가합니다.
- `docs/decisions.md`: 실험 전후 기록.
- `lecture_notes/규칙.md`: 기법 사용 가능 여부 판정표 (아래 "기법 범위").
- 원본 참고 자료: `docs/reference/프로젝트2_발제문_요약.md`(과제 요구사항), `docs/reference/project_summary.md`, `fashion_dataset/README.md`

## 데이터

- 경로: `fashion_dataset/` (Git 제외). 라벨은 `metadata.csv`의 `target_id`이고, 클래스별 폴더가 없으므로 **CSV 기반 Dataset**을 씁니다.
- `image_path`는 `fashion_dataset/` 기준 상대 경로이고, CSV는 `encoding="utf-8-sig"`로 읽습니다.
- 클래스: 0 dress(원피스), 1 jacket(재킷), 2 pants(바지), 3 skirt(스커트), 4 top(상의)
- `category`, `subcategory`, `product_id`, 파일 경로는 **모델 입력에 쓰지 않습니다.**
- 제공된 라벨과 분할을 추가하거나 변경하지 않습니다.

## Test 데이터 격리 (최우선 규칙)

Test(`split == "test"`, `images/test/`)는 최종 평가 전까지 **봉인** 상태입니다.

금지 (사용자의 명시적 지시 없이는 하지 않음):
- `images/test/` 아래 이미지를 열거나, 화면에 표시하거나, 읽어오기
- EDA·품질 점검·통계 계산에 test 행 포함 (분포, 해상도, 밝기, 중복 검사 등)
- 학습·검증·튜닝·threshold·early stopping·정규화 통계 계산에 test 사용
- test에 대한 예측 실행, 지표 계산, 오분류 사례 조회
- VLM 분석에 test 이미지 사용

허용:
- `class_counts.csv`에 이미 있는 test 이미지·상품 수 인용
- 분할 간 `product_id`/`group_id` 겹침 여부 점검 (ID만 비교, 이미지 내용은 보지 않음)
- 메타데이터 무결성 점검: 파일 존재 여부, `image_id` 중복, `image_path` 폴더와 `split` 일치 (이미지 내용과 속성 분포 통계는 제외)

코드 작성 규칙:
- 데이터 로딩 함수는 기본값으로 train/val만 반환합니다. test는 `include_test=True` 같은 명시적 인자로만 불러옵니다.
- 최종 평가는 `scripts/final_test.py`에서만 실행합니다.
- 실수로 test를 건드렸다면 숨기지 말고 즉시 사용자에게 알리고 기록합니다.

해제 절차:
- 사용자가 "최종 모델 확정, test 평가 진행"이라고 명시하면, 그때 1회만 평가합니다.
- 평가 전에 최종 모델 체크포인트 경로와 설정을 기록하고, 평가 후에는 재튜닝하지 않습니다.

## 모델·학습

- 모델은 **ResNet18 고정**이고, 출력층은 5개 클래스에 맞춥니다.
  - Scratch: `resnet18(weights=None)`, 전체 학습
  - Transfer: `ResNet18_Weights.DEFAULT`, FE / Partial FT / Full FT 중 선택하고 근거를 기록
- 전처리: 224×224, 비율 유지 Resize + Padding. `ResNet18_Weights.DEFAULT.transforms()`는 CenterCrop이 밑단·목선을 자르므로 mean/std만 가져옵니다. 이미 Crop된 이미지이므로 추가 Crop이 길이·소매·밑단 정보를 지우지 않게 합니다.
- 증강·재표집은 **Train에만** 적용하고, Val/Test는 고정 전처리를 씁니다. 기본 증강은 HorizontalFlip과 약한 ColorJitter이고, 강한 RandomResizedCrop, 상하 반전, 큰 회전은 쓰지 않습니다.
- 학습 데이터를 줄일 때는 상품 단위로 추출하고 기준과 사용량을 기록합니다(누수 방지). 사람·브랜드 단위 분할은 보장되지 않으므로 교차 가능성을 별도로 검토합니다.

## 평가와 실험 해석

- 모든 비교는 같은 분할, 같은 평가 지표로 하고, **모델 비교, 오류 분석, 개선 결정은 Validation으로만** 합니다.
- 핵심 지표는 **Macro F1**, 보조 지표는 Accuracy와 클래스별 P/R/F1입니다.
- run마다 Confusion Matrix, Loss 곡선, Epoch당·전체 학습 시간, 학습 가능한 파라미터 수, GPU 이름을 기록합니다.
- 예측 성능과 학습 효율은 나눠서 해석합니다. 학습 효율은 학습 가능한 파라미터 수와 수렴 epoch 수를 중심으로 보고, 시간은 같은 기기에서 잰 쌍만 비교합니다.
- 한 번에 바꾸는 요인을 줄이고 바뀐 조건을 기록합니다. 여러 조건을 동시에 바꿨다면 원인을 단정하지 않습니다.
- 일부 사례를 전체로 일반화하지 않고, 한 클래스가 좋아지면 다른 클래스의 변화도 봅니다. 오분류만으로 라벨 오류를 확정하지 않습니다.
- **VLM** 결과는 가설 도출용입니다. Ground Truth나 확정된 원인으로 쓰지 않습니다.
- **정직성**: 실제로 실행해서 얻지 않은 수치나 설명을 결과로 쓰지 않습니다. 예시 값은 예시라고 명시합니다. 성능이 나아지지 않은 실험도 기록합니다.
- **재현성**: seed, 라이브러리 버전, GPU, 설정값을 기록합니다.

## 기법 범위 (lecture_notes 기준)

코드는 강의 노트(`lecture_notes/`)에 있는 기법으로만 구성합니다. 판정표는 `lecture_notes/규칙.md`, 근거는 장별 파일(`1장_*.md` ~ `5장_*.md`)에 있습니다.

- ✅ 기법만 기본으로 씁니다. ⚠️ 기법은 해당 노트에 적힌 조건을 지킬 때만 씁니다.
- 노트에 없거나 ❌인 기법(라이브러리, 모델, 함수 포함)이 필요하면 **코드를 쓰기 전에 사용자에게 묻습니다.** 승인되면 규칙.md의 "강의에 없지만 보강 후보로 적은 것" 절에 이유와 함께 기록합니다.
- 강의 예제 코드를 가져올 때는 규칙.md "강의 코드와 다르게 할 것"을 확인합니다.
- 범위 밖: 다른 backbone, 직접 설계한 CNN, 탐지·세그멘테이션, 임베딩 + kNN/LR, VLM을 분류기로 쓰는 것, threshold로 예측 보류, 새로 분할하기. 임베딩·군집·VLM은 분석 도구로만 쓰고, 그 출력을 모델 입력이나 라벨로 쓰지 않습니다.

## 작업 습관

- `metadata.csv` 같은 큰 파일은 직접 열지 않고, 스크립트로 요약만 출력합니다.
- 학습 로그는 파일로 저장하고, 화면에는 핵심 지표만 출력합니다.
- 이미지를 확인할 때는 여러 장을 그리드 한 장으로 저장해서 봅니다.
- 원본 이미지(Fashion200K)의 이용·재배포 조건을 따릅니다. Public 저장소에 이미지를 올리지 않습니다.
- 의미 있는 단위로 커밋합니다.

## 환경

- 두 기기에서 실험합니다. 실행한 GPU 이름은 run마다 기록합니다.
  - 데스크탑: NVIDIA GeForce RTX 4070 SUPER (12GB)
  - 노트북: NVIDIA GeForce RTX 5060 Laptop (8GB)
- 학습 설정(batch size 32, num_workers, AMP 등)은 8GB 노트북 기준으로 정하고 두 기기에 똑같이 씁니다.
- Python 3.14.7, 가상환경 `.venv` (`.\.venv\Scripts\python.exe`). 라이브러리 버전은 `requirements.txt`로 두 기기에서 맞춥니다.
- 구조:
  - `src/`: 라이브러리 코드 (`data.py`: metadata 로딩, test는 `include_test=True`일 때만)
  - `scripts/`: 실행 스크립트. 저장소 루트에서 `python -m scripts.<name>`으로 실행
  - `configs/`: 실험 설정(json) / `outputs/runs/<run_id>/`: 실험별 로그·지표·그림
  - `outputs/analysis/`: run 비교·오류 분석·VLM 결과 표. 어느 파일이 최종본인지는 `outputs/analysis/README.md`
  - `outputs/figures/`: 사진이 없는 그림만 커밋
  - 사진이 들어간 그림은 Git 제외: `outputs/samples/`, `outputs/runs/<run_id>/samples/`(.jpg)
