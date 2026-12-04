"""
판매자 상품 등록 데모 (Streamlit)
- 사진을 끌어다 놓으면 최종 모델(224 시드 앙상블 + Temperature Scaling)이 카테고리를 예측
- 판매자가 자동 등록 기준(엄격/보통/느슨)을 고름
- 확신도가 기준보다 낮으면 후보 1~3 중에서 고르거나 직접 등록

실행:  python -m streamlit run app_seller.py
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

# ─────────────────────────────────────────────
# 0. 설정 (노트북과 똑같이 맞춰 주세요)
# ─────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
EXP_DIR = ROOT / "results" / "experiments"          # ← 노트북의 EXP_DIR와 같은 경로로
CALIB_PATH = ROOT / "results" / "calibration.json"  # ← 07 노트북이 저장하는 파일
FINAL_MEMBERS = ["fft_base", "fft_base_s1", "fft_base_s2"]
IMG_SIZE = 224

CLASSES_KO = ["원피스", "재킷", "바지", "스커트", "상의"]   # class_mapping.csv의 target_id 순서
CLASS_ICON = {"원피스": "👗", "재킷": "🧥", "바지": "👖", "스커트": "🩱", "상의": "👕"}

# calibration.json이 없을 때 쓰는 임시 값 (화면에 경고가 뜸)
FALLBACK_CALIB = {
    "T": 1.0,
    "levels": {
        "엄격": {"target_acc": 0.995, "threshold": 0.95, "coverage": None},
        "보통": {"target_acc": 0.99, "threshold": 0.90, "coverage": None},
        "느슨": {"target_acc": 0.97, "threshold": 0.80, "coverage": None},
    },
}
LEVEL_DESC = {
    "엄격": "실수가 거의 없어야 해요. 조금만 애매해도 제가 확인할게요.",
    "보통": "대부분은 자동으로, 애매한 것만 물어봐 주세요.",
    "느슨": "웬만하면 자동으로 등록해 주세요. 빨리 끝내고 싶어요.",
}

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


# ─────────────────────────────────────────────
# 1. 모델·보정값 불러오기 (한 번만 실행되도록 캐시)
# ─────────────────────────────────────────────
def build_full_ft():
    # 노트북 build_model("full_ft")와 구조가 같아야 state_dict가 맞아요
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, len(CLASSES_KO))
    return m


@st.cache_resource(show_spinner="모델을 불러오는 중...")
def load_models():
    loaded = []
    for name in FINAL_MEMBERS:
        ckpt = EXP_DIR / name / "best.pth"
        if not ckpt.exists():
            raise FileNotFoundError(f"체크포인트가 없어요: {ckpt}")
        m = build_full_ft()
        m.load_state_dict(torch.load(ckpt, map_location="cpu"))
        loaded.append(m.to(DEVICE).eval())
    return loaded


@st.cache_data(show_spinner="val 사진 목록을 불러오는 중...")
def load_val_samples():
    # 데모 모드: 업로드 대신 val 사진에서 고른다 (Test는 사용하지 않음)
    sys.path.insert(0, str(ROOT / "src"))
    import fashion_data as fd
    data_dir = ROOT / "data" / "raw"
    meta = fd.load_metadata(data_dir, exclude_train_csv=ROOT / "results" / "train_exclude.csv")
    ds = fd.build_dataloaders(meta, data_dir, batch_size=64, num_workers=0, img_size=IMG_SIZE)["val"].dataset
    return [(str(p), CLASSES_KO[int(y)]) for p, y in zip(ds.image_paths, ds.labels)]


@st.cache_data
def load_calibration():
    if CALIB_PATH.exists():
        return json.loads(CALIB_PATH.read_text(encoding="utf-8")), True
    return FALLBACK_CALIB, False


# ─────────────────────────────────────────────
# 2. 전처리 (학습 때와 동일: 비율 유지 + 흰 여백 패딩 + ImageNet 정규화)
# ─────────────────────────────────────────────
NORMALIZE = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def pad_to_square(img: Image.Image, size: int = IMG_SIZE) -> Image.Image:
    w, h = img.size
    scale = size / max(w, h)
    img = img.resize((round(w * scale), round(h * scale)), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return canvas


@torch.no_grad()
def predict(img: Image.Image, T: float):
    x = NORMALIZE(pad_to_square(img)).unsqueeze(0).to(DEVICE)
    # 모델마다 logit을 T로 나눠 softmax → 3개 평균 (노트북 ens_probs와 같은 방식)
    probs = torch.stack([torch.softmax(m(x).float() / T, dim=1) for m in MODELS]).mean(0)[0]
    return probs.cpu().tolist()


# ─────────────────────────────────────────────
# 3. 화면 상태 (판매자가 고른 결과 저장)
# ─────────────────────────────────────────────
if "decisions" not in st.session_state:
    st.session_state.decisions = {}   # file_key → {"category": ..., "source": ...}


def decide(key, category, source):
    st.session_state.decisions[key] = {"category": category, "source": source}


def undo(key):
    st.session_state.decisions.pop(key, None)


# ─────────────────────────────────────────────
# 4. 화면
# ─────────────────────────────────────────────
st.set_page_config(page_title="새 상품 등록", page_icon="🛍️", layout="wide")
st.markdown(
    """
    <style>
      .stButton > button {width: 100%; padding: 0.6rem 0; font-size: 1rem;}
      .big-cat {font-size: 1.6rem; font-weight: 700;}
      .muted {color: #888; font-size: 0.9rem;}
      /* ② 기준 선택 버튼: 판매자 문구를 크게 */
      div[class*="st-key-lvl_"] button {min-height: 76px; padding: 0.6rem 1rem; margin-bottom: 0.2rem; border-radius: 14px;}
      div[class*="st-key-lvl_"] button p {font-size: 1.05rem; line-height: 1.5; white-space: normal;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛍️ 새 상품 등록")
st.caption("사진만 올리면 카테고리를 자동으로 채워 드려요.")

try:
    MODELS = load_models()
except FileNotFoundError as e:
    st.error(f"{e}\n\n앱 맨 위의 `EXP_DIR` 경로를 노트북과 같게 맞춰 주세요.")
    st.stop()

calib, calib_ok = load_calibration()
T = calib["T"]
if not calib_ok:
    st.warning(
        "⚠️ `results/calibration.json`이 없어서 **임시 기준값**으로 동작 중이에요. "
        "07 노트북을 실행해 val로 정한 T와 기준값을 저장해 주세요."
    )

# ─────────────────────────────────────────────
# 화면 구조: ① 사진 올리기 | ② 등록 방식 | ③ 결과  (가로 3칸)
# ─────────────────────────────────────────────
col1, col2, col3 = st.columns([1, 1, 1.7], gap="large")

# ── ① 사진 올리기 ──
with col1:
    st.subheader("① 상품 사진 올리기")
    mode = st.radio("방식", ["📤 사진 끌어다 놓기", "🗂️ 데모: val 사진에서 고르기"],
                    label_visibility="collapsed")

    items = []   # (key, 표시 이름, PIL 이미지, 실제 라벨 또는 None)
    if mode.startswith("📤"):
        files = st.file_uploader(
            "사진을 이 영역으로 끌어다 놓거나 클릭해서 선택하세요 (여러 장 가능)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
        for f in files or []:
            img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")   # 휴대폰 사진 회전 보정
            items.append((f"{f.name}_{f.size}", f.name, img, None))
    else:
        samples = load_val_samples()
        if "demo_pick" not in st.session_state:
            st.session_state.demo_pick = random.sample(range(len(samples)), 4)
        n_pick = st.number_input("장 수", 1, 12, 4)
        if st.button("🎲 val 사진 무작위로 다시 뽑기"):
            st.session_state.demo_pick = random.sample(range(len(samples)), int(n_pick))
            st.session_state.decisions = {}
        for i in st.session_state.demo_pick:
            path, true_cls = samples[i]
            img = Image.open(path).convert("RGB")
            items.append((f"val_{i}", Path(path).name, img, true_cls))

# ── ② 등록 방식 ──
with col2:
    st.subheader("② 어떻게 등록할까요?")
    levels = list(calib["levels"].keys())          # ["엄격", "보통", "느슨"]
    LEVEL_ICON = {"엄격": "🔍", "보통": "⚖️", "느슨": "⚡"}
    if "level" not in st.session_state:
        st.session_state.level = "보통"

    def set_level(name):
        st.session_state.level = name

    for name in levels:
        st.button(
            f"{LEVEL_ICON.get(name, '')}  {LEVEL_DESC.get(name, name)}",
            key=f"lvl_{levels.index(name)}",
            type="primary" if st.session_state.level == name else "secondary",
            on_click=set_level, args=(name,),
            use_container_width=True,
        )
    level = st.session_state.level
    info = calib["levels"][level]
    thr = info["threshold"]
    cov = info.get("coverage")

    m_a, m_b = st.columns(2)
    m_a.metric("자동 등록 확신도", f"{thr:.0%} 이상")
    m_b.metric("자동 처리 비율 (val)", f"{cov:.0%}" if cov is not None else "—")
    st.caption(f"선택한 기준: {level} · 자동 등록분 목표 정확도 {info['target_acc']:.1%} · "
               f"보정 온도 T = {T:.2f} (val로 정한 뒤 고정)")

# ── ③ 결과 ──
rows = []
with col3:
    st.subheader("③ 카테고리 확인")
    if not items:
        st.info("👈 사진을 올리면 여기에 결과가 나타나요.")

    for key, fname, img, true_cls in items:
        probs = predict(img, T)
        ranked = sorted(zip(CLASSES_KO, probs), key=lambda t: t[1], reverse=True)
        top_cls, top_p = ranked[0]
        decision = st.session_state.decisions.get(key)

        with st.container(border=True):
            c_img, c_res = st.columns([1, 1.6], gap="medium")
            c_img.image(pad_to_square(img, 400), use_container_width=True)
            cap = fname if not true_cls else f"{fname}<br>(데모) 실제 라벨: {true_cls}"
            c_img.markdown(f"<div class='muted'>{cap}</div>", unsafe_allow_html=True)

            with c_res:
                if decision:  # 판매자가 이미 고른 경우
                    cat = decision["category"]
                    st.success(f"✅ 등록 완료 · {decision['source']}")
                    st.markdown(f"<div class='big-cat'>{CLASS_ICON.get(cat, '🏷️')} {cat}</div>",
                                unsafe_allow_html=True)
                    st.button("다시 고르기", key=f"undo_{key}", on_click=undo, args=(key,))
                    final_cat, source = cat, decision["source"]

                elif top_p >= thr:  # 확신도 충분 → 자동 등록
                    st.success(f"🤖 자동 분류 · 확신도 {top_p:.0%}")
                    st.markdown(f"<div class='big-cat'>{CLASS_ICON[top_cls]} {top_cls}</div>",
                                unsafe_allow_html=True)
                    with st.expander("카테고리가 틀렸나요?"):
                        others = [c for c in CLASSES_KO if c != top_cls]
                        fix = st.selectbox("올바른 카테고리", others, key=f"fix_{key}")
                        st.button("이걸로 바꾸기", key=f"fixbtn_{key}",
                                  on_click=decide, args=(key, fix, "판매자 수정"))
                    final_cat, source = top_cls, "자동"

                else:  # 확신도 부족 → 후보 3개 중 선택
                    st.warning(f"🤔 확신이 부족해요 ({top_p:.0%} < 기준 {thr:.0%})")
                    st.markdown("**이 상품은 어느 카테고리인가요?**")
                    for i, (cls, p) in enumerate(ranked[:3]):
                        st.button(
                            f"{CLASS_ICON[cls]} {cls}  ·  {p:.0%}",
                            key=f"cand_{key}_{cls}",
                            type="primary" if i == 0 else "secondary",
                            on_click=decide, args=(key, cls, f"판매자 선택 (후보 {i + 1})"),
                        )
                    with st.expander("목록에 없어요 → 직접 등록하기"):
                        rest = [c for c, _ in ranked[3:]] + ["기타 (직접 입력)"]
                        pick = st.selectbox("카테고리", rest, key=f"manual_{key}")
                        if pick == "기타 (직접 입력)":
                            pick = st.text_input("카테고리 이름", key=f"text_{key}",
                                                 placeholder="예: 점프수트").strip()
                        st.button("직접 등록", key=f"manualbtn_{key}", disabled=not pick,
                                  on_click=decide, args=(key, pick, "직접 등록"))
                    final_cat, source = None, "대기"

                with st.expander("모델이 본 확률 전체"):
                    for cls, p in ranked:
                        st.progress(p, text=f"{cls} {p:.1%}")

        row = {"파일": fname, "카테고리": final_cat or "— (선택 대기)",
               "결정 방식": source, "모델 1순위": top_cls, "확신도": round(top_p, 4)}
        if true_cls:
            row["실제 라벨"] = true_cls
        rows.append(row)

# ── 요약 (전체 폭) ──
if rows:
    st.divider()
    st.subheader("📋 등록 요약")
    df = pd.DataFrame(rows)
    n_auto = (df["결정 방식"] == "자동").sum()
    n_wait = (df["결정 방식"] == "대기").sum()
    s1, s2, s3 = st.columns(3)
    s1.metric("전체", len(df))
    s2.metric("자동 등록", f"{n_auto}장", f"{n_auto / len(df):.0%}", delta_color="off")
    s3.metric("판매자 확인 대기", f"{n_wait}장")
    st.dataframe(df, use_container_width=True, hide_index=True)

    if n_wait == 0:
        st.download_button("등록 결과 CSV 내려받기", df.to_csv(index=False).encode("utf-8-sig"),
                           "registered_products.csv", "text/csv", type="primary")
    else:
        st.caption("확인 대기 중인 사진을 모두 고르면 CSV를 내려받을 수 있어요.")