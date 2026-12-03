"""Fashion200K 의류 5종 분류 — 결과 대시보드
저장된 실험 결과(results/, figures/)만 읽어서 보여준다. 실시간 추론은 하지 않는다.
실행: uv run streamlit run app.py --server.headless true
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw"
RESULT_DIR = ROOT / "results"
EXP_DIR = RESULT_DIR / "experiments"
VLM_DIR = RESULT_DIR / "vlm"
FIG_DIR = ROOT / "figures"
CLASS_NAMES = ["dress", "jacket", "pants", "skirt", "top"]
NAME_OF = dict(enumerate(CLASS_NAMES))

st.set_page_config(page_title="Fashion200K 의류 분류 대시보드", layout="wide")


# ---------------- 파일 읽기 (없으면 None) ----------------
@st.cache_data
def read_csv(path, **kw):
    path = Path(path)
    return pd.read_csv(path, **kw) if path.exists() else None


@st.cache_data
def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data
def load_experiments():
    rows = []
    for d in sorted(EXP_DIR.iterdir()):
        s = read_json(d / "summary.json")
        if not s:
            continue
        rows.append({
            "실험": s["name"], "전략": s.get("strategy"), "lr": s.get("lr"),
            "입력(px)": s.get("img_size", 224), "LS": s.get("label_smoothing", 0.0), "seed": s.get("seed", 42),
            "best val F1": round(s["best_val_f1"], 4), "best epoch": s.get("best_epoch"),
            "epoch당(초)": round(s.get("avg_epoch_sec", np.nan), 1), "총(분)": round(s.get("total_min", np.nan), 1),
            "학습 파라미터": s.get("trainable_params"),
        })
    return pd.DataFrame(rows)


metrics = read_json(RESULT_DIR / "test_final_metrics.json")
cfg = read_json(RESULT_DIR / "final_config.json")
test_preds = read_csv(RESULT_DIR / "test_preds_final.csv")
if test_preds is not None:
    test_preds["실제"] = test_preds["label"].map(NAME_OF)
    test_preds["예측"] = test_preds["pred"].map(NAME_OF)

st.title("Fashion200K 의류 5종 분류")
st.caption("ResNet18 · Scratch vs Transfer Learning · 오류 분석 → 개선 실험 → 최종 모델 선정")

tabs = st.tabs(["① 개요", "② 학습 방식 비교", "③ 가설·실험 기록", "④ Test 오류 분석", "⑤ VLM 분석", "⑥ 확신도·운영"])

# ---------------- ① 개요 ----------------
with tabs[0]:
    if metrics:
        c = st.columns(4)
        c[0].metric("Test Macro F1", f"{metrics['macro_f1']:.4f}")
        c[1].metric("자동 처리 비율", f"{metrics['auto_rate']:.1%}")
        c[2].metric("자동 처리 중 정확도", f"{metrics['auto_acc']:.2%}")
        caught = (metrics["errors"] - metrics["auto_passed_errors"]) / max(metrics["errors"], 1)
        c[3].metric("사람 확인으로 걸러진 오류", f"{caught:.1%}")
    st.markdown("""
**문제:** 쇼핑몰 상품 등록 시 사진만으로 의류 카테고리 5종(dress, jacket, pants, skirt, top)을 자동 분류한다.
모든 카테고리가 똑같이 중요하므로 **Macro F1**을 기준 지표로 한다.

**최종 시스템:** ResNet18 Full Fine-tuning · lr 1e-4 · 224px · 시드 3개(42, 1, 2) 확률 평균 앙상블 + Temperature Scaling.
확신도가 기준 이상이면 자동 등록, 미만이면 사람 확인.

**원칙:** 모든 결정은 Validation으로 내리고, 설정을 커밋으로 고정한 뒤 Test는 마지막에 한 번만 사용했다.
""")
    if cfg:
        st.json(cfg, expanded=False)

# ---------------- ② 학습 방식 비교 ----------------
with tabs[1]:
    exp = load_experiments()
    st.subheader("실험 요약 (val 기준)")
    st.dataframe(exp, hide_index=True)

    default = [n for n in ["scratch_wd", "fe_base", "pft_base", "fft_base"] if n in set(exp["실험"])]
    sel = st.multiselect("학습 곡선을 볼 실험", exp["실험"].tolist(), default=default)
    if sel:
        long = []
        for n in sel:
            h = read_csv(EXP_DIR / n / "history.csv")
            if h is not None:
                long.append(h.assign(실험=n))
        hist = pd.concat(long)

        loss = hist.melt(id_vars=["epoch", "실험"], value_vars=["train_loss", "val_loss"], var_name="구분", value_name="loss")
        f1 = hist.melt(id_vars=["epoch", "실험"], value_vars=["train_f1", "val_f1"], var_name="구분", value_name="Macro F1")
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.line(loss, x="epoch", y="loss", color="실험", line_dash="구분",
                                title="Loss (점선 train / 실선 val)",
                                line_dash_map={"train_loss": "dot", "val_loss": "solid"}))
        c2.plotly_chart(px.line(f1, x="epoch", y="Macro F1", color="실험", line_dash="구분",
                                title="Macro F1 (점선 train / 실선 val)",
                                line_dash_map={"train_f1": "dot", "val_f1": "solid"}))

        t = exp[exp["실험"].isin(sel)]
        st.plotly_chart(px.bar(t, x="실험", y="epoch당(초)", text="epoch당(초)", title="Epoch당 학습 시간 (학습 + 검증)"))

# ---------------- ③ 가설·실험 기록 ----------------
with tabs[2]:
    log = pd.DataFrame([
        ("데이터", "누수 점검", "같은 상품·사진이 분할을 넘나들면 평가가 부풀려진다", "product_id 겹침 0, 같은 사진 3쌍", "train 3장 제외"),
        ("전처리", "흰색 padding", "padding 색이 배경과 다르면 인위적 경계가 생긴다", "padding 쪽 테두리의 87%가 흰 배경", "채택"),
        ("학습 방식", "Scratch vs Full FT", "사전학습 특징이 있으면 더 빠르고 정확하다", "0.8922 → 0.9434, F1 0.88 도달 222초 → 23초", "지지"),
        ("학습 방식", "FE vs Partial vs Full", "학습하는 층이 많을수록 유리하다", "0.8785 < 0.9347 < 0.9434", "Full FT 선택"),
        ("학습 방식", "lr 3e-5", "학습률을 낮추면 사전학습 특징이 보존된다", "0.9434 → 0.9388", "기각"),
        ("개선", "해상도 320", "224px에서 사라지는 가랑이 틈이 보존된다", "0.9473, pants→skirt 14 → 10", "1차 채택"),
        ("개선", "Random Crop", "부분 사진 학습으로 '근접 = skirt' 지름길이 약해진다", "0.9329, 근접 4장 그대로", "기각"),
        ("개선", "Label Smoothing 0.1", "목표를 0.92로 낮추면 과신이 줄고 일반화된다", "best +0.0001, 후반 −0.0008", "기각"),
        ("개선", "lr 3e-4", "큰 학습률이 과적합을 막는 규제가 된다", "후반 −0.0020, 초반 불안정", "기각"),
        ("시드·앙상블", "시드 확인", "320의 이득은 시드 운이 아니다", "seed 2 후반 −0.0004, 320 시드 편차 3배", "'320 확정' 철회"),
        ("시드·앙상블", "320 시드 앙상블", "시드마다 다른 사진을 틀려 평균이 보완한다", "0.9490 (단일 평균 +0.0029)", "채택"),
        ("시드·앙상블", "224 vs 320 앙상블", "앙상블 단위로도 320이 낫다", "+0.0005 < 기준 0.0020", "224 앙상블 선택"),
        ("시드·앙상블", "224+320 혼합", "다르게 틀리는 앙상블을 섞으면 보완된다", "+0.0018 < 기준 0.0040", "미채택"),
        ("확신도", "Temperature Scaling", "모델이 과신한다", "T = 1.59, ECE 0.0256 → 0.0153", "채택"),
        ("확신도", "자동 / 사람 분리", "확신도가 낮은 사진에 애매한 오류가 모인다", "기준 0.955 → 자동 77.4%, 정확도 99.02%", "채택"),
        ("Test", "최종 평가 1회", "val로 고정한 결정이 Test에서도 유지된다", "F1 0.9429, 자동 76.6% (정확도 99.30%)", "재현"),
    ], columns=["단계", "실험", "가설", "결과 (val, 마지막 행만 Test)", "판정"])
    st.dataframe(log, hide_index=True)

    mindmap = FIG_DIR / "hypothesis_mindmap.png"
    if mindmap.exists():
        st.subheader("가설 → 실험 → 결과 마인드맵")
        st.image(str(mindmap))

    for title, fname in [("개선 실험 비교 (val)", "improvement_val.csv"),
                         ("224 앙상블 vs 320 앙상블 (val)", "final_ensemble_224_vs_320.csv"),
                         ("혼합 앙상블 (val)", "final_ensemble_mixed.csv")]:
        df = read_csv(RESULT_DIR / fname, index_col=0, encoding="utf-8-sig")
        if df is not None:
            st.subheader(title)
            st.dataframe(df)

# ---------------- ④ Test 오류 분석 ----------------
with tabs[3]:
    if test_preds is None:
        st.info("results/test_preds_final.csv가 없어요. 05_final_evaluation을 먼저 실행하세요.")
    else:
        c1, c2 = st.columns([1, 1])
        cm = confusion_matrix(test_preds["label"], test_preds["pred"], labels=range(len(CLASS_NAMES)))
        c1.plotly_chart(px.imshow(cm, x=CLASS_NAMES, y=CLASS_NAMES, text_auto=True, color_continuous_scale="Blues",
                                  labels=dict(x="예측", y="실제", color="장수"), title="Test 혼동행렬 (최종 시스템)"))
        rep = classification_report(test_preds["label"], test_preds["pred"], target_names=CLASS_NAMES, output_dict=True)
        per_class = pd.DataFrame(rep).T.loc[CLASS_NAMES, ["precision", "recall", "f1-score", "support"]].round(4)
        c2.subheader("클래스별 성능")
        c2.dataframe(per_class)

        err = test_preds[test_preds["label"] != test_preds["pred"]]
        pairs = err.groupby(["실제", "예측"]).size().sort_values(ascending=False)
        options = [f"{a} → {b} ({n}장)" for (a, b), n in pairs.items()]
        choice = st.selectbox("오분류 유형", options)
        a, b = choice.split(" (")[0].split(" → ")
        order = st.radio("정렬", ["확신하며 틀린 순", "확신 낮은 순"], horizontal=True)
        sub = err[(err["실제"] == a) & (err["예측"] == b)].sort_values("confidence", ascending=(order == "확신 낮은 순"))

        cols = st.columns(6)
        for i, r in enumerate(sub.head(24).itertuples()):
            with cols[i % 6]:
                st.image(str(DATA_DIR / r.image_path))
                st.caption(f"확신도 {r.confidence:.2f} · {'⚠️ 자동 통과' if r.auto else '사람 확인'}")

# ---------------- ⑤ VLM 분석 ----------------
# 타겟 5종(dress, jacket, pants, skirt, top)과 옷 세부 이름(garments)은 영어 그대로, 나머지는 한국어로 표시
KO_COLS = {
    "vlm_id": "번호", "true_name": "정답", "pred_name": "모델 예측", "사람_판단": "사람 판단",
    "vlm_guess": "VLM 추정", "category_guess": "VLM 추정", "second_choice": "VLM 2순위",
    "garments": "보이는 옷", "garments_visible": "보이는 옷", "main_garment": "주요 옷",
    "full_shape": "옷 전체 보임", "full_shape_visible": "옷 전체 보임",
    "sleeves": "소매", "front_opening": "앞여밈", "length": "길이", "leg_separation": "다리 갈라짐",
    "ambiguity_reason": "애매한 이유", "confidence": "VLM 확신",
    "VLM_묘사_일치": "VLM 묘사 일치", "메모": "메모", "그룹": "그룹",
}
KO_VALUES = {"partial": "일부", "full": "전체", "high": "높음", "medium": "중간", "low": "낮음",
             "yes": "예", "no": "아니오", "unclear": "불분명", "True": "예", "False": "아니오"}


def load_reason_ko():
    """ambiguity_reason_ko.json → {번호 또는 영어 문장: 한국어 문장}"""
    raw = read_json(VLM_DIR / "ambiguity_reason_ko.json")
    if isinstance(raw, dict):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, list):
        out = {}
        for item in raw:
            if isinstance(item, dict):
                ko = next((v for k, v in item.items() if "ko" in k.lower() or "한국어" in k), None)
                key = item.get("vlm_id") or item.get("en") or item.get("ambiguity_reason")
                if key is not None and ko is not None:
                    out[str(key)] = ko
        return out
    return {}


def to_korean(df):
    df = df.rename(columns={c: KO_COLS[c] for c in df.columns if c in KO_COLS})
    df = df.loc[:, ~df.columns.duplicated(keep="last")]      # 같은 뜻의 열이 둘이면 뒤쪽(한국어 VLM 결과)을 남김
    keep_en = {"번호", "정답", "모델 예측", "사람 판단", "VLM 추정", "VLM 2순위", "보이는 옷", "주요 옷"}
    for c in df.columns:
        if c not in keep_en and (df[c].dtype == object or pd.api.types.is_string_dtype(df[c])):
            df[c] = df[c].map(lambda v: KO_VALUES.get(str(v).strip(), v) if isinstance(v, str) else v)
    return df


with tabs[4]:
    targets = read_csv(VLM_DIR / "vlm_targets.csv")
    human = read_csv(VLM_DIR / "vlm_human_check.csv", encoding="utf-8-sig")
    vlm_ko = read_csv(VLM_DIR / "vlm_results_ko.csv", encoding="utf-8-sig")
    if targets is None or human is None:
        st.info("results/vlm/ 파일이 없어요.")
    else:
        h = human.merge(targets[["vlm_id", "image_path"]], on="vlm_id")
        h["그룹"] = np.where(h["사람_판단"] == h["true_name"], "분명 (모델이 놓침)",
                     np.where(h["vlm_id"].isin(["V12", "V13"]), "라벨 의심", "애매"))

        # 애매한 이유를 한국어로 (번호 또는 영어 문장으로 찾기, 없으면 원문)
        reason_ko = load_reason_ko()
        if "ambiguity_reason" in h.columns:
            h["ambiguity_reason"] = [reason_ko.get(str(i), reason_ko.get(str(r), r))
                                     for i, r in zip(h["vlm_id"], h["ambiguity_reason"])]

        # 한국어 VLM 결과가 있으면 그 열을 우선 사용 (사람 검증 파일과 겹치는 열은 한국어 쪽으로)
        if vlm_ko is not None and "vlm_id" in vlm_ko.columns:
            extra = vlm_ko.drop(columns=[c for c in ["image_path", "true_name", "pred_name"] if c in vlm_ko.columns])
            dup = [c for c in extra.columns if c != "vlm_id" and c in h.columns]
            h = h.drop(columns=dup).merge(extra, on="vlm_id", how="left")

        table = to_korean(h.drop(columns=["image_path"]))
        first = [c for c in ["번호", "정답", "모델 예측", "사람 판단", "그룹", "VLM 추정", "VLM 묘사 일치"] if c in table.columns]
        table = table[first + [c for c in table.columns if c not in first]]

        st.markdown("오분류 28장을 VLM이 정답·예측을 모른 채(blind) 묘사하고, **사람이 직접 검증**했다. VLM 판정은 보조 자료로만 사용했다.")
        c1, c2 = st.columns([1, 2])
        cnt = h["그룹"].value_counts().reset_index()
        cnt.columns = ["사람 판단", "장수"]
        c1.plotly_chart(px.bar(cnt, x="사람 판단", y="장수", text="장수", title="사람 검증 결과"))
        c2.dataframe(table, hide_index=True)

        vid = st.selectbox("사진 선택", h["vlm_id"].tolist())
        row = h[h["vlm_id"] == vid].iloc[0]
        c1, c2 = st.columns([1, 2])
        c1.image(str(DATA_DIR / row["image_path"]))
        c2.markdown(f"**정답:** {row['true_name']} · **사람 판단:** {row['사람_판단']} · **그룹:** {row['그룹']}")
        detail = table[table["번호"] == vid].T
        detail.columns = ["내용"]
        c2.dataframe(detail)

# ---------------- ⑥ 확신도·운영 ----------------
with tabs[5]:
    if test_preds is None or cfg is None:
        st.info("05_final_evaluation 결과가 필요해요.")
    else:
        st.warning(f"실제 기준 확신도 **{cfg['threshold']}**는 Validation으로 정하고 Test 전에 고정했다. "
                   "아래 슬라이더는 기준을 바꾸면 어떻게 달라지는지 보는 **탐색용**이다.")
        thr = st.slider("자동 처리 기준 확신도", 0.50, 0.995, float(cfg["threshold"]), 0.005)
        correct = test_preds["label"] == test_preds["pred"]
        auto = test_preds["confidence"] >= thr
        c = st.columns(4)
        c[0].metric("자동 처리 비율", f"{auto.mean():.1%}")
        c[1].metric("자동 처리 중 정확도", f"{correct[auto].mean():.2%}" if auto.any() else "-")
        c[2].metric("사람 확인 (장)", int((~auto).sum()))
        c[3].metric("자동으로 통과한 오류 (장)", int((~correct & auto).sum()))

        grid = np.round(np.arange(0.50, 0.996, 0.005), 3)
        curve = pd.DataFrame({
            "기준 확신도": grid,
            "자동 처리 비율": [(test_preds["confidence"] >= t).mean() for t in grid],
            "자동 처리 중 정확도": [correct[test_preds["confidence"] >= t].mean() for t in grid],
        })
        fig = px.line(curve, x="자동 처리 비율", y="자동 처리 중 정확도", hover_data=["기준 확신도"],
                      title="자동 처리 비율 vs 정확도 (Test) — 기준을 올리면 덜 자동화하고 더 정확해진다")
        fig.add_scatter(x=[auto.mean()], y=[correct[auto].mean()], mode="markers", marker_size=12, name=f"현재 {thr}")
        st.plotly_chart(fig)

        val_route = read_csv(RESULT_DIR / "calibration_route_val_fine.csv", index_col=0, encoding="utf-8-sig")
        if val_route is not None:
            st.subheader("기준 확신도를 정할 때 쓴 Validation 표")
            st.dataframe(val_route.round(4))