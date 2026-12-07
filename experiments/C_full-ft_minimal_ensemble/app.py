"""패션 상품 이미지 의류 5종 분류: 결과 대시보드
저장된 실험 결과(results/, figures/)만 읽어서 보여준다. 실시간 추론은 하지 않는다.
실행: uv run streamlit run app.py --server.headless true
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw"
RES = ROOT / "results"
FIG_DIR = ROOT / "figures"
CLASSES = ["dress", "jacket", "pants", "skirt", "top"]
STRATEGY_KO = {"scratch": "Scratch", "fe": "Feature Extraction", "fe_mlp": "FE + fc 2층",
               "partial_ft": "Partial FT (layer4)", "full_ft": "Full FT"}
EXP_KO = {"base": "base (학습률 고정, 증강 없음)", "lr_cosine": "Cosine 주기 30", "res_288": "해상도 288",
          "aug_flip": "좌우 뒤집기", "lr_cosine15": "Cosine 주기 15", "ls0.1": "Label Smoothing 0.1 (교안 외)",
          "cos15_ls0.1": "Cosine 15 + LS 0.1"}

st.set_page_config(page_title="의류 분류 결과 대시보드", layout="wide")


# ---------------- 파일 읽기 (없으면 None) ----------------
@st.cache_data
def read_csv(path, **kw):
    path = Path(path)
    return pd.read_csv(path, **kw) if path.exists() else None


@st.cache_data
def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def show_image(col, image_path, caption):
    p = DATA_DIR / image_path
    if p.exists():
        col.image(str(p), caption=caption)
    else:
        col.caption(f"(이미지 없음) {caption}")


meta = read_csv(DATA_DIR / "metadata.csv")
test_pred = read_csv(RES / "final" / "test_predictions.csv")
if test_pred is not None:
    prob_cols = [f"prob_{c}" for c in CLASSES]
    test_pred["확신도"] = test_pred[prob_cols].max(axis=1)

st.title("패션 상품 이미지 의류 5종 분류")
st.caption("ResNet18 · Scratch vs Transfer Learning · 오류 분석 → 가설 → 개선 실험 → 최종 모델 · 모든 결정은 Validation, Test는 마지막에 1회")

tabs = st.tabs(["① 한눈에 보기", "② 학습 방식 비교", "③ 가설·실험 기록", "④ Test 결과와 오류 사진", "⑤ VLM 분석", "⑥ 확신도 탐색"])

# =====================================================================
# ① 한눈에 보기
# =====================================================================
with tabs[0]:
    ts = read_csv(RES / "final" / "test_summary.csv")
    c = st.columns(4)
    c[0].metric("팀 최종 모델 (실험 A) Test Macro F1", "0.9435")
    if ts is not None:
        fin = ts[ts["model"].str.contains("앙상블")].iloc[0]
        c[1].metric("이 저장소 (실험 C) Test Macro F1", f"{fin['Test Macro F1']:.4f}",
                    f"Val {fin['Val Macro F1']:.4f} → {fin['Val→Test']:+.4f}", delta_color="off")
    base = read_csv(RES / "baseline" / "summary.csv", header=[0, 1], index_col=0)
    if base is not None:
        f1 = base[("best_val_f1", "mean")]
        c[2].metric("Scratch → Full FT (Val)", f"{f1['scratch']:.3f} → {f1['full_ft']:.3f}", f"+{f1['full_ft'] - f1['scratch']:.3f}")
    c[3].metric("핵심 지표", "Val Macro F1", "학습 전에 결정", delta_color="off")

    st.markdown("""
**문제:** 판매자가 올린 상품 사진 1장으로 의류 유형 5종(dress · jacket · pants · skirt · top)을 분류해 카테고리 추천·검수에 쓴다.
어느 유형을 틀려도 똑같이 오등록이므로 5개 클래스를 같은 비중으로 보는 **Macro F1**을 핵심 지표로 정했다.

**데이터:** 12,842장 · 상품 7,495개 · 제공 분할 유지(Train 8,523 · Val 1,722 · Test 2,597) · 상품 단위 누수 0건 · 95.6%가 세로로 긴 사진 → **흰색 패딩**으로 비율 유지
""")
    st.subheader("4개 실험 비교 (같은 Val, 각자 Val로 확정 후 Test 1회)")
    st.dataframe(pd.DataFrame([
        ("A (팀 최종)", "Partial FT (layer2~4) + Label Smoothing 0.2 + Dropout 0.3", 0.9545, 0.9435, -0.0110),
        ("B", "Full FT + Cosine + 부분 보기 증강", 0.9475, 0.9416, -0.0060),
        ("C (이 저장소)", "Full FT seed 3개 앙상블", 0.9533, 0.9381, -0.0152),
        ("D", "Full FT + 좌우 반전 + ColorJitter", 0.9415, 0.9308, -0.0107),
    ], columns=["실험", "최종 모델", "Val Macro F1", "Test Macro F1", "Val→Test"]), hide_index=True)
    st.info("C는 Val에서 가장 높았지만 Test에서 가장 많이 떨어졌다. 출렁이는 학습 곡선에서 best epoch를 고르고, "
            "다시 앙상블 4개 중 Val 최고를 고르면서 Val 점수가 부풀려진 것으로 해석한다.")

    sample = FIG_DIR / "eda_class_samples.png"
    if sample.exists():
        with st.expander("클래스별 실제 이미지 보기"):
            st.image(str(sample))

# =====================================================================
# ② 학습 방식 비교
# =====================================================================
with tabs[1]:
    if base is None:
        st.info("results/baseline/summary.csv가 없어요. 03_baseline을 먼저 실행하세요.")
    else:
        tbl = pd.DataFrame({
            "전략": [STRATEGY_KO.get(i, i) for i in base.index],
            "Val Macro F1": [f"{m:.3f} ± {s:.3f}" for m, s in zip(base[("best_val_f1", "mean")], base[("best_val_f1", "std")])],
            "학습 파라미터 비율": [f"{r:.2%}" for r in base[("trainable_ratio", "")]] if ("trainable_ratio", "") in base.columns else None,
            "epoch당(초)": base[("sec_per_epoch", "mean")].round(1).values,
            "best epoch": base[("best_epoch", "mean")].round(1).values,
            "best까지(분)": base[("time_to_best_min", "mean")].round(1).values,
        })
        st.subheader("전략별 성능과 학습 시간 (seed 42·7·2024 평균 ± 표준편차, 30 epoch 고정)")
        st.dataframe(tbl, hide_index=True)
        st.caption("판정 규칙(실험 전에 결정): 평균 차이 > seed 표준편차일 때만 '더 좋다'")

        c1, c2 = st.columns(2)
        plot_df = pd.DataFrame({"전략": tbl["전략"], "Val Macro F1": base[("best_val_f1", "mean")].values,
                                "표준편차": base[("best_val_f1", "std")].values, "epoch당(초)": tbl["epoch당(초)"]})
        c1.plotly_chart(px.bar(plot_df, x="전략", y="Val Macro F1", error_y="표준편차", text_auto=".3f",
                               range_y=[0.8, 0.96], title="예측 성능"), width="stretch")
        c2.plotly_chart(px.bar(plot_df, x="전략", y="epoch당(초)", text_auto=".1f", title="학습 효율: epoch당 시간"),
                        width="stretch")

        st.subheader("학습 곡선")
        sel = st.multiselect("전략", list(STRATEGY_KO), default=["scratch", "fe", "full_ft"], format_func=STRATEGY_KO.get)
        seed = st.radio("seed", [42, 7, 2024], horizontal=True)
        long = []
        for s_ in sel:
            h = read_csv(RES / "baseline" / f"history_{s_}_s{seed}.csv")
            if h is not None:
                long.append(h.assign(전략=STRATEGY_KO[s_]))
        if long:
            hist = pd.concat(long)
            loss = hist.melt(id_vars=["epoch", "전략"], value_vars=["train_loss", "val_loss"], var_name="구분", value_name="loss")
            f1c = hist.melt(id_vars=["epoch", "전략"], value_vars=["train_f1", "val_f1"], var_name="구분", value_name="Macro F1")
            c1, c2 = st.columns(2)
            c1.plotly_chart(px.line(loss, x="epoch", y="loss", color="전략", line_dash="구분", title="Loss (점선 Train / 실선 Val)",
                                    line_dash_map={"train_loss": "dot", "val_loss": "solid"}), width="stretch")
            c2.plotly_chart(px.line(f1c, x="epoch", y="Macro F1", color="전략", line_dash="구분", title="Macro F1 (점선 Train / 실선 Val)",
                                    line_dash_map={"train_f1": "dot", "val_f1": "solid"}), width="stretch")
            st.caption("Scratch: 15 epoch 이후 Val Loss 출렁임 · FE: Train·Val 모두 정체(과소적합) · Full FT: Train Loss ≈ 0, "
                       "Val Loss는 1~3 epoch 최저 후 상승하지만 F1은 유지 (과신)")

        kp = read_csv(RES / "baseline" / "key_pair_confusions.csv")
        if kp is not None:
            st.subheader("주요 혼동 쌍 (Val, seed 42)")
            kp["전략"] = kp["strategy"].map(STRATEGY_KO)
            st.dataframe(kp.drop(columns=["strategy"]).set_index("전략"))
            st.caption("모든 전략에서 같은 세 쌍(top↔jacket, top↔dress, pants→skirt)이 오류의 68~75%")

# =====================================================================
# ③ 가설·실험 기록
# =====================================================================
with tabs[2]:
    log = pd.DataFrame([
        ("전처리", "흰색 패딩", "늘리면 실루엣이 찌그러지고 자르면 기장이 사라진다", "95.6%가 세로로 긴 사진", "채택"),
        ("학습 방식", "Scratch vs TL", "사전학습 특징을 쓰면 더 정확하다", "0.863 → 0.939 (Full FT)", "지지"),
        ("학습 방식", "FE가 유리할 것", "옷 사진은 ImageNet과 비슷하고 데이터가 적다", "FE 0.880 < Partial 0.931 < Full 0.939", "불일치"),
        ("튜닝", "FE에 fc 추가", "fc 1개로는 고정 특징을 충분히 나누지 못한다", "0.880 → 0.887 (> 표준편차 0.004)", "개선"),
        ("튜닝", "Cosine 주기 30", "학습률을 줄이면 출렁임이 줄어든다", "+0.0049, 일찍 멈춘 seed는 효과 없음", "개선"),
        ("튜닝", "Cosine 주기 15", "주기를 학습 길이에 맞추면 모든 seed가 감소 구간을 거친다", "+0.0060, 표준편차 0.0035 → 0.0026", "개선"),
        ("개선", "해상도 288", "VLM: 단서는 작은 디테일 → 해상도를 올리면 덜 놓친다", "+0.0023 (jacket→top 33 → 24, pants→skirt 9 → 22)", "차이 없음"),
        ("개선", "좌우 뒤집기", "조기 과적합을 늦춘다", "−0.0037", "악화"),
        ("개선 (교안 외)", "Label Smoothing 0.1", "Val Loss↑·F1 유지 = 과신 → 목표를 0.92로 낮추면 경계 사진에서 덜 틀린다", "+0.0068, Val Loss 평평, jacket→top 33 → 21", "개선"),
        ("개선", "Cosine 15 + LS 0.1", "서로 다른 문제(흔들림, 과신)를 고치므로 더해진다", "+0.0094 (LS 단독 대비 +0.0027)", "개선 · 일부만 더해짐"),
        ("추가 분석 (교안 외)", "seed 앙상블", "흔들림을 줄인 모델일수록 앙상블 이득이 작다", "이득 +0.0170 → +0.0035 (흔들림 153 → 69)", "예측과 일치"),
        ("Test", "최종 평가 1회", "Val로 정한 결정이 Test에서도 유지된다", "Val 0.9533 → Test 0.9381, 앙상블 효과는 유지", "하락 최대"),
    ], columns=["단계", "실험", "가설", "결과 (Val, 마지막 행만 Test)", "판정"])
    st.dataframe(log, hide_index=True)

    frames = [read_csv(RES / d / "summary_improve.csv") for d in ["improve_es", "improve_ls"]]
    frames = [f for f in frames if f is not None]
    if frames:
        imp = pd.concat(frames).drop_duplicates("experiment").set_index("experiment")
        imp.index = [EXP_KO.get(i, i) for i in imp.index]
        st.subheader("개선 실험 판정 (Full FT, Early Stopping, seed 3개, base 대비)")
        st.dataframe(imp[["f1_mean", "f1_std", "ΔF1", "판정", "best_epoch", "sec_per_epoch"]].rename(columns={
            "f1_mean": "Val F1 평균", "f1_std": "표준편차", "best_epoch": "best epoch", "sec_per_epoch": "epoch당(초)"}))
        fig = px.bar(imp.reset_index(), x="index", y="f1_mean", error_y="f1_std", text_auto=".4f", range_y=[0.92, 0.955],
                     labels={"index": "실험", "f1_mean": "Val Macro F1"}, title="개선 실험 (막대: 평균, 선: seed 표준편차)")
        fig.add_hline(y=imp.iloc[0]["f1_mean"], line_dash="dash", annotation_text="base")
        st.plotly_chart(fig, width="stretch")

    details = [read_csv(RES / d / "detail_improve.csv") for d in ["improve_es", "improve_ls"]]
    details = [d for d in details if d is not None]
    if details:
        det = pd.concat(details).drop_duplicates("experiment").set_index("experiment")
        det.index = [EXP_KO.get(i, i) for i in det.index]
        st.subheader("클래스별 F1과 혼동 건수 (seed 42)")
        st.dataframe(det)
        st.caption("pants→skirt는 늘고 skirt→pants는 줄어 쌍 합계는 비슷 → 오류가 늘었다기보다 판단 경계가 skirt 쪽으로 이동")

    ens = read_csv(RES / "improve_ls" / "ensemble_compare.csv")
    if ens is not None:
        st.subheader("추가 분석 (교안 외): 앙상블은 '다르게 틀릴 때' 효과가 크다")
        ens["실험"] = ens["experiment"].map(EXP_KO)
        long = ens.melt(id_vars="실험", value_vars=["단일 평균", "앙상블"], var_name="구분", value_name="Val Macro F1")
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.bar(long, x="실험", y="Val Macro F1", color="구분", barmode="group", text_auto=".4f",
                               range_y=[0.93, 0.956], title="단일 모델과 앙상블의 순위가 뒤집힘"), width="stretch")
        c2.plotly_chart(px.scatter(ens, x="일부만 틀림", y="앙상블 이득", text="실험", title="흔들림(일부만 틀린 사진)이 클수록 앙상블 이득이 큼")
                        .update_traces(textposition="top center", marker_size=12), width="stretch")
        st.dataframe(ens.drop(columns=["experiment"]).set_index("실험"))

# =====================================================================
# ④ Test 결과와 오류 사진
# =====================================================================
with tabs[3]:
    if test_pred is None:
        st.info("results/final/test_predictions.csv가 없어요. 06_final_test를 먼저 실행하세요.")
    else:
        st.caption("실험 C 최종 모델(seed 3개 앙상블)의 Test 결과 · Test 결과는 해석에만 쓰고 모델 선택에는 쓰지 않았다")
        ts = read_csv(RES / "final" / "test_summary.csv")
        pc = read_csv(RES / "final" / "test_per_class.csv", index_col=0)
        c1, c2 = st.columns([1, 1])
        if ts is not None:
            c1.subheader("Val → Test")
            c1.dataframe(ts.set_index("model"))
        if pc is not None:
            c2.subheader("클래스별 (Test)")
            c2.dataframe(pc.round(3))

        cm = confusion_matrix(test_pred["category"], test_pred["pred"], labels=CLASSES)
        c1, c2 = st.columns([1, 1])
        c1.plotly_chart(px.imshow(cm, x=CLASSES, y=CLASSES, text_auto=True, color_continuous_scale="Blues",
                                  labels=dict(x="예측", y="실제", color="장수"), title="Test Confusion Matrix"), width="stretch")
        sub = read_csv(RES / "final" / "test_subcategory_recall.csv")
        if sub is not None:
            c2.subheader("세부 유형별 Recall (낮은 순, 10장 이상)")
            c2.dataframe(sub.head(12), hide_index=True)

        st.subheader("오류 사진 보기")
        err = test_pred[~test_pred["correct"]].copy()
        pairs = err.groupby(["category", "pred"]).size().sort_values(ascending=False)
        choice = st.selectbox("오분류 유형 (실제 → 예측)", [f"{a} → {b} ({n}장)" for (a, b), n in pairs.items()])
        a, b = choice.split(" (")[0].split(" → ")
        order = st.radio("정렬", ["확신하며 틀린 순", "확신 낮은 순"], horizontal=True)
        show = err[(err["category"] == a) & (err["pred"] == b)].sort_values("확신도", ascending=(order == "확신 낮은 순"))
        same_product = st.checkbox("같은 상품의 다른 사진도 함께 보기", value=True)

        for r in show.head(12).itertuples():
            cols = st.columns([1, 1, 2])
            seeds = f"seed별 예측: {r.pred_s42} / {r.pred_s7} / {r.pred_s2024}"
            show_image(cols[0], r.image_path, f"정답 {r.category} → 예측 {r.pred} ({r.확신도:.2f})")
            if same_product and meta is not None:
                mates = meta[(meta["product_id"] == r.product_id) & (meta["image_id"] != r.image_id)]
                if len(mates):
                    m = mates.iloc[0]
                    mate_pred = test_pred.loc[test_pred["image_id"] == m["image_id"], "pred"]
                    mp = mate_pred.iloc[0] if len(mate_pred) else "-"
                    show_image(cols[1], m["image_path"], f"같은 상품의 다른 사진 · 예측 {mp}")
                else:
                    cols[1].caption("같은 상품의 다른 사진 없음")
            cols[2].markdown(f"**세부 유형:** {r.subcategory}  \n**{seeds}**  \n"
                             + " · ".join(f"{c} {getattr(r, 'prob_' + c):.2f}" for c in CLASSES))
            st.divider()

# =====================================================================
# ⑤ VLM 분석
# =====================================================================
YES_NO = {"yes": "예", "no": "아니오", "unclear": "불분명"}
CHECK_KO = {"front_opening_visible": "앞여밈 보임", "has_sleeves": "소매 있음", "thick_or_structured_fabric": "두껍고 구조적인 소재",
            "inner_layer_visible": "안에 다른 옷 보임", "back_view": "뒷모습", "multiple_garments_visible": "여러 옷이 보임",
            "garment_fully_visible": "옷 전체가 보임"}
CONF_KO = {"high": "높음", "medium": "중간", "low": "낮음"}

with tabs[4]:
    vlm = read_csv(RES / "vlm_results.csv")
    if vlm is None:
        st.info("results/vlm_results.csv가 없어요. 04_error_analysis_vlm을 먼저 실행하세요.")
    else:
        st.markdown("Val에서 혼동 4방향 × (**틀린 사진 10장 + 같은 세부 유형의 맞힌 사진 10장**)을 골라, "
                    "`gpt-5.6-luna`에게 **정답과 모델 예측을 숨긴 채** 체크리스트로 답하게 했다. VLM 결과는 원인 확정이 아니라 가설을 세우는 데만 썼다.")
        wrong = vlm[vlm["result"] == "wrong"].copy()
        wrong["VLM 판단"] = np.where(wrong["vlm_class"] == wrong["category"], "VLM = 정답 (모델이 단서를 놓침)",
                             np.where(wrong["vlm_class"] == wrong["pred"], "VLM = 모델 예측 (사진만으로 애매)", "다른 클래스"))
        ct = pd.crosstab(wrong["group"], wrong["VLM 판단"])
        c1, c2 = st.columns([1, 1])
        c1.subheader("틀린 사진에 대한 VLM 판단")
        c1.dataframe(ct)
        c2.plotly_chart(px.bar(ct.reset_index().melt(id_vars="group", var_name="VLM 판단", value_name="장수"),
                               x="group", y="장수", color="VLM 판단", title="그룹별 VLM 판단 (각 10장)"), width="stretch")

        rate = (vlm.assign(**{c: vlm[c].eq("yes") for c in CHECK_KO})
                .groupby(["group", "result"])[list(CHECK_KO)].mean().round(2).rename(columns=CHECK_KO))
        st.subheader("체크리스트 '예' 비율: 틀린 사진 vs 같은 세부 유형의 맞힌 사진")
        st.dataframe(rate)
        st.caption("jacket→top: 뒷모습 0.70 vs 0.30, 앞여밈 보임 0.30 vs 0.70 · pants→skirt: 옷 전체가 보임 0.30 vs 0.60")

        st.subheader("사진별로 보기")
        g = st.selectbox("그룹", sorted(vlm["group"].unique()))
        res_sel = st.radio("구분", ["wrong", "correct"], format_func={"wrong": "틀린 사진", "correct": "맞힌 사진"}.get, horizontal=True)
        part = vlm[(vlm["group"] == g) & (vlm["result"] == res_sel)]
        for r in part.itertuples():
            cols = st.columns([1, 3])
            show_image(cols[0], r.image_path, f"정답 {r.category} · 모델 {r.pred} ({r.pred_conf:.2f})")
            checks = " · ".join(f"{ko} {YES_NO.get(str(getattr(r, en)), getattr(r, en))}" for en, ko in CHECK_KO.items())
            cols[1].markdown(f"**VLM 판단:** {r.vlm_class} (확신 {CONF_KO.get(r.confidence, r.confidence)})  \n"
                             f"**VLM 설명:** {r.reason_ko}  \n**체크리스트:** {checks}  \n세부 유형: {r.subcategory}")
            st.divider()

# =====================================================================
# ⑥ 확신도 탐색
# =====================================================================
with tabs[5]:
    if test_pred is None:
        st.info("06_final_test 결과가 필요해요.")
    else:
        st.warning("이 탭은 **탐색용**이다. 기준 확신도는 Validation으로 정하지 않았으므로, 여기서 고른 값을 실제 운영 기준이나 결과로 쓰지 않는다.")
        thr = st.slider("자동 등록 기준 확신도", 0.50, 0.995, 0.95, 0.005)
        auto = test_pred["확신도"] >= thr
        ok = test_pred["correct"]
        c = st.columns(4)
        c[0].metric("자동 등록 비율", f"{auto.mean():.1%}")
        c[1].metric("자동 등록 중 정확도", f"{ok[auto].mean():.2%}" if auto.any() else "-")
        c[2].metric("사람 확인 (장)", int((~auto).sum()))
        c[3].metric("자동으로 통과한 오류 (장)", int((~ok & auto).sum()))

        grid = np.round(np.arange(0.50, 0.996, 0.005), 3)
        curve = pd.DataFrame({"기준 확신도": grid,
                              "자동 등록 비율": [(test_pred["확신도"] >= t).mean() for t in grid],
                              "자동 등록 중 정확도": [ok[test_pred["확신도"] >= t].mean() for t in grid]})
        fig = px.line(curve, x="자동 등록 비율", y="자동 등록 중 정확도", hover_data=["기준 확신도"],
                      title="기준을 올리면 덜 자동화하고 더 정확해진다 (Test, 탐색용)")
        fig.add_scatter(x=[auto.mean()], y=[ok[auto].mean()], mode="markers", marker_size=12, name=f"현재 {thr}")
        st.plotly_chart(fig, width="stretch")
        st.caption("틀린 사진 중 확신도 0.95 이상이 많다 → base 모델에 과신이 남아 있다는 뜻 (LS를 쓰면 확신도 분포가 달라짐)")
