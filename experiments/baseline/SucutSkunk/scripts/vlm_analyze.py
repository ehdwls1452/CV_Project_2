"""STEP 7: VLM 보조 분석 (Val만, 가설 도출용).

실행 (저장소 루트):
  python -m scripts.vlm_analyze select --run <run_dir> [--n-wrong 6] [--n-correct 2] [--tag step7]
  python -m scripts.vlm_analyze run    --tag step7 [--dry-run] [--limit N] [--repeat-ids id1 id2 ...]
  python -m scripts.vlm_analyze table  --tag step7

- 5장 노트 기준
  - Blind 질문: 정답·예측 라벨, 파일 이름, subcategory를 VLM에 주지 않습니다.
  - 선택지형 Pydantic 스키마(각 필드에 unknown). 확인할 수 없으면 unknown, 추측 금지를 프롬프트에 적습니다.
  - OpenAI Responses API + Base64 이미지(`client.responses.parse(..., text_format=...)`).
  - 3단계 검증: 요청 성공 여부(api_error) → 스키마(parse_none/refusal) → 내용(사람이 이미지와 대조, table의 verify 열).
  - 실패는 status 열로 분리하고, 원본 응답은 jsonl로 보관합니다(이미지 Base64는 저장하지 않음).
  - VLM 출력은 Ground Truth나 확정 원인이 아닙니다. 모델 입력·라벨로 쓰지 않습니다.
- API 키와 모델명은 `.env`(Git 제외)에 둡니다: OPENAI_API_KEY=..., VLM_MODEL=...
- 산출물: outputs/analysis/<tag>/ (targets.csv, vlm_results.csv, vlm_raw.jsonl, vlm_table.csv, prompt.txt)
"""
import argparse
import base64
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from src.data import CLASS_NAMES, DATA_ROOT, load_metadata

ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = ROOT / "outputs" / "analysis"
SEED = 42

# ---------------------------------------------------------------- 스키마·프롬프트
Garment = Literal["dress", "jacket", "pants", "skirt", "top", "other", "unknown"]
YesNo = Literal["yes", "no", "unknown"]


class GarmentObservation(BaseModel):
    """5장 2강 2-1 초안 + STEP 6 혼동 쌍(top↔jacket, pants→skirt, top↔dress)에 맞춘 필드."""
    visible_garments: list[Garment] = Field(description="이미지에 보이는 의류 종류 전부")
    dominant_garment: Garment = Field(description="화면에서 면적이 가장 큰 의류")
    worn_by_person: YesNo
    hem_position: Literal["above_waist", "waist_to_hip", "hip_to_knee", "knee_to_ankle", "ankle_or_below",
                          "not_visible", "unknown"] = Field(description="가장 큰 의류의 밑단 위치(사람 몸 기준)")
    legs_separated: Literal["yes", "no", "not_applicable", "unknown"] = Field(
        description="하의가 두 다리로 나뉘어 있는지")
    leg_width: Literal["narrow", "regular", "wide", "not_applicable", "unknown"]
    front_opening: YesNo = Field(description="앞이 열리는 구조(지퍼·단추 여밈, 열린 앞판)")
    collar_or_lapel: YesNo
    layered_over_other: YesNo = Field(description="가장 큰 의류가 다른 옷 위에 겹쳐 입혀져 있는지")
    sleeves: Literal["none", "short", "long", "unknown"]
    cut_off_parts: list[Literal["neckline", "shoulders", "sleeves", "waist", "hem", "none", "unknown"]] = Field(
        description="이미지 경계에서 잘려 보이지 않는 의류 부위")
    background: Literal["plain_light", "plain_dark", "scene", "unknown"]
    image_quality: Literal["clear", "blurry_or_low_res", "unknown"]
    notes: str | None = Field(default=None, description="기타 관찰 한 문장 이내")


PROMPT = """You are describing a fashion product photo for an error-analysis study.

Task: Fill in every field of the schema using ONLY what is directly visible in the image.

Rules:
- Do not guess. If a field cannot be determined from the image, answer "unknown".
- "dominant_garment" is the garment that occupies the largest area of the image.
- "hem_position" refers to the dominant garment, relative to the wearer's body. If there is no body, estimate from the garment's own proportions only when clear; otherwise "unknown". If the hem is outside the image, use "not_visible".
- "cut_off_parts" lists parts of the dominant garment that are cut by the image border. Use ["none"] if the whole garment is visible.
- Do not infer brand, material, or price.
- "notes": at most one short sentence, or null.
"""


# ---------------------------------------------------------------- 공통
def load_env(path: Path = ROOT / ".env"):
    """.env의 KEY=VALUE를 환경변수로 (이미 있는 값은 유지). 새 라이브러리 없이 처리합니다."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def val_meta() -> pd.DataFrame:
    df = load_metadata()  # train/val만
    assert (df["split"] != "test").all()
    return df[df["split"] == "val"].set_index("image_id")


def image_data_url(rel_path: str) -> str:
    assert "/val/" in rel_path.replace("\\", "/"), f"val 이미지만 보낼 수 있습니다: {rel_path}"
    b64 = base64.b64encode((DATA_ROOT / rel_path).read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


# ---------------------------------------------------------------- select
def cmd_select(args):
    """클래스별 ① 확신 높은 오답 ② margin 작은 오답 ③ 정답 대조군(무작위)."""
    run_dir = Path(args.run)
    pred = pd.read_csv(run_dir / "val_predictions.csv").set_index("image_id")
    meta = val_meta()
    df = pred.join(meta[["subcategory", "image_path"]])
    df["correct"] = df["label"] == df["pred"]
    half = args.n_wrong // 2
    picks = []
    for c in range(len(CLASS_NAMES)):
        w = df[(df["label"] == c) & ~df["correct"]]
        hi = w.sort_values("top1_prob", ascending=False).head(half).assign(reason="high_conf_wrong")
        lo = w.drop(hi.index).sort_values("margin").head(args.n_wrong - len(hi)).assign(reason="low_margin_wrong")
        ok = df[(df["label"] == c) & df["correct"]].sample(n=args.n_correct, random_state=SEED) \
            .assign(reason="correct_reference")
        picks += [hi, lo, ok]
    t = pd.concat(picks).reset_index()
    t["true"] = t["label"].map(lambda i: CLASS_NAMES[i])
    t["pred_name"] = t["pred"].map(lambda i: CLASS_NAMES[i])
    out = ANALYSIS_DIR / args.tag
    out.mkdir(parents=True, exist_ok=True)
    t[["image_id", "true", "pred_name", "correct", "top1_prob", "margin", "subcategory", "reason"]].assign(
        source_run=run_dir.name).to_csv(out / "targets.csv", index=False)
    (out / "prompt.txt").write_text(PROMPT + "\n\n# schema\n" + json.dumps(
        GarmentObservation.model_json_schema(), indent=1, ensure_ascii=False), encoding="utf-8")
    print(t.groupby(["true", "reason"]).size().unstack(fill_value=0).to_string())
    print(f"→ {out / 'targets.csv'} ({len(t)}장), 프롬프트·스키마 → {out / 'prompt.txt'}")


# ---------------------------------------------------------------- run
def call_vlm(client, model: str, data_url: str):
    from openai import OpenAIError
    try:
        resp = client.responses.parse(
            model=model,
            input=[{"role": "user", "content": [
                {"type": "input_text", "text": PROMPT},
                {"type": "input_image", "image_url": data_url},
            ]}],
            text_format=GarmentObservation,
        )
    except OpenAIError as e:
        return "api_error", None, {"error": repr(e)}
    raw = json.loads(resp.model_dump_json())
    if resp.output_parsed is None:
        return ("refusal" if "refusal" in json.dumps(raw) else "parse_none"), None, raw
    return "ok", resp.output_parsed, raw


def cmd_run(args):
    out = ANALYSIS_DIR / args.tag
    targets = pd.read_csv(out / "targets.csv")
    paths = val_meta()["image_path"]
    res_path, raw_path = out / "vlm_results.csv", out / "vlm_raw.jsonl"
    done = pd.read_csv(res_path) if res_path.exists() else pd.DataFrame(columns=["image_id", "call", "status"])
    ok_ids = set(done.loc[done["status"] == "ok", "image_id"])

    jobs = [(i, 1) for i in targets["image_id"] if i not in ok_ids]  # 성공한 것은 건너뜀(재실행 가능)
    if args.repeat_ids:  # 같은 이미지를 한 번 더 호출해 답이 같은지 확인(5장 2강 2-3, 선택)
        jobs += [(i, 2) for i in args.repeat_ids if not ((done["image_id"] == i) & (done["call"] == 2)).any()]
    if args.limit:
        jobs = jobs[:args.limit]
    load_env()
    model = os.environ.get("VLM_MODEL")
    print(f"호출 예정 {len(jobs)}건, 모델={model}")
    if args.dry_run:
        print(PROMPT)
        return
    if not os.environ.get("OPENAI_API_KEY") or not model:
        raise SystemExit(".env에 OPENAI_API_KEY와 VLM_MODEL을 넣어 주세요(Git 제외 파일).")
    from openai import OpenAI
    client = OpenAI()

    rows = []
    with raw_path.open("a", encoding="utf-8") as fraw:
        for k, (iid, call) in enumerate(jobs, 1):
            status, parsed, raw = call_vlm(client, model, image_data_url(paths[iid]))
            ts = datetime.now().isoformat(timespec="seconds")
            fraw.write(json.dumps({"image_id": iid, "call": call, "status": status, "model": model, "time": ts,
                                   "response": raw}, ensure_ascii=False) + "\n")
            row = {"image_id": iid, "call": call, "status": status, "model": model, "time": ts}
            if parsed is not None:
                d = parsed.model_dump()
                for key in ("visible_garments", "cut_off_parts"):
                    d[key] = ";".join(d[key])
                row.update(d)
            rows.append(row)
            print(f"[{k}/{len(jobs)}] {iid} {status}")
            time.sleep(args.sleep)
    all_rows = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    all_rows.to_csv(res_path, index=False)
    print(all_rows.groupby("status").size().to_string())


# ---------------------------------------------------------------- table
def cmd_table(args):
    """CLAUDE.md 고정 컬럼 표. '특징'은 VLM 관찰, '가능한 오류 요인'·'추가 확인할 점'은 분석자가 채웁니다.
    verify_* 열에는 사람이 이미지와 대조한 결과(ok / wrong / unclear)를 적습니다."""
    out = ANALYSIS_DIR / args.tag
    t = pd.read_csv(out / "targets.csv")
    r = pd.read_csv(out / "vlm_results.csv")
    r1 = r[(r["call"] == 1) & (r["status"] == "ok")].drop_duplicates("image_id", keep="last").set_index("image_id")

    def feat(iid):
        if iid not in r1.index:
            return "(VLM 실패)"
        x = r1.loc[iid]
        return (f"보이는 의류 {x['visible_garments']} / 최대 {x['dominant_garment']} / 착용 {x['worn_by_person']} / "
                f"밑단 {x['hem_position']} / 다리 분리 {x['legs_separated']}({x['leg_width']}) / "
                f"앞여밈 {x['front_opening']} / 칼라 {x['collar_or_lapel']} / 겹쳐입음 {x['layered_over_other']} / "
                f"소매 {x['sleeves']} / 잘림 {x['cut_off_parts']} / 배경 {x['background']}")

    table = pd.DataFrame({
        "이미지 ID": t["image_id"], "정답": t["true"], "예측": t["pred_name"],
        "정답 여부": t["correct"].map({True: "O", False: "X"}), "선정 이유": t["reason"],
        "특징 (VLM 관찰)": t["image_id"].map(feat),
        "가능한 오류 요인 (분석자 가설)": "", "추가 확인할 점": "",
        "verify_dominant": "", "verify_hem": "", "verify_cut": "", "verify_other": "",
    })
    table.to_csv(out / "vlm_table.csv", index=False, encoding="utf-8-sig")
    print(f"→ {out / 'vlm_table.csv'} ({len(table)}행, VLM 실패 {int((table['특징 (VLM 관찰)'] == '(VLM 실패)').sum())})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("--run", required=True)
    p.add_argument("--n-wrong", type=int, default=6)
    p.add_argument("--n-correct", type=int, default=2)
    p.add_argument("--tag", default="step7")
    p = sub.add_parser("run")
    p.add_argument("--tag", default="step7")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--sleep", type=float, default=0.5)
    p.add_argument("--repeat-ids", nargs="*")
    p = sub.add_parser("table")
    p.add_argument("--tag", default="step7")
    args = ap.parse_args()
    {"select": cmd_select, "run": cmd_run, "table": cmd_table}[args.cmd](args)


if __name__ == "__main__":
    main()
