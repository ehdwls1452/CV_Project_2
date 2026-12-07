"""train/val 메타데이터 요약 (data_check.md 3절 수치의 출처).

실행: python -m scripts.check_metadata
"""
from src.data import load_metadata


def main():
    df = load_metadata()  # train/val만
    print("rows", len(df), df["split"].value_counts().to_dict())
    print("products", df["product_id"].nunique())
    print("crop_applied", df["crop_applied"].value_counts().to_dict())
    print("image_source", df["image_source"].value_counts().to_dict())

    ar = df["width"] / df["height"]
    for name, s in [("width", df["width"]), ("height", df["height"]), ("aspect", ar)]:
        print(name, round(s.min(), 2), round(s.median(), 2), round(s.max(), 2))

    print("images_per_product", df.groupby("product_id").size().value_counts().sort_index().to_dict())

    # 상품 ID 일관성: 한 상품 안에서 split·라벨·subcategory가 하나인지, group_id와 1:1인지
    per_pid = df.groupby("product_id")[["split", "target_id", "subcategory", "group_id"]].nunique()
    print("products_with_multiple", {c: int((per_pid[c] > 1).sum()) for c in per_pid.columns})
    print("groups", df["group_id"].nunique(), "groups_with_multiple_products", int((df.groupby("group_id")["product_id"].nunique() > 1).sum()))

    # 분할·클래스별 상품당 이미지 수
    n_img = df.groupby("product_id").size().rename("n")
    prod = df.drop_duplicates("product_id").set_index("product_id")[["split", "target_id"]].join(n_img)
    t = prod.groupby(["split", "target_id", "n"]).size().unstack("n", fill_value=0)
    t["two_ratio"] = (t[2] / t.sum(axis=1)).round(3)
    print(t.to_string())

    sub = df.groupby(["category", "subcategory"]).size()
    for cat, g in sub.groupby(level=0):
        print(cat, ", ".join(f"{s} {n}" for (_, s), n in g.items()))


if __name__ == "__main__":
    main()
