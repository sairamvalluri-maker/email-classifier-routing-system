import argparse, pandas as pd, json
from src.models.infer import EmailClassifier
from src.routing.logic import decide_route

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/sample_emails.csv")
    args = ap.parse_args()

    clf = EmailClassifier(artifacts_dir="artifacts")
    df = pd.read_csv(args.data)
    df["text"] = (df["subject"].fillna("") + " " + df["body"].fillna("")).str.strip()
    preds = []
    for _, row in df.iterrows():
        p = clf.predict(row["subject"], row["body"])
        route = decide_route(p["label"], p["confidence"], row["text"], threshold=clf.threshold)
        preds.append({"pred": p["label"], "conf": p["confidence"], "route": route})
    print(json.dumps(preds[:5], indent=2))

if __name__ == "__main__":
    main()
