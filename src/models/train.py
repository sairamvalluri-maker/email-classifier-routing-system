import argparse, json
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from joblib import dump

LABELS = ["billing","support","hr","tech"]

def load_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["text"] = (df["subject"].fillna("") + " " + df["body"].fillna("")).str.strip()
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/sample_emails.csv")
    ap.add_argument("--outdir", type=str, default="artifacts")
    ap.add_argument("--max_features", type=int, default=20000)
    ap.add_argument("--C", type=float, default=2.0)
    args = ap.parse_args()

    df = load_data(args.data)
    X = df["text"].values
    y = df["label"].values

    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=42)

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=args.max_features, ngram_range=(1,2))),
        ("clf", LogisticRegression(max_iter=200, C=args.C))
    ])
    pipe.fit(Xtr, ytr)
    preds = pipe.predict(Xva)

    report = classification_report(yva, preds, labels=LABELS, output_dict=True, zero_division=0)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    dump(pipe, outdir / "model.joblib")
    (outdir / "labels.json").write_text(json.dumps(LABELS, indent=2))
    (outdir / "report.json").write_text(json.dumps(report, indent=2))
    (outdir / "threshold.json").write_text(json.dumps({"confidence_threshold": 0.70}, indent=2))

    print("[train] saved model + labels + threshold to", outdir)

if __name__ == "__main__":
    main()
