from pathlib import Path
from joblib import load
import json

class EmailClassifier:
    def __init__(self, artifacts_dir: str | Path = "artifacts"):
        self.dir = Path(artifacts_dir)
        self.pipe = load(self.dir / "model.joblib")
        self.labels = json.loads((self.dir / "labels.json").read_text())
        self.threshold = json.loads((self.dir / "threshold.json").read_text())["confidence_threshold"]

    def predict(self, subject: str, body: str):
        text = (subject or "") + " " + (body or "")
        label = self.pipe.predict([text])[0]
        proba = None
        if hasattr(self.pipe.named_steps["clf"], "predict_proba"):
            ps = self.pipe.predict_proba([text])[0]
            proba = float(max(ps))
        else:
            proba = 0.66
        return {"label": label, "confidence": proba}
