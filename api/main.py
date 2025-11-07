from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.models.infer import EmailClassifier
from src.routing.logic import decide_route

clf = EmailClassifier(artifacts_dir="artifacts")
app = FastAPI(title="Email Classifier & Router")

class EmailIn(BaseModel):
    subject: str = Field("", description="Email subject")
    body: str = Field("", description="Email body")

@app.post("/predict")
def predict(email: EmailIn):
    res = clf.predict(email.subject, email.body)
    return {"ok": True, "prediction": res}

@app.post("/route")
def route(email: EmailIn):
    res = clf.predict(email.subject, email.body)
    text = (email.subject or "") + " " + (email.body or "")
    team = decide_route(res["label"], res["confidence"], text, threshold=clf.threshold)
    return {"ok": True, "prediction": res, "route": team}

from pathlib import Path
from subprocess import run, CalledProcessError

class TrainIn(BaseModel):
    csv_path: str = Field(..., description="Path to training CSV with columns: subject,body,label")

@app.post("/train")
def train(inp: TrainIn):
    path = Path(inp.csv_path)
    if not path.exists():
        return {"ok": False, "error": f"file not found: {path}"}
    try:
        cp = run(["python","-m","src.models.train","--data", str(path), "--outdir","artifacts"], capture_output=True, text=True, check=True)
        global clf
        clf = EmailClassifier(artifacts_dir="artifacts")
        return {"ok": True, "stdout": cp.stdout}
    except CalledProcessError as e:
        return {"ok": False, "stdout": e.stdout, "stderr": e.stderr}
