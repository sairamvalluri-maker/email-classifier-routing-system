from typing import Literal

Team = Literal["billing","support","hr","tech","unknown","manual_review"]

RULES = [
    ("billing", ["invoice","refund","billing","charge","credit","payment"]),
    ("support", ["password","reset","help","support","login","account"]),
    ("tech", ["api","integrate","crash","bug","error","deploy","server"]),
    ("hr", ["payroll","benefits","career","job","recruit","hiring"]),
]

def rule_based_route(text: str) -> Team:
    t = text.lower()
    for team, kws in RULES:
        if any(k in t for k in kws):
            return team  # type: ignore
    return "unknown"

def decide_route(pred_label: str, confidence: float, text: str, threshold: float = 0.70) -> Team:
    if confidence >= threshold:
        return pred_label  # type: ignore
    rb = rule_based_route(text)
    if rb != "unknown":
        return rb
    return "manual_review"
