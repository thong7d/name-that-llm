"""Self-contained Phase 0 Baseline Submission Notebook for Kaggle (Offline, CPU).

Upload or paste into a Kaggle Notebook with:
- Internet: OFF
- Accelerator: None (CPU)
- Input: Competition `name-that-llm`
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

COMP_DIR = Path("/kaggle/input/competitions/name-that-llm")
if not COMP_DIR.exists():
    COMP_DIR = Path("/kaggle/input/name-that-llm")

train_df = pd.read_csv(COMP_DIR / "train.csv")
test_df = pd.read_csv(COMP_DIR / "test.csv")

vec = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    lowercase=False,
    min_df=2,
    max_features=60_000,
    sublinear_tf=True,
)
X_train = vec.fit_transform(train_df["text"].astype(str))
X_test = vec.transform(test_df["text"].astype(str))

clf = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced")
clf.fit(X_train, train_df["model"])

preds = clf.predict(X_test)
sub = pd.DataFrame({"id": test_df["id"], "model": preds})
out_path = Path("/kaggle/working/submission.parquet")
sub.to_parquet(out_path, index=False)

assert list(sub.columns) == ["id", "model"]
assert len(sub) == len(test_df)
assert not sub.isna().any().any()
print(f"Saved {len(sub)} predictions to {out_path}")
