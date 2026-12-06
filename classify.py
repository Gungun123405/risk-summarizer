import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save plots without opening a window
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

os.makedirs("evaluation", exist_ok=True)

df = pd.read_csv("combined_news_data_clean.csv")
X, y = df["text"], df["category"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=20000)),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

pipe.fit(X_train, y_train)
base_pred = pipe.predict(X_test)
print("BASELINE  acc: %.4f  macro-F1: %.4f  weighted-F1: %.4f" % (
    accuracy_score(y_test, base_pred),
    f1_score(y_test, base_pred, average="macro"),
    f1_score(y_test, base_pred, average="weighted")))

param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__stop_words": [None, "english"],
    "clf__C": [0.5, 1, 4],
}
search = GridSearchCV(pipe, param_grid, cv=3, scoring="f1_macro", n_jobs=-1, verbose=1)
search.fit(X_train, y_train)
print("Best params:", search.best_params_)
print("Best CV macro-F1: %.4f" % search.best_score_)
best = search.best_estimator_

y_pred = best.predict(X_test)
print("\nTUNED  acc: %.4f  macro-F1: %.4f  weighted-F1: %.4f" % (
    accuracy_score(y_test, y_pred),
    f1_score(y_test, y_pred, average="macro"),
    f1_score(y_test, y_pred, average="weighted")))
print("\nDetailed report:\n", classification_report(y_test, y_pred))

words = X_test.str.split().str.len()
CUTOFF = 60
for name, mask in [(f"SHORT (<= {CUTOFF} words)", words <= CUTOFF),
                   (f"LONG (> {CUTOFF} words)", words > CUTOFF)]:
    m = mask.values
    print(f"\n{name}: {m.sum()} articles")
    print(classification_report(y_test[m], y_pred[m], zero_division=0))

buckets = [(1, 4), (5, 8), (9, 12), (13, 20), (21, 10**6)]
print("\nAccuracy by text length (words):")
for lo, hi in buckets:
    m = ((words >= lo) & (words <= hi)).values
    if m.sum() == 0:
        continue
    acc = (y_test.values[m] == y_pred[m]).mean()
    label = f"{lo}-{hi}" if hi < 10**6 else f"{lo}+"
    print(f"{label:>6}: n={m.sum():5d}  acc={acc:.3f}")

labels = best.named_steps["clf"].classes_
cm = confusion_matrix(y_test, y_pred, labels=labels, normalize="true")
ConfusionMatrixDisplay(cm, display_labels=labels).plot(
    xticks_rotation=45, values_format=".2f")
plt.tight_layout()
plt.savefig("evaluation/confusion_matrix.png", dpi=150)

errors = pd.DataFrame({"text": X_test.values, "true": y_test.values, "pred": y_pred})
errors = errors[errors["true"] != errors["pred"]]
errors.to_csv("evaluation/errors.csv", index=False)
print("\nMost common mistakes (true -> predicted):")
print(errors.groupby(["true", "pred"]).size().sort_values(ascending=False).head(10))
for cls in ["tech", "business"]:
    print(f"\n--- 15 misclassified '{cls}' articles ---")
    sample = errors[errors["true"] == cls].sample(15, random_state=0)
    for _, r in sample.iterrows():
        print(f"[pred: {r['pred']}] {r['text'][:150]}")

final = clone(best).fit(X, y)
joblib.dump(final, "classifier_pipeline.pkl")