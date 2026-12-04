import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("combined_news_data_clean.csv")

X = df["text"]
y = df["category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(max_features=20000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
print("\nDetailed report:\n", classification_report(y_test, y_pred))

# --- Short vs long text analysis ---
words = X_test.str.split().str.len()
print(words.describe(percentiles=[0.75, 0.9, 0.95]))   # helps you choose the cutoff

CUTOFF = 60

for name, mask in [(f"SHORT (<= {CUTOFF} words)", words <= CUTOFF),
                   (f"LONG (> {CUTOFF} words)", words > CUTOFF)]:
    m = mask.values
    print(f"\n{name}: {m.sum()} articles")
    print(classification_report(y_test[m], y_pred[m], zero_division=0))

joblib.dump(model, "classifier_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")