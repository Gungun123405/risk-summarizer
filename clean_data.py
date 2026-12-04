import pandas as pd

df = pd.read_csv("combined_news_data.csv")
print("before:", df.shape)

df = df.dropna(subset=["text"])

# 1) Drop any text that appears with more than one label (label noise)
n_labels = df.groupby("text")["category"].transform("nunique")
df = df[n_labels == 1]

# 2) Keep one copy of each remaining duplicate (ignoring case/whitespace)
key = df["text"].str.lower().str.strip()
df = df[~key.duplicated(keep="first")]

print("after:", df.shape)
df.to_csv("combined_news_data_clean.csv", index=False)