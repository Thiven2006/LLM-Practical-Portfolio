# Lab 1: Sentiment Analysis Using Traditional Machine Learning

**Module:** PUSL 3205 - Large Language Models and Generative AI
**Name / Student ID:** [Add here]

## Objective
Practise basic NLP tasks: text preprocessing, text representation and machine learning.

## Dataset
[Sentiment Labelled Sentences (UCI)](https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences): sentences from Amazon, IMDb and Yelp, labelled 1 (positive) or 0 (negative).

Download and extract it, then place the folder `sentiment labelled sentences` next to `sentiment.py`.

## Setup
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python sentiment.py
```

## Steps
1. Load the three data files.
2. Preprocess: lowercase, remove punctuation and extra spaces, create `clean_text`.
3. Explore: examples and frequent words for each class.
4. Split: 80% training, 20% testing.
5. Create a Bag of Words (BoW) representation.
6. Train a Logistic Regression model.
7. Evaluate: accuracy, precision, recall, F1 and confusion matrix.
8. Test new sentences.

## Code (`sentiment.py`)
```python
import csv, re
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# 1. Load
folder = "sentiment labelled sentences"
files = ["amazon_cells_labelled.txt", "imdb_labelled.txt", "yelp_labelled.txt"]
df = pd.concat([pd.read_csv(f"{folder}/{f}", sep="\t", names=["text", "label"],
                            quoting=csv.QUOTE_NONE) for f in files], ignore_index=True)

# 2. Preprocess
def clean(text):
    text = re.sub(r"[^a-z\s]", " ", text.lower())
    return " ".join(text.split())

df["clean_text"] = df["text"].apply(clean)
print(df[["text", "clean_text"]].head())

# 3. Explore
for label, name in [(1, "Positive"), (0, "Negative")]:
    part = df[df.label == label]
    words = Counter(w for t in part.clean_text for w in t.split()
                    if w not in ENGLISH_STOP_WORDS)
    print(f"\n{name} examples:", part.text.head(3).tolist())
    print(f"{name} frequent words:", words.most_common(15))

# 4. Split
X_train, X_test, y_train, y_test = train_test_split(
    df.clean_text, df.label, test_size=0.2, random_state=42, stratify=df.label)

# 5. Bag of Words
vec = CountVectorizer()
X_train_bow = vec.fit_transform(X_train)
X_test_bow = vec.transform(X_test)

# 6. Train
model = LogisticRegression(max_iter=1000)
model.fit(X_train_bow, y_train)

# 7. Evaluate
pred = model.predict(X_test_bow)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred, target_names=["Negative", "Positive"]))
sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d")
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.savefig("confusion_matrix.png")

# 8. New sentences
new = ["The food was amazing", "This phone is a waste of money"]
for s, p in zip(new, model.predict(vec.transform([clean(s) for s in new]))):
    print(s, "->", "Positive" if p == 1 else "Negative")
```

## Results
| Metric | Score |
|---|---|
| Accuracy | [Add] |
| Precision | [Add] |
| Recall | [Add] |
| F1 score | [Add] |

## Limitations
- BoW ignores word order and context.
- Removing punctuation turns "don't" into "don t", which can weaken negation.
- The dataset is small and may not generalise to other domains.

## Possible Improvements
Try TF-IDF, n-grams or an SVM and compare the scores.
