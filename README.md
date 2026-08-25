# Twitter Sentiment & Emotion Analysis (RoBERTa + Distillation)

An NLP pipeline that labels ~700K tweets for sentiment and emotion using
RoBERTa, then distills those labels into lightweight, fast-inference
models — applied to the Ukraine–Russia crisis Twitter dataset.

## Pipeline
- **Data:** ~700K English tweets sampled reproducibly from a 1.2M-row set.
- **Preprocessing:** URL/mention/emoji cleaning, NLTK stopwords, spaCy
  lemmatization; engineered features (length, hourly activity, engagement).
- **EDA:** word clouds, hourly/weekly/monthly trends, length-vs-engagement.
- **Labeling:** RoBERTa (`cardiffnlp/twitter-roberta-base-*`) generates
  sentiment (3-class) and emotion (4-class) labels.
- **Distillation:** TF-IDF (1–2 grams) + linear models (Linear SVC, LogReg,
  etc.) trained to replicate RoBERTa's labels for fast, GPU-free inference.

## Results
Lightweight models replicate the transformer's labels at ~87% (sentiment)
and ~86% (emotion) agreement — trading a small fidelity drop for large
speed gains.

> Note: metrics measure agreement with RoBERTa-generated labels, not
> human-annotated ground truth (the source tweets are unlabeled).

## Tech Stack
Python · Hugging Face Transformers · PyTorch · scikit-learn · spaCy · NLTK
