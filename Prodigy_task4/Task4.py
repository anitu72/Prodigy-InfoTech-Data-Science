import pandas as pd

df = pd.read_csv(
    "twitter_training.csv",
    header=None,
    names=["Tweet_ID", "Entity", "Sentiment", "Tweet"]
)


print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSentiment Distribution:")
print(df["Sentiment"].value_counts())

df["Tweet"] = df["Tweet"].astype("string").str.strip()
df["Tweet"] = df["Tweet"].replace("", pd.NA)
df = df.dropna(subset=["Tweet"])
df = df.drop_duplicates()

print("\nDataset After Cleaning:")
print(df.shape)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nDuplicate Rows After Cleaning:")
print(df.duplicated().sum())


import matplotlib.pyplot as plt

sentiment_counts = df["Sentiment"].value_counts()
print("\nSentiment Analysis:")
print(sentiment_counts)


plt.figure(figsize=(8, 5))
sentiment_counts.plot(kind="bar")

plt.title("Sentiment Distribution in Twitter Data")
plt.xlabel("Sentiment")
plt.ylabel("Number of Tweets")
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig("sentiment_distribution.png", dpi=300)
plt.show()


entity_sentiment = pd.crosstab(
    df["Entity"],
    df["Sentiment"]
)

top_entities = df["Entity"].value_counts().head(10).index
entity_sentiment = entity_sentiment.loc[top_entities]

print("\nSentiment by Entity:")
print(entity_sentiment)

entity_sentiment.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 6)
)

plt.title("Sentiment Analysis by Entity")
plt.xlabel("Entity")
plt.ylabel("Number of Tweets")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Sentiment")

plt.tight_layout()
plt.savefig("entity_sentiment.png", dpi=300)
plt.show()

import matplotlib.pyplot as plt

entity_sentiment = pd.crosstab(
    df['Entity'],
    df['Sentiment']
)

entity_sentiment.plot(
    kind='bar',
    stacked=True,
    figsize=(14, 7)
)

plt.title("Sentiment Analysis by Entity")
plt.xlabel("Entity")
plt.ylabel("Number of Tweets")
plt.xticks(rotation=90)
plt.legend(title="Sentiment")
plt.tight_layout()

plt.savefig("entity_sentiment.png", dpi=300)
plt.show()


import re
from collections import Counter

stop_words = {
    "the", "is", "am", "are", "was", "were",
    "a", "an", "and", "or", "to", "of", "in",
    "on", "for", "it", "this", "that", "i",
    "you", "my", "me", "we", "they", "he",
    "she", "with", "at", "be", "have", "has",
    "do", "not", "but", "so", "if", "just"
}

sentiments = ["Positive", "Negative", "Neutral", "Irrelevant"]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for sentiment, ax in zip(sentiments, axes.flatten()):

    tweets = df[df["Sentiment"] == sentiment]["Tweet"]

    words = []

    for tweet in tweets:
        tweet_words = re.findall(r'\b[a-zA-Z]+\b', str(tweet).lower())

        for word in tweet_words:
            if word not in stop_words and len(word) > 2:
                words.append(word)

    word_counts = Counter(words).most_common(10)

    words_list = [item[0] for item in word_counts]
    counts_list = [item[1] for item in word_counts]

    ax.bar(words_list, counts_list)
    ax.set_title(sentiment + " Tweets")
    ax.set_xlabel("Words")
    ax.set_ylabel("Frequency")
    ax.tick_params(axis="x", rotation=45)

plt.suptitle("Most Frequent Words by Sentiment")
plt.tight_layout()

plt.savefig("frequent_words.png", dpi=300)
plt.show()



