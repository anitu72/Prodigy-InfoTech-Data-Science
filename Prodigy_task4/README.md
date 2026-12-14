# Task 4: Sentiment Analysis on Social Media Data

## Objective
To analyze and visualize sentiment patterns in social media data to understand public opinions and attitudes towards different topics and brands.

## Dataset
- **Dataset:** Twitter Training Dataset
- **Total original records:** 74,682
- **Records after cleaning:** 71,117
- **Columns:** Tweet_ID, Entity, Sentiment, Tweet

## Technologies Used
- Python
- Pandas
- Matplotlib

## Data Cleaning
- Checked missing values.
- Removed tweets with missing or empty text.
- Removed duplicate records.
- Verified the cleaned dataset.

## Analysis and Visualizations

### 1. Sentiment Distribution
Analyzed the number of Positive, Negative, Neutral, and Irrelevant tweets.

![Sentiment Distribution](sentiment_distribution.png)

### 2. Sentiment by Entity
Compared sentiment patterns across the top 10 entities using a stacked bar chart.

![Sentiment by Entity](entity_sentiment.png)

### 3. Frequent Words by Sentiment
Identified the most frequently used words in each sentiment category.

![Frequent Words](frequent_words.png)

## Key Findings
- Negative tweets were the largest sentiment category.
- Positive tweets were the second-largest category.
- Neutral and Irrelevant tweets were also observed.
- Sentiment patterns varied across different entities.

## Conclusion
This project helped analyze public opinions from Twitter data using Python. Data cleaning, sentiment distribution analysis, and visualizations helped identify patterns in social media discussions.