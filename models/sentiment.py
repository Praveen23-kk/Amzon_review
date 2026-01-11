from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()


def score_sentiment(text):
    return analyzer.polarity_scores(text)["compound"]
