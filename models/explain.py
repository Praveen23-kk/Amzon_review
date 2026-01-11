from sklearn.feature_extraction.text import CountVectorizer


def explain_drift(df, split_month):
    before = df[df["month"] < split_month]["review_text"]
    after = df[df["month"] >= split_month]["review_text"]

    vectorizer = CountVectorizer(stop_words="english", max_features=8)

    before_words = vectorizer.fit(before).get_feature_names_out()
    after_words = vectorizer.fit(after).get_feature_names_out()

    return {
        "before": before_words.tolist(),
        "after": after_words.tolist()
    }
