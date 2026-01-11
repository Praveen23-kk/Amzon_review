import shap
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def generate_shap_plot(df, output_path):
    df = df[df["rating"].isin([1, 2, 4, 5])]

    if len(df) < 50:
        return

    df["label"] = df["rating"].apply(lambda x: 1 if x >= 4 else 0)

    X = df["review_text"]
    y = df["label"]

    vectorizer = TfidfVectorizer(max_features=1500, stop_words="english")
    X_vec = vectorizer.fit_transform(X)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_vec, y)

    explainer = shap.LinearExplainer(model, X_vec)
    shap_values = explainer.shap_values(X_vec[:200])

    shap.summary_plot(
        shap_values,
        feature_names=vectorizer.get_feature_names_out(),
        show=False
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
