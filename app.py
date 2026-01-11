import os
from flask import Flask, render_template
from services.pipeline import build_timeseries
from models.drift import detect_drift
from models.explain import explain_drift
from models.shap_explain import generate_shap_plot

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
STATIC_DIR = os.path.join(BASE_DIR, "static")
SHAP_IMAGE_PATH = os.path.join(STATIC_DIR, "shap_summary.png")


def find_excel_file(data_dir):
    for file in os.listdir(data_dir):
        if file.lower().endswith(".xlsx"):
            return os.path.join(data_dir, file)
    return None


@app.route("/")
def index():
    data_path = find_excel_file(DATA_DIR)

    if data_path is None:
        return """
        <h2>No Excel file found</h2>
        <p>Please place an <b>.xlsx</b> file inside the <code>data/</code> folder.</p>
        """

    print("Using dataset:", data_path)

    monthly, full_df = build_timeseries(data_path)

    change_points = detect_drift(monthly["avg_sentiment"])

    drift_months = [
        monthly.iloc[i - 1]["month"]
        for i in change_points
        if i < len(monthly)
    ]

    explanations = {}
    for dm in drift_months:
        explanations[dm] = explain_drift(full_df, dm)

    generate_shap_plot(full_df, SHAP_IMAGE_PATH)

    return render_template(
        "index.html",
        drift_months=drift_months,
        explanations=explanations,
        table_data=monthly.to_dict(orient="records")
    )


if __name__ == "__main__":
    app.run(debug=True)
