import ruptures as rpt


def detect_drift(series):
    values = series.values.reshape(-1, 1)
    algo = rpt.Pelt(model="rbf").fit(values)
    return algo.predict(pen=2)
