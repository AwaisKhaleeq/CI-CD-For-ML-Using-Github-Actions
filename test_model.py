import joblib
import numpy as np

def test_prediction():
    import pandas as pd
    model = joblib.load("models/model.pkl")
    # Use DataFrame with names to match training data
    sample = pd.DataFrame([[5, 6]], columns=['feature1', 'feature2'])
    pred = model.predict(sample)
    assert pred[0] in [0, 1]
