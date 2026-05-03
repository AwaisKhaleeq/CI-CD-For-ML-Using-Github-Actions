import joblib
import numpy as np

import pandas as pd
model = joblib.load("models/model.pkl")

# Use DataFrame with column names to avoid warnings
sample = pd.DataFrame([[5, 6]], columns=['feature1', 'feature2'])

pred = model.predict(sample)

print("Prediction:", pred[0])
