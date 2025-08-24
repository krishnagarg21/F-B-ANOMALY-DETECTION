import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import seaborn as sns

# Load sample data (replace with your CSV later)
df = pd.DataFrame({
    "Day": list(range(1, 21)),
    "Sales": [200, 210, 220, 215, 230, 250, 240, 1000, 245, 260,
              255, 265, 270, 275, 280, 290, 295, 3000, 310, 320]
})

print("Dataset Preview:")
print(df.head())

# Train anomaly detection model
model = IsolationForest(contamination=0.1, random_state=42)
df["anomaly"] = model.fit_predict(df[["Sales"]])

# Mark anomalies
anomalies = df[df["anomaly"] == -1]

print("\nAnomalies detected:")
print(anomalies)

# Visualization
plt.figure(figsize=(10,5))
sns.lineplot(x="Day", y="Sales", data=df, marker="o", label="Sales")
sns.scatterplot(x="Day", y="Sales", data=anomalies, color="red", label="Anomalies", s=100)
plt.title("Anomaly Detection in Sales Data")
plt.legend()
plt.show()
