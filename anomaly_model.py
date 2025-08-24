# anomaly_model.py
import pandas as pd
from sklearn.ensemble import IsolationForest
from preprocess import load_and_preprocess

def detect_anomalies():
    df = load_and_preprocess()

    # Features for anomaly detection
    features = df.drop(columns=["timestamp", "batch_id", "is_anomaly", "row_anomaly_reason", "defect_type", "final_quality"], errors='ignore')

    # Isolation Forest
    model = IsolationForest(n_estimators=100, contamination=0.06, random_state=42)
    df['predicted_anomaly'] = model.fit_predict(features)  # -1 = anomaly, 1 = normal

    # Show detected anomalies
    anomalies = df[df['predicted_anomaly'] == -1]
    print(f"Anomalies detected: {len(anomalies)}")
    print(anomalies.head())

    # Save results
    df.to_csv("data/fnb_timeseries_anomaly_detected.csv", index=False)
    print("✅ Saved anomaly predictions: data/fnb_timeseries_anomaly_detected.csv")

if __name__ == "__main__":
    detect_anomalies()
