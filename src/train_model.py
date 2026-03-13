import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib

# Load processed dataset
data_path = r"E:\eclipse model\data\processed_data.csv"
df = pd.read_csv(data_path)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# Train Isolation Forest model
model = IsolationForest(
    n_estimators=100,
    contamination=0.02,
    random_state=42
)

model.fit(X_scaled)

# Save model and scaler
joblib.dump(model, r"E:\eclipse model\models\anomaly_model.pkl")
joblib.dump(scaler, r"E:\eclipse model\models\scaler.pkl")

print("Model trained successfully!")