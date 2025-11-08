import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib

print("📥 Loading dataset...")

# Load and clean dataset
df = pd.read_csv("traffic.csv")

# Drop completely empty rows or rows containing '...'
df = df.dropna()
df = df[~df['DateTime'].astype(str).str.contains(r'\.\.\.|nan', case=False, na=False)]

# Convert DateTime to datetime
df['DateTime'] = pd.to_datetime(df['DateTime'], errors='coerce')
df = df.dropna(subset=['DateTime'])

# Extract features
df['hour'] = df['DateTime'].dt.hour
df['day'] = df['DateTime'].dt.day
df['month'] = df['DateTime'].dt.month
df['weekday'] = df['DateTime'].dt.weekday

X = df[['Junction', 'hour', 'day', 'month', 'weekday']]
y = df['Vehicles']

# Ensure we have enough rows to train
if len(df) < 10:
    raise ValueError(f"Dataset too small to train — only {len(df)} valid rows found.")

print(f"✅ Dataset cleaned: {len(df)} valid records")

# Train model
print("🚀 Training the Random Forest model...")
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X, y)

# Evaluate
y_pred = model.predict(X)
mse = mean_squared_error(y, y_pred)
print(f"✅ Model trained successfully! Mean Squared Error = {mse:.2f}")

# Save
joblib.dump(model, "traffic_model.pkl")
print("💾 Model saved as traffic_model.pkl")
print("🎉 Training complete! You can now run app.py")
