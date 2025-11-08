import pandas as pd

df = pd.read_csv("traffic.csv")
print("✅ CSV loaded successfully!")
print("Columns detected:", list(df.columns))
print("\nPreview of first few rows:")
print(df.head(5))
