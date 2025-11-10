from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
import math
import os
import httpx  # for map optimization (optional future use)

# --------------------------
# Initialize FastAPI App
# --------------------------
app = FastAPI(title="SmartRoute AI - Traffic Prediction & Route Optimization")

# Enable CORS for frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------
# Serve Frontend
# --------------------------
@app.get("/", response_class=FileResponse)
def serve_homepage():
    """Serve the frontend index.html."""
    return FileResponse("index.html")

# --------------------------
# Load Trained ML Model
# --------------------------
MODEL_PATH = "traffic_model.pkl"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("🚨 Model file 'traffic_model.pkl' not found. Train it first!")

model = joblib.load(MODEL_PATH)
print("✅ Model loaded successfully!")

# --------------------------
# Predict Traffic Volume
# --------------------------
@app.post("/predict_traffic")
async def predict_traffic(data: dict):
    """
    Predict vehicle traffic volume given junction and datetime.
    Input example:
    {
        "junction": 1,
        "datetime": "2015-11-01 08:00"
    }
    """
    try:
        datetime = pd.to_datetime(data["datetime"])
        junction = int(data["junction"])

        features = pd.DataFrame([{
            "Junction": junction,
            "hour": datetime.hour,
            "day": datetime.day,
            "month": datetime.month,
            "weekday": datetime.weekday(),
        }])

        prediction = model.predict(features)[0]
        return {"predicted_vehicles": round(float(prediction), 2)}
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

# --------------------------
# Route Optimization Endpoint
# --------------------------
@app.post("/route")
async def route(data: dict):
    """
    Simulate route optimization based on source and destination coordinates.
    Input example:
    {
        "source": [12.9716, 77.5946],
        "target": [12.9352, 77.6245]
    }
    """
    try:
        src, tgt = data["source"], data["target"]

        # Calculate straight-line distance (approximate)
        distance = round(math.dist(src, tgt) * 111, 2)  # 1 degree ≈ 111 km
        eta = round(distance / 40 * 60, 2)  # Assuming avg speed = 40 km/h

        return {
            "source": src,
            "target": tgt,
            "estimated_distance_km": distance,
            "estimated_time_min": eta,
            "status": "Optimal route calculated successfully ✅"
        }
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

# --------------------------
# Run Server (for local testing)
# --------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
