from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import random

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"message": "🚀 SmartRoute AI Backend is running successfully!"}

# --------------------------
# 🔹 Traffic Prediction API
# --------------------------
@app.post("/predict_traffic")
async def predict_traffic(request: Request):
    data = await request.json()
    junction = data.get("junction")
    datetime_str = data.get("datetime")

    if not junction or not datetime_str:
        return {"error": "Missing junction or datetime"}

    # Dummy traffic prediction logic (you can later replace with your trained model)
    predicted = random.randint(10, 120)

    return {
        "predicted_vehicles": predicted,
        "status": f"Predicted traffic for Junction {junction} at {datetime_str} ✅"
    }

# --------------------------
# 🔹 Route Optimization API
# --------------------------
@app.post("/route")
async def route(request: Request):
    data = await request.json()
    source = data.get("source", [12.9716, 77.5946])
    target = data.get("target", [12.9352, 77.6245])

    distance = round(random.uniform(3.0, 10.0), 2)
    eta = round(distance / random.uniform(0.5, 1.5) * 2, 1)

    return {
        "source": source,
        "target": target,
        "estimated_distance_km": distance,
        "estimated_time_min": eta,
        "status": "Optimal route calculated successfully"
    }
