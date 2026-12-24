from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from database import create_table
from detection import get_model_status, load_models
from routes import router

# Create FastAPI application
app = FastAPI(title="Smart Lift Guard API")


# Allow frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5500",
    "http://127.0.0.1:5500"
],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Connect API routes
app.include_router(router)


# Startup function
@app.on_event("startup")
def startup():

    # Create database table
    create_table()

    # Load YOLO models (when available)
    load_models()


# Home route
@app.get("/")
def home():
    return {
        "message": "Smart Lift Guard Backend is Running"
    }


# Health check
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "models": get_model_status(),
    }