from fastapi import FastAPI
from app.route.route import router as fingerprint_router

app = FastAPI(
    title="Fingerprint Enhancement Service",
    description="Enhances fingerprint images using classical image processing",
    version="1.0.0"
)

app.include_router(fingerprint_router)