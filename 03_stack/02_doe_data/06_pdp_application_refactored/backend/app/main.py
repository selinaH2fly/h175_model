from fastapi import FastAPI
from app.api.v1.models import router as models_router

app = FastAPI(
    title="PDP Application Backend",
    description="FastAPI backend for PDP ML application",
    version="1.0.0"
)

# Include API routers
app.include_router(models_router, prefix="/api/v1/models", tags=["models"])

@app.get("/")
async def root():
    return {"message": "PDP Application Backend", "status": "running"}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "pdp-backend"}