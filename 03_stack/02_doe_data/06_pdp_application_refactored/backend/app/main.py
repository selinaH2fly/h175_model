from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.v1.models import router as models_router
from app.api.v1.plotter import router as plotter_router

app = FastAPI(
    title="PDP Application Backend",
    description="FastAPI backend for PDP ML application",
    version="1.0.0"
)

# CORS Middleware hinzufügen
app.add_middleware(
CORSMiddleware,
allow_origins=["*"], # Allows all origins
allow_credentials=True,
allow_methods=["*"], # Allows all methods
allow_headers=["*"], # Allows all headers
)

# Include API routers
app.include_router(models_router, prefix="/api/v1/models", tags=["models"])
app.include_router(plotter_router, prefix="/api/v1/plotter", tags=["plotter"])

@app.get("/")
async def root():
    return {"message": "PDP Application Backend", "status": "running"}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "pdp-backend"}