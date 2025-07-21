from fastapi import FastAPI

app = FastAPI(
    title="PDP Application Backend",
    description="FastAPI backend for PDP ML application",
    version="1.0.0"
)


@app.get("/")
async def root():
    return {"message": "PDP Application Backend", "status": "running"}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "pdp-backend"}