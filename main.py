"""
# main.py
# This module initializes the FastAPI application and includes the routers.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from routers import upload

app = FastAPI(
    title="MISO API",
    description="An API for Medical Image Segmentation for Organoids.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router, prefix="/upload", tags=["upload"])

@app.get("/")
async def root():
    """
    Root endpoint to check if the API is running.
    """
    return {"message": "Welcome to the MISO API - Medical Image Segmentation for Organoids"}

def main():
    """
    Main function to run the FastAPI application.
    It creates the database tables and starts the Uvicorn server.
    """
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

if __name__ == "__main__":
    main()
