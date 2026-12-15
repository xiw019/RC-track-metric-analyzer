"""Launch the React workspace locally: python studio.py"""
import uvicorn
from src.web.api import create_api

if __name__ == "__main__":
    uvicorn.run(create_api(), host="127.0.0.1", port=8000)
