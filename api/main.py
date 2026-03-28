"""
Entry point for running the fraud detection API.
Use: uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
import sys
import os

# Ensure project root is on the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.app import app  # noqa: F401 — re-export for uvicorn
