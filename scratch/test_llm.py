import sys
import os
from pathlib import Path

# Add backend to path
backend_path = Path(r"d:\Plant-Disease-Detection-main\Plant-Disease-Detection-main\backend")
sys.path.append(str(backend_path))

from app.llm_service import llm_service
from app.config import settings

print(f"Groq API Key: {settings.groq_api_key[:5]}...{settings.groq_api_key[-5:] if settings.groq_api_key else 'None'}")
print(f"LLM Model: {settings.llm_model}")

insights = llm_service.get_disease_insights("Tomato_Late_blight", 0.95)
print(insights)
