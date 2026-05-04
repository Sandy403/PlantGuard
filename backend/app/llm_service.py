import os
import json
import logging
from groq import Groq
from .config import settings

logger = logging.getLogger(__name__)

class LLMService:
    def __init__(self):
        self.client = None
        if settings.groq_api_key:
            try:
                self.client = Groq(api_key=settings.groq_api_key)
                logger.info("Groq LLM service initialized")
            except Exception as e:
                logger.error(f"Failed to initialize Groq client: {e}")
        else:
            logger.warning("GROQ_API_KEY not found in settings. LLM service will not be available.")

    def get_disease_insights(self, disease_name: str, confidence: float):
        """
        Get insights about a plant disease using Groq LLM.
        """
        if not self.client:
            logger.error("Groq client not initialized")
            return {
                "disease_name": disease_name,
                "cause": "LLM service not configured. Please add GROQ_API_KEY to your .env file.",
                "symptoms": ["N/A", "N/A", "N/A"],
                "treatment": ["N/A", "N/A", "N/A"],
                "prevention": ["N/A", "N/A", "N/A"],
                "severity": "Medium"
            }

        prompt = f"""
        Analyze the following plant disease prediction and provide insights in JSON format.
        
        Disease: {disease_name}
        Confidence Score: {confidence:.4f}
        
        The response MUST be a valid JSON object with exactly these fields:
        - disease_name: The name of the disease (clean it up if it has underscores)
        - cause: Brief explanation of the cause (1-2 sentences)
        - symptoms: A list of exactly 3 bullet points
        - treatment: A list of exactly 3 bullet points
        - prevention: A list of exactly 3 bullet points
        - severity: Exactly one word: "Low", "Medium", or "High"
        
        Return ONLY the JSON object.
        """

        try:
            logger.info(f"Calling Groq API for disease: {disease_name}")
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a plant pathology expert. Provide accurate, concise information about plant diseases in JSON format."
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                model=settings.llm_model,
                response_format={"type": "json_object"},
            )
            
            response_text = chat_completion.choices[0].message.content
            logger.info(f"Groq API call successful for {disease_name}")
            return json.loads(response_text)
            
        except Exception as e:
            logger.error(f"Error calling Groq API: {e}")
            return {
                "disease_name": disease_name,
                "cause": f"Error calling AI service: {str(e)}",
                "symptoms": ["Error fetching symptoms", "N/A", "N/A"],
                "treatment": ["Error fetching treatment", "N/A", "N/A"],
                "prevention": ["Error fetching prevention", "N/A", "N/A"],
                "severity": "Medium"
            }

llm_service = LLMService()
