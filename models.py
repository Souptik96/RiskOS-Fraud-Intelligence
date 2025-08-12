"""
Model routing and management for fraud detection
"""
import logging
from typing import Optional, Dict, Any
from huggingface_hub import InferenceClient

logger = logging.getLogger(__name__)

class ModelRouter:
    """Routes requests to appropriate models based on task type"""
    
    def __init__(self, hf_token: str):
        self.hf_token = hf_token
        self.models = {
            "analysis": "mistralai/Ministral-8B-Instruct-2410",
            "coding": "Qwen/Qwen2.5-Coder-32B-Instruct"
        }
        self.clients = {}
        self._init_clients()
    
    def _init_clients(self):
        """Initialize model clients"""
        for task, model_name in self.models.items():
            try:
                if self.hf_token:
                    self.clients[task] = InferenceClient(model=model_name, token=self.hf_token)
                    logger.info(f"Initialized client for {task}: {model_name}")
                else:
                    logger.warning(f"No HF token provided, {task} model will not be available")
            except Exception as e:
                logger.error(f"Failed to initialize {task} client: {e}")
    
    def run(self, prompt: str, task: str = "analysis", max_tokens: int = 500) -> str:
        """Run inference with specified task model"""
        if task not in self.clients:
            return f"Model for task '{task}' not available. Please check HF_TOKEN."
        
        try:
            client = self.clients[task]
            response = client.text_generation(
                prompt,
                max_new_tokens=max_tokens,
                temperature=0.7,
                do_sample=True,
                return_full_text=False
            )
            return response
        except Exception as e:
            logger.error(f"Error running {task} model: {e}")
            return f"Error: Could not process request with {task} model - {str(e)}"
    
    def get_available_models(self) -> Dict[str, str]:
        """Get list of available models"""
        return {task: model for task, model in self.models.items() if task in self.clients}