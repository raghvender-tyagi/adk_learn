import os
from google.adk.models.registry import LLMRegistry
from google.adk.models.lite_llm import LiteLlm

print("--- Testing Registry ---")
try:
    # Check if openrouter is in supported models
    print(f"Supported models: {LiteLlm.supported_models()[:5]}...")
    
    # Manually register
    print("Registering openrouter/.*")
    LLMRegistry._register(r"openrouter/.*", LiteLlm)
    
    # Try to resolve
    model_str = "openrouter/google/gemini-2.0-flash-001"
    resolved = LLMRegistry.resolve(model_str)
    print(f"Resolved {model_str} to: {resolved}")
    
    # Test instance
    print("Testing instance...")
    instance = LiteLlm(model=model_str)
    print(f"Instance created: {instance}")
    print(f"Instance info: model={instance.model}")
    
except Exception as e:
    print(f"Error: {e}")

print("--- Done ---")
