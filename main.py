import asyncio
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from google.adk.models.lite_llm import LiteLlm
from google.adk.models.registry import LLMRegistry

# Universal Patch: Force LiteLlm to handle ALL model names.
# This bypasses all regex checks and library default limitations.
LLMRegistry._register(r".*", LiteLlm)

from google.adk.agents import Agent
from google.adk.apps.app import App
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types

async def main():
    # Defining the agent
    agent = Agent(
        name="hello_world_agent",
        description="A basic agent that says Hello World",
        model="openrouter/google/gemini-2.0-flash-001", 
        instruction="You are a helpful assistant. Always say 'Hello World!' at the beginning of your response."
    )

    # Standard way to run an agent in google-adk is via an App and a Runner
    app = App(name="hello_world_app", root_agent=agent)
    
    # We need a session service to hold the messages
    session_service = InMemorySessionService()
    runner = Runner(app=app, session_service=session_service, auto_create_session=True)

    print("--- Running Agent via OpenRouter ---")
    try:
        # Running the agent via the runner
        user_id = "test_user"
        session_id = "test_session"
        new_message = types.Content(parts=[types.Part(text="Please introduce yourself.")])
        
        async for event in runner.run_async(
            user_id=user_id, 
            session_id=session_id, 
            new_message=new_message
        ):
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        print(part.text, end="", flush=True)
        print("\n--- Done ---")
    except Exception as e:
        print(f"\nError: {e}")
        print("\n[TIP] Make sure your OPENROUTER_API_KEY is set.")
        print("Example: $env:OPENROUTER_API_KEY='your-key-here' (PowerShell)")

if __name__ == "__main__":
    asyncio.run(main())
