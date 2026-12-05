# Test script for DirectPromptAgent class

from workflow_agents.base_agents import DirectPromptAgent
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")

prompt = "What is the Capital of France?"
direct_agent = DirectPromptAgent(openai_api_key=openai_api_key)

direct_agent_response = direct_agent.respond(prompt=prompt)

# Print the response from the agent
print("=" * 60)
print("DIRECT PROMPT AGENT")
print("=" * 60)
print(f"Prompt:   {prompt}")
print(f"Response: {direct_agent_response}")

print("-" * 60)
print("Knowledge source: none provided — answered purely from the")
print("model's own pretrained knowledge, with no persona or context.")
print("=" * 60)
