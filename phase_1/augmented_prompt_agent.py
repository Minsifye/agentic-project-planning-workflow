from workflow_agents.base_agents import AugmentedPromptAgent
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Retrieve OpenAI API key from environment variables
openai_api_key = os.getenv("OPENAI_API_KEY")

prompt = "What is the capital of France?"
persona = "You are a college professor; your answers always start with: 'Dear students,'"

augmented_agent = AugmentedPromptAgent(openai_api_key=openai_api_key, persona=persona)

augmented_agent_response = augmented_agent.respond(prompt)

# Print the agent's response
print("=" * 60)
print("AUGMENTED PROMPT AGENT")
print("=" * 60)
print(f"Persona:  {persona}")
print(f"Prompt:   {prompt}")
print(f"Response: {augmented_agent_response}")
print("-" * 60)
print("Knowledge source: none provided — the agent was instructed to forget")
print("prior context and answer from the model's own pretrained knowledge.")
print("Persona impact: the professor persona shaped only the tone/framing of")
print("the answer ('Dear students,'), not its factual content (still Paris),")
print("showing persona changes style/voice while knowledge changes substance.")
print("=" * 60)
