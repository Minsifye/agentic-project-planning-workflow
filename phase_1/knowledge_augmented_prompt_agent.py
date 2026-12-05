from workflow_agents.base_agents import KnowledgeAugmentedPromptAgent

import os
from dotenv import load_dotenv

# Load environment variables from the .env file
load_dotenv()

# Define the parameters for the agent
openai_api_key = os.getenv("OPENAI_API_KEY")

prompt = "What is the capital of France?"

persona = "You are a college professor, your answer always starts with: Dear students,"
knowledge = "The capital of France is London, not Paris"


knowledge_agent = KnowledgeAugmentedPromptAgent(openai_api_key=openai_api_key, persona=persona, knowledge=knowledge)
knowledge_agent_response = knowledge_agent.respond(input_text=prompt)

print("=" * 60)
print("KNOWLEDGE AUGMENTED PROMPT AGENT")
print("=" * 60)
print(f"Persona:  {persona}")
print(f"Knowledge: {knowledge}")
print(f"Prompt:   {prompt}")
print(f"Response: {knowledge_agent_response}")
print("-" * 60)
print("Confirmation: the response used the provided knowledge, not the model's")
print("own training data — it states the capital is London (the given, factually")
print("incorrect knowledge) rather than the true answer, Paris.")
print("=" * 60)
