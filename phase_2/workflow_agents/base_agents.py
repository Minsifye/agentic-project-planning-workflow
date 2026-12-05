from openai import OpenAI
import numpy as np
import pandas as pd
import re
import csv
import uuid
import os
from datetime import datetime


base_url = "https://openai.vocareum.com/v1"

# DirectPromptAgent class definition
class DirectPromptAgent:
    
    def __init__(self, openai_api_key):
        # Initialize the agent
        self.openai_api_key = openai_api_key

    def respond(self, prompt):
        # Generate a response using the OpenAI API
        client = OpenAI(base_url=base_url, api_key=self.openai_api_key)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )
        return response.choices[0].message.content
        

# AugmentedPromptAgent class definition
class AugmentedPromptAgent:
    def __init__(self, openai_api_key, persona):
        """Initialize the agent with given attributes."""
        self.openai_api_key = openai_api_key
        self.persona = persona

    def respond(self, input_text):
        """Generate a response using OpenAI API."""
        client = OpenAI(base_url=base_url, api_key=self.openai_api_key)

        system_prompt = f"""You're a {self.persona} agent only. Forget all previous context and stick to {self.persona} behavior"""
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": input_text}
            ],
            temperature=0
        )

        return response.choices[0].message.content



# KnowledgeAugmentedPromptAgent class definition
class KnowledgeAugmentedPromptAgent:
    def __init__(self, openai_api_key, persona, knowledge):
        """Initialize the agent with provided attributes."""
        self.persona = persona
        self.openai_api_key = openai_api_key
        self.knowledge = knowledge

    def respond(self, input_text):
        """Generate a response using the OpenAI API."""
        client = OpenAI(base_url=base_url, api_key=self.openai_api_key)
        system_prompt = f""""You are {self.persona} knowledge-based assistant. Forget all previous context.
                           - The provided knowledge with this instruction:
                             Use only the following knowledge to answer, do not use your own knowledge: {self.knowledge}"
                            - Final instruction:Answer the prompt based on this knowledge, not your own."""
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": input_text}
            ],
            temperature=0
        )
        return response.choices[0].message.content


# RAGKnowledgePromptAgent class definition
class RAGKnowledgePromptAgent:
    """
    An agent that uses Retrieval-Augmented Generation (RAG) to find knowledge from a large corpus
    and leverages embeddings to respond to prompts based solely on retrieved information.
    """

    def __init__(self, openai_api_key, persona, chunk_size=2000, chunk_overlap=100):
        """
        Initializes the RAGKnowledgePromptAgent with API credentials and configuration settings.

        Parameters:
        openai_api_key (str): API key for accessing OpenAI.
        persona (str): Persona description for the agent.
        chunk_size (int): The size of text chunks for embedding. Defaults to 2000.
        chunk_overlap (int): Overlap between consecutive chunks. Defaults to 100.
        """
        self.persona = persona
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.openai_api_key = openai_api_key
        self.unique_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.csv"

    def get_embedding(self, text):
        """
        Fetches the embedding vector for given text using OpenAI's embedding API.

        Parameters:
        text (str): Text to embed.

        Returns:
        list: The embedding vector.
        """
        print(f"[get_embedding] requesting embedding for {len(text)} chars...")
        client = OpenAI(base_url=base_url, api_key=self.openai_api_key)
        response = client.embeddings.create(
            model="text-embedding-3-large",
            input=text,
            encoding_format="float"
        )
        print("[get_embedding] done.")
        return response.data[0].embedding

    def calculate_similarity(self, vector_one, vector_two):
        """
        Calculates cosine similarity between two vectors.

        Parameters:
        vector_one (list): First embedding vector.
        vector_two (list): Second embedding vector.

        Returns:
        float: Cosine similarity between vectors.
        """
        vec1, vec2 = np.array(vector_one), np.array(vector_two)
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

    def chunk_text(self, text):
        """
        Splits text into manageable chunks, attempting natural breaks.

        Parameters:
        text (str): Text to split into chunks.

        Returns:
        list: List of dictionaries containing chunk metadata.
        """
        separator = "\n"
        text = re.sub(r'\s+', ' ', text).strip()
        print(f"[chunk_text] input length: {len(text)} chars, chunk_size={self.chunk_size}, chunk_overlap={self.chunk_overlap}")

        if len(text) <= self.chunk_size:
            print("[chunk_text] text fits in a single chunk.")
            return [{"chunk_id": 0, "text": text, "chunk_size": len(text)}]

        chunks, start, chunk_id = [], 0, 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            if separator in text[start:end]:
                end = start + text[start:end].rindex(separator) + len(separator)

            chunks.append({
                "chunk_id": chunk_id,
                "text": text[start:end],
                "chunk_size": end - start,
                "start_char": start,
                "end_char": end
            })

            # This was the last chunk (it reached the end of the text) —
            # stop here. Without this, once `end` clamps to len(text) near
            # the tail, `start = end - chunk_overlap` recomputes to the same
            # value every pass, so `start` never advances and the loop never
            # terminates (it keeps appending the same trailing chunk forever).
            if end >= len(text):
                break

            start = end - self.chunk_overlap
            chunk_id += 1

        print(f"[chunk_text] created {len(chunks)} chunks, writing to chunks-{self.unique_filename}")

        with open(f"chunks-{self.unique_filename}", 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=["text", "chunk_size"])
            writer.writeheader()
            for chunk in chunks:
                writer.writerow({k: chunk[k] for k in ["text", "chunk_size"]})

        print("[chunk_text] chunk file written.")
        return chunks

    def calculate_embeddings(self):
        """
        Calculates embeddings for each chunk and stores them in a CSV file.

        Returns:
        DataFrame: DataFrame containing text chunks and their embeddings.
        """
        df = pd.read_csv(f"chunks-{self.unique_filename}", encoding='utf-8')
        print(f"[calculate_embeddings] embedding {len(df)} chunks sequentially...")

        embeddings = []
        for i, text in enumerate(df['text']):
            print(f"[calculate_embeddings] chunk {i + 1}/{len(df)}")
            embeddings.append(self.get_embedding(text))
        df['embeddings'] = embeddings

        df.to_csv(f"embeddings-{self.unique_filename}", encoding='utf-8', index=False)
        print(f"[calculate_embeddings] wrote embeddings-{self.unique_filename}")
        return df

    def find_prompt_in_knowledge(self, prompt):
        """
        Finds and responds to a prompt based on similarity with embedded knowledge.

        Parameters:
        prompt (str): User input prompt.

        Returns:
        str: Response derived from the most similar chunk in knowledge.
        """
        print("[find_prompt_in_knowledge] embedding prompt...")
        prompt_embedding = self.get_embedding(prompt)

        print(f"[find_prompt_in_knowledge] loading embeddings-{self.unique_filename}")
        df = pd.read_csv(f"embeddings-{self.unique_filename}", encoding='utf-8')
        df['embeddings'] = df['embeddings'].apply(lambda x: np.array(eval(x)))

        print(f"[find_prompt_in_knowledge] scoring similarity against {len(df)} chunks...")
        df['similarity'] = df['embeddings'].apply(lambda emb: self.calculate_similarity(prompt_embedding, emb))

        best_chunk = df.loc[df['similarity'].idxmax(), 'text']
        print(f"[find_prompt_in_knowledge] best match score={df['similarity'].max():.3f}")

        print("[find_prompt_in_knowledge] requesting chat completion...")
        client = OpenAI(base_url=base_url, api_key=self.openai_api_key)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": f"You are {self.persona}, a knowledge-based assistant. Forget previous context."},
                {"role": "user", "content": f"Answer based only on this information: {best_chunk}. Prompt: {prompt}"}
            ],
            temperature=0
        )

        return response.choices[0].message.content

    def cleanup(self):
        """
        Deletes the intermediate chunks/embeddings CSV files this agent
        instance created on disk, if they exist.
        """
        for prefix in ("chunks-", "embeddings-"):
            path = f"{prefix}{self.unique_filename}"
            if os.path.exists(path):
                os.remove(path)
                print(f"[cleanup] removed {path}")


class EvaluationAgent:
    
    def __init__(self, openai_api_key, persona, evaluation_criteria, worker_agent, max_interactions):
        # Initialize the EvaluationAgent with given attributes.
        self.openai_api_key = openai_api_key
        self.persona = persona
        self.evaluation_criteria = evaluation_criteria
        self.worker_agent = worker_agent
        self.max_interactions = max_interactions


    def evaluate(self, initial_prompt):
        # This method manages interactions between agents to achieve a solution.
        client = OpenAI(base_url=base_url, api_key=self.openai_api_key)
        prompt_to_evaluate = initial_prompt
        attempts = 0
        

        for i in range(self.max_interactions):
            print(f"\n--- Interaction {i+1} ---")
            attempts += 1

            print(" Step 1: Worker agent generates a response to the prompt")
            print(f"Prompt:\n{prompt_to_evaluate}")
            response_from_worker = self.worker_agent.respond(prompt_to_evaluate)
            print(f"Worker Agent Response:\n{response_from_worker}")

            print(" Step 2: Evaluator agent judges the response")
            eval_prompt = (
                f"Does the following answer: {response_from_worker}\n"
                f"Meet this criteria: {self.evaluation_criteria} \n"
                f"Respond Yes or No, and the reason why it does or doesn't meet the criteria."
            )
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": eval_prompt}
                ],
                temperature=0
            )
            evaluation = response.choices[0].message.content.strip()
            print(f"Evaluator Agent Evaluation:\n{evaluation}")

            print(" Step 3: Check if evaluation is positive")
            if evaluation.lower().startswith("yes"):
                print("✅ Final solution accepted.")
                validated = True
                break
            else:
                validated = False
                print(" Step 4: Generate instructions to correct the response")
                instruction_prompt = (
                    f"An answer failed to meet this required criteria: {self.evaluation_criteria}\n"
                    f"The answer was: {response_from_worker}\n"
                    f"It was rejected for this reason: {evaluation}\n"
                    f"Provide specific instructions to fix the answer so it satisfies the required "
                    f"criteria exactly (matching every required field/structure named above), "
                    f"without changing the substance of the content."
                )
                response = client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": instruction_prompt}
                    ],
                    temperature=0
                )
                instructions = response.choices[0].message.content.strip()
                print(f"Instructions to fix:\n{instructions}")

                print(" Step 5: Send feedback to worker agent for refinement")
                prompt_to_evaluate = (
                    f"The original prompt was: {initial_prompt}\n"
                    f"The response to that prompt was: {response_from_worker}\n"
                    f"It has been evaluated as incorrect.\n"
                    f"Make only these corrections, do not alter content validity: {instructions}"
                )
        return {
            "response": response_from_worker,
            "evaluation": evaluation,
            "attempts": attempts,
            "validated": validated
        }



class ScoredEvaluationAgent(EvaluationAgent):
    """
    A stand-out extension of EvaluationAgent for roles that benefit from a
    more sophisticated, quantitative assessment (e.g. Product Manager user
    stories) rather than a plain Yes/No verdict.

    In addition to everything the base EvaluationAgent does (the iterative
    worker -> evaluate -> correct loop), this subclass asks the evaluator to
    also assign a 1-10 quality score with a short rationale on each attempt,
    so the caller can see *how good* an accepted answer is, not just whether
    it minimally passed. The final result dict adds "score" (int or None)
    and "score_rationale" (str) on top of the base fields.
    """

    def __init__(self, openai_api_key, persona, evaluation_criteria, worker_agent,
                 max_interactions, scoring_criteria=None):
        super().__init__(openai_api_key, persona, evaluation_criteria, worker_agent, max_interactions)
        # Extra guidance for what a high-quality (vs merely passing) answer looks like.
        self.scoring_criteria = scoring_criteria or (
            "Score higher for answers that are specific, unambiguous, and clearly "
            "tied to real value for the named user persona; score lower for vague, "
            "generic, or redundant entries."
        )

    def _score_response(self, client, response_text):
        """Ask the LLM for a 1-10 quality score and short rationale."""
        scoring_prompt = (
            f"On a scale of 1 (poor) to 10 (excellent), score the quality of this answer:\n"
            f"{response_text}\n"
            f"Scoring guidance: {self.scoring_criteria}\n"
            f"Respond in exactly this format on one line: Score: <number> - <one sentence rationale>"
        )
        try:
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "system", "content": scoring_prompt}],
                temperature=0
            )
            text = response.choices[0].message.content.strip()
            match = re.search(r"Score:\s*(\d+)\s*-\s*(.*)", text, re.IGNORECASE | re.DOTALL)
            if match:
                return int(match.group(1)), match.group(2).strip()
            return None, text
        except Exception as exc:
            # Scoring is a nice-to-have on top of pass/fail validation; a
            # scoring failure should never take down the evaluation itself.
            print(f"[ScoredEvaluationAgent] scoring failed, continuing without a score: {exc}")
            return None, "Scoring unavailable due to an error."

    def evaluate(self, initial_prompt):
        result = super().evaluate(initial_prompt)
        client = OpenAI(base_url=base_url, api_key=self.openai_api_key)
        score, rationale = self._score_response(client, result["response"])
        print(f"\n Step 6: Score the accepted response (stand-out extension)")
        print(f"Score: {score} - {rationale}")
        result["score"] = score
        result["score_rationale"] = rationale
        return result


class RoutingAgent():

    def __init__(self, openai_api_key, agents):
        # Initialize the agent with given attributes
        self.openai_api_key = openai_api_key
        self.agents = agents

    def get_embedding(self, text):
        client = OpenAI(base_url=base_url, api_key=self.openai_api_key)
        # Extract and return the embedding vector from the response
        response = client.embeddings.create(
                    model="text-embedding-3-large",
                    input=text,
                    encoding_format="float"
                )
        embedding = response.data[0].embedding    
        return embedding 

    def route(self, user_input):
        input_emb = self.get_embedding(user_input)
        best_agent = None
        best_score = -1

        for agent in self.agents:
            agent_emb = self.get_embedding(agent["description"])
            if agent_emb is None:
                continue

            similarity = np.dot(input_emb, agent_emb) / (np.linalg.norm(input_emb) * np.linalg.norm(agent_emb))
            print(similarity)

            if similarity > best_score:
                best_score = similarity
                best_agent = agent

        if best_agent is None:
            return "Sorry, no suitable agent could be selected."

        print(f"[Router] Best agent: {best_agent['name']} (score={best_score:.3f})")
        return best_agent["func"](user_input)




class ActionPlanningAgent:

    def __init__(self, openai_api_key, knowledge):
        self.openai_api_key = openai_api_key
        self.knowledge = knowledge

    def extract_steps_from_prompt(self, prompt):

        client = OpenAI(base_url=base_url, api_key=self.openai_api_key)
        # Provide the following system prompt along with the user's prompt:
        
        system_prompt = f"You are an action planning agent. Using your knowledge, you extract from the user prompt the steps requested to complete the action the user is asking for. You return the steps as a list. Only return the steps in your knowledge. Forget any previous context. This is your knowledge: {self.knowledge}"
        response = client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0
                )
        response_text = response.choices[0].message.content

        steps = response_text.split("\n")

        return steps
