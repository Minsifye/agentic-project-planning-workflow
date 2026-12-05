# Agentic Project Planning Workflow: Turn a Product Spec Into User Stories, Features and Engineering Tasks

A reusable library of seven LLM agent types, plus a workflow that uses them to turn a product specification into a structured project plan. An action planner breaks the goal into steps, a router sends each step to the right team (Product Manager, Program Manager, Development Engineer), and an evaluator checks each team's output before it is accepted.

> This project is part of my learning journey in **Agentic AI** through the Udacity Agentic AI course. See [Learning Context](#learning-context).

---

## Table of Contents

1. [Overview](#overview)
2. [What It Can Do](#what-it-can-do)
3. [Architecture and Workflow](#architecture-and-workflow)
4. [Agents](#agents)
5. [Tech Stack](#tech-stack)
6. [How It Works](#how-it-works)
7. [Setup and Installation](#setup-and-installation)
8. [Usage and Example](#usage-and-example)
9. [Concepts Used](#concepts-used)
10. [Design Decisions](#design-decisions)
11. [Testing](#testing)
12. [Where Else This Pattern Can Be Used](#where-else-this-pattern-can-be-used)
13. [Limitations and Future Improvements](#limitations-and-future-improvements)
14. [Project Structure](#project-structure)
15. [Learning Context](#learning-context)

---

## Overview

Technical project managers are often the bottleneck when product ideas must become well-defined user stories, features and engineering tasks. Quality varies and work gets delayed. This project builds a general-purpose agentic workflow that does that conversion consistently. The pilot input is a product spec for a fictional "Email Router" product.

## What It Can Do

- Break a high-level request ("Generate a full project plan for the Email Router") into ordered sub-tasks.
- Route each sub-task to the most suitable specialist agent team using embedding similarity.
- Generate **user stories** ("As a [user], I want [action] so that [benefit]"), **product features**, and **engineering tasks** (ID, description, acceptance criteria, estimate, dependencies).
- Evaluate every output against explicit criteria and have the worker retry until it passes, up to a set number of attempts.
- Score accepted outputs from 1 to 10 with a rationale (extension: `ScoredEvaluationAgent`).
- Log activity and handle failures without losing the rest of the run.

## Architecture and Workflow

```mermaid
flowchart TD
    P([TPM prompt + product spec]) --> AP[ActionPlanningAgent<br/>extracts ordered steps]
    AP --> S{For each step}
    S --> RT[RoutingAgent<br/>embedding similarity to<br/>team descriptions]
    RT --> PM
    RT --> PG
    RT --> DE

    subgraph PM[Product Manager team]
      PMW[KnowledgeAugmentedPromptAgent<br/>writes user stories] --> PME[ScoredEvaluationAgent<br/>checks story format]
      PME -- fail: feedback --> PMW
    end
    subgraph PG[Program Manager team]
      PGW[KnowledgeAugmentedPromptAgent<br/>defines features] --> PGE[EvaluationAgent<br/>checks feature format]
      PGE -- fail: feedback --> PGW
    end
    subgraph DE[Development Engineer team]
      DEW[KnowledgeAugmentedPromptAgent<br/>defines tasks] --> DEE[EvaluationAgent<br/>checks task format]
      DEE -- fail: feedback --> DEW
    end

    PME --> O[Collected results]
    PGE --> O
    DEE --> O
    O --> F([Consolidated project plan])
```

## Agents

The reusable library lives in `workflow_agents/base_agents.py`.

| Agent | Responsibility |
|---|---|
| `DirectPromptAgent` | Sends a prompt to the LLM with no extra context. This is the baseline. |
| `AugmentedPromptAgent` | Adds a persona (system prompt) to shape the response. |
| `KnowledgeAugmentedPromptAgent` | Adds a persona plus supplied knowledge, and answers only from that knowledge. |
| `RAGKnowledgePromptAgent` | Chunks a text, embeds the chunks, and retrieves the most relevant one for a prompt. *(Provided by the course.)* |
| `EvaluationAgent` | Judges a worker agent's answer against criteria and sends feedback until it passes or hits the attempt limit. |
| `ScoredEvaluationAgent` | An `EvaluationAgent` that also gives a 1-10 score and rationale. *(My extension.)* |
| `RoutingAgent` | Picks the best agent for a task by comparing embeddings of the task and each agent's description. |
| `ActionPlanningAgent` | Extracts an ordered list of steps from a prompt using its knowledge. |

## Tech Stack

- **Python**
- **OpenAI API**: chat models and `text-embedding-3-large` for routing
- **numpy / pandas** for similarity and text chunking
- **python-dotenv** for the API key
- Standard `logging` for the run log

## How It Works

1. **Plan.** The `ActionPlanningAgent` turns the workflow prompt into a list of steps.
2. **Route.** For each step, the `RoutingAgent` embeds the step and each team's description, and picks the highest cosine similarity.
3. **Work.** The chosen team's `KnowledgeAugmentedPromptAgent` produces a draft, grounded in the product spec.
4. **Evaluate.** The team's `EvaluationAgent` checks the draft against the required structure. If it fails, it sends feedback and the worker retries, up to 5 attempts.
5. **Collect.** Each accepted (or flagged-unvalidated) result is stored. At the end, all results are printed as the consolidated plan.

## Setup and Installation

```bash
# 1. Enter the project folder
cd agentic-project-planning-workflow

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create a .env file with your key
echo 'OPENAI_API_KEY="your_key_here"' > phase_2/.env

# 5. Add the product spec the workflow reads
#    phase_2/Product-Spec-Email-Router.txt is included in the repo

# 6. Run the workflow from the phase_2 folder
cd phase_2
python agentic_workflow.py
```

Notes:
- `base_agents.py` is hard-coded to the Vocareum proxy (`https://openai.vocareum.com/v1`), so a Udacity key works as-is. To use a standard OpenAI key, change the `base_url` constant at the top of `workflow_agents/base_agents.py` and the `base_url` in `agentic_workflow.py`.
- **Never commit `.env`.**
- Each run makes many chat and embedding calls, so expect API costs. Routing is embedding-heavy because it re-embeds descriptions on every step.

## Usage and Example

```bash
cd phase_2 && python agentic_workflow.py
```

The default prompt is: *"Generate a full project plan for the Email Router product, including the user stories, the product features, and the development tasks."*

Excerpt from the saved run (`phase_2/agentic_workflow_output.txt`):

```
--- Executing step 1: 1. Identify user stories for the Email Router product ---
[Router] Best agent: Product Manager (score=0.447)
 Step 1: Worker agent generates a response to the prompt
 Step 2: Evaluator agent judges the response  → "Yes, the answer follows the structure..."
 Step 3: ✅ Final solution accepted.
 Step 6: Score: 9 - Each user story clearly identifies a specific persona, ...

As a Customer Support Representative, I want the Email Router system to automate
responses to routine inquiries so that I can focus on complex customer issues.
```

The workflow is general-purpose. Swapping the prompt (for example "Define only the key features for the Email Router product") changes which steps are produced and which teams are routed to.

## Concepts Used

| Concept | How it appears in this project |
|---|---|
| **Reusable agent building blocks** | Seven agent classes of increasing capability, each tested on its own in `phase_1`. |
| **Persona prompting** | System prompts assign each agent a role. |
| **Knowledge-augmented prompting** | Agents are given domain knowledge (the product spec) and told to use only that. |
| **Retrieval (RAG)** | `RAGKnowledgePromptAgent` retrieves relevant chunks by embedding similarity. |
| **Evaluator-optimizer loop** | A worker produces output, an evaluator critiques it, and the worker retries using that feedback. |
| **Semantic routing** | Embedding similarity picks the right agent, instead of hard-coded rules. |
| **Planning / task decomposition** | The action planner converts a goal into ordered steps. |
| **Workflow orchestration** | A script chains planner, router, workers and evaluators. |
| **Error handling and logging** | Failed calls are logged and recorded, and the run continues. |

## Design Decisions

- **Phase 1 as a library, Phase 2 as a workflow.** Agents are built and tested separately, then composed. This makes the workflow reusable for other products.
- **Worker plus evaluator pairs per role.** A separate judge with explicit criteria is more reliable than asking one agent to check itself. The tradeoff is extra LLM calls per step.
- **Embedding-based routing.** It's flexible and doesn't need hand-written rules. It depends on good route descriptions. The route descriptions in `agentic_workflow.py` state what each team does *not* do, to avoid misrouting.
- **Bounded retries (`max_interactions=5`).** This prevents infinite loops, and results that never pass are flagged as not validated.
- **Per-step error handling.** One failed step doesn't discard the whole plan.

## Testing

Each of the seven agents has its own script in `phase_1/`, with the terminal output saved beside it:

| Script | Saved output |
|---|---|
| `direct_prompt_agent.py` | `direct_prompt_agent_output.txt` |
| `augmented_prompt_agent.py` | `augmented_prompt_agent_output.txt` |
| `knowledge_augmented_prompt_agent.py` | `knowledge_augmented_prompt_agent_output.txt` |
| `rag_knowledge_prompt_agent.py` | `rag_knowledge_prompt_agent_output.txt` |
| `evaluation_agent.py` | `evaluation_agent_output.txt` |
| `routing_agent.py` | `routing_agent_output.txt` |
| `action_planning_agent.py` | `action_planning_agent_output.txt` |

The end-to-end workflow run is saved in `phase_2/agentic_workflow_output.txt`. Testing is manual and inspects the printed traces. There is no automated test suite.

## Where Else This Pattern Can Be Used

- **Requirements to backlog:** turn PRDs, RFPs or meeting notes into tickets for Jira or Linear.
- **Content pipelines:** an outline planner routes sections to writer agents, with editor agents checking style.
- **Customer support triage:** route tickets to specialist agents, with a QA agent reviewing replies.
- **Legal and compliance review:** a planner splits a contract review into clause checks, with reviewers evaluated against checklists.
- **Report generation:** analysts, writers and fact-checkers as worker and evaluator pairs.
- **Code-generation workflows:** a planner, coder agents, and reviewer agents with explicit acceptance criteria.

## Limitations and Future Improvements

Current limitations:
- Routing re-embeds route descriptions on every step, which is slow and costly.
- Evaluators are LLMs applying text criteria, so they can approve flawed output or reject good output.
- Steps are executed independently, so later steps (tasks) don't automatically receive earlier results (stories, features).
- The product spec file isn't included and is read from a hard-coded filename.
- Terminal output only, with no structured export.

Improvements for a real application:

1. **Cache route embeddings** and compute them once.
2. **Pass context forward:** feed approved stories into the feature step, and features into the task step, for traceability.
3. **Structured outputs** (JSON schema with Pydantic) instead of text parsing, then export to Jira, Linear or CSV.
4. **Hybrid evaluation:** deterministic format checks plus an LLM judge for quality.
5. **Human-in-the-loop review** before the plan is published, with an approval step.
6. **Configurable teams and criteria** in YAML, so TPMs can add roles without editing code.
7. **Parallel step execution** where steps are independent.
8. **A UI or API** (FastAPI, Streamlit) that accepts a spec upload.
9. **Automated tests** with mocked LLM calls, and cost and token tracking.
10. **Support for more spec formats**, such as PDF and Confluence pages.

## Project Structure

```
agentic-project-planning-workflow/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── project_overview.md             # original course brief
├── phase_1/                        # the agent library and a test script per agent
│   ├── workflow_agents/base_agents.py
│   ├── *_agent.py                  # one test script per agent
│   └── *_output.txt                # saved terminal output of each test
└── phase_2/                        # the workflow
    ├── agentic_workflow.py
    ├── agentic_workflow_output.txt
    └── workflow_agents/base_agents.py   # copy of the library
```

## Learning Context

This project is part of my learning of **Agentic AI** through the **Udacity Agentic AI course**. It covers prompting patterns, RAG, evaluator loops, routing, planning and workflow orchestration. The project brief and starter code come from Udacity. I implemented the agent library, test scripts and workflow, including the `ScoredEvaluationAgent` and logging and error-handling extensions.

## License

Released under the MIT License (see [LICENSE](LICENSE)). Built for educational purposes.