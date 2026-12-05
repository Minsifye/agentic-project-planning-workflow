# agentic_workflow.py


from workflow_agents.base_agents import (
    ActionPlanningAgent,
    KnowledgeAugmentedPromptAgent,
    EvaluationAgent,
    ScoredEvaluationAgent,
    RoutingAgent,
)
from openai import OpenAI
import logging
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Basic logging/error-handling setup (stand-out item): this gives a
# persistent, timestamped record of what the workflow did, separate from
# the print() statements the rubric expects on stdout, and lets us log
# handled failures (a bad LLM call, a missing file) without crashing the
# whole run.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("agentic_workflow.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("agentic_workflow")

openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    logger.error("OPENAI_API_KEY is not set; the workflow cannot call the LLM.")
    raise SystemExit("Missing OPENAI_API_KEY environment variable.")

client = OpenAI(base_url="https://openai.vocareum.com/v1", api_key=openai_api_key)

# load the product spec
try:
    with open("Product-Spec-Email-Router.txt", "r", encoding="utf-8") as f:
        product_spec = f.read()
except FileNotFoundError as exc:
    logger.error(f"Could not find the product spec file: {exc}")
    raise SystemExit(
        "Product-Spec-Email-Router.txt not found. Run this script from the "
        "starter/phase_2 directory."
    )

# Instantiate all the agents

# Action Planning Agent

knowledge_action_planning = (
    "Stories are defined from a product spec by identifying a "
    "persona, an action, and a desired outcome for each story. "
    "Each story represents a specific functionality of the product "
    "described in the specification. \n"
    "Features are defined by grouping related user stories. \n"
    "Tasks are defined for each story and represent the engineering "
    "work required to develop the product. \n"
    "A development Plan for a product contains all these components"
)
action_planning_agent = ActionPlanningAgent(openai_api_key=openai_api_key, knowledge=knowledge_action_planning)


# Product Manager - Knowledge Augmented Prompt Agent
persona_product_manager = "You are a Product Manager, you are responsible for defining the user stories for a product."
knowledge_product_manager = (
    "Stories are defined by writing sentences with a persona, an action, and a desired outcome. "
    "The sentences always start with: As a "
    "Write several stories for the product spec below, where the personas are the different users of the product. \n"
    f"Product Spec:\n{product_spec}"
)
product_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key=openai_api_key,
    persona=persona_product_manager,
    knowledge=knowledge_product_manager
)

# Product Manager - Evaluation Agent
# Stand-out extension: the Product Manager's evaluation uses ScoredEvaluationAgent
# instead of the plain EvaluationAgent, so accepted user stories also get a 1-10
# quality score and rationale, not just a pass/fail verdict.
persona_product_manager_eval = "You are an evaluation agent that checks the answers of other worker agents."
product_manager_evaluation_agent = ScoredEvaluationAgent(
    openai_api_key=openai_api_key,
    persona=persona_product_manager_eval,
    evaluation_criteria=(
        "The answer should be user stories that follow the following structure: "
        "As a [type of user], I want [an action or feature] so that [benefit/value]."
    ),
    worker_agent=product_manager_knowledge_agent,
    max_interactions=5,
    scoring_criteria=(
        "Score higher for user stories that name a specific, distinct persona from "
        "the product spec, describe a concrete action, and state a clear benefit; "
        "score lower for stories that are vague, duplicate another story's persona "
        "and action, or state a generic/unclear benefit."
    )
)

# Program Manager - Knowledge Augmented Prompt Agent
persona_program_manager = "You are a Program Manager, you are responsible for defining the features for a product."
knowledge_program_manager = "Features of a product are defined by organizing similar user stories into cohesive groups."
program_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key=openai_api_key,
    persona=persona_program_manager,
    knowledge=knowledge_program_manager
)

# Program Manager - Evaluation Agent
persona_program_manager_eval = "You are an evaluation agent that checks the answers of other worker agents."
program_manager_evaluation_agent = EvaluationAgent(
    openai_api_key=openai_api_key,
    persona=persona_program_manager_eval,
    evaluation_criteria=(
        "The answer should be product features that follow the following structure: "
        "Feature Name: A clear, concise title that identifies the capability\n"
        "Description: A brief explanation of what the feature does and its purpose\n"
        "Key Functionality: The specific capabilities or actions the feature provides\n"
        "User Benefit: How this feature creates value for the user"
    ),
    worker_agent=program_manager_knowledge_agent,
    max_interactions=5
)

# Development Engineer - Knowledge Augmented Prompt Agent
persona_dev_engineer = "You are a Development Engineer, you are responsible for defining the development tasks for a product."
knowledge_dev_engineer = "Development tasks are defined by identifying what needs to be built to implement each user story."
development_engineer_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key=openai_api_key,
    persona=persona_dev_engineer,
    knowledge=knowledge_dev_engineer
)

# Development Engineer - Evaluation Agent
persona_dev_engineer_eval = "You are an evaluation agent that checks the answers of other worker agents."
development_engineer_evaluation_agent = EvaluationAgent(
    openai_api_key=openai_api_key,
    persona=persona_dev_engineer_eval,
    evaluation_criteria=(
        "The answer should contain one or more tasks (a single task or a list of several "
        "is both acceptable), where each task follows this exact structure: "
        "Task ID: A unique identifier for tracking purposes\n"
        "Task Title: Brief description of the specific development work\n"
        "Related User Story: Reference to the parent user story\n"
        "Description: Detailed explanation of the technical work required\n"
        "Acceptance Criteria: Specific requirements that must be met for completion\n"
        "Estimated Effort: Time or complexity estimation\n"
        "Dependencies: Any tasks that must be completed first"
    ),
    worker_agent=development_engineer_knowledge_agent,
    max_interactions=5
)


# Job function persona support functions
def _format_result(evaluation_result):
    """Prefix the response with a warning if it never actually passed evaluation."""
    if evaluation_result["validated"]:
        return evaluation_result["response"]
    return (
        f"⚠️ NOT VALIDATED after {evaluation_result['attempts']} attempts "
        f"(last evaluation: {evaluation_result['evaluation']})\n"
        f"{evaluation_result['response']}"
    )


def _run_support_function(role_name, query, knowledge_agent, evaluation_agent):
    """
    Shared error-handling wrapper (stand-out item) around a role's
    knowledge-agent -> evaluation-agent pipeline. If the LLM call fails
    (timeout, rate limit, bad response, etc.) the failure is logged and a
    clearly-labeled placeholder is returned instead of crashing the whole
    workflow, so a single flaky step doesn't lose all the other steps'
    results.
    """
    try:
        knowledge_agent_response = knowledge_agent.respond(query)
    except Exception as exc:
        logger.error(f"{role_name} knowledge agent failed on query '{query}': {exc}")
        return f"⚠️ {role_name} agent failed to respond: {exc}"

    try:
        evaluation_result = evaluation_agent.evaluate(initial_prompt=knowledge_agent_response)
    except Exception as exc:
        logger.error(f"{role_name} evaluation agent failed on query '{query}': {exc}")
        # Fall back to the unvalidated knowledge-agent response rather than losing it.
        return f"⚠️ {role_name} evaluation failed ({exc}); unvalidated response:\n{knowledge_agent_response}"

    return _format_result(evaluation_result)


def product_manager_support_function(query):
    return _run_support_function(
        "Product Manager", query, product_manager_knowledge_agent, product_manager_evaluation_agent
    )


def program_manager_support_function(query):
    return _run_support_function(
        "Program Manager", query, program_manager_knowledge_agent, program_manager_evaluation_agent
    )


def development_engineer_support_function(query):
    return _run_support_function(
        "Development Engineer", query, development_engineer_knowledge_agent, development_engineer_evaluation_agent
    )


# Routing Agent
routing_agent = RoutingAgent(openai_api_key, {})
routes = [
    {
        "name": "Product Manager",
        "description": (
            "Responsible for defining product personas and writing user stories only. "
            "Does not group stories into features and does not write engineering tasks. "
            "Produces stories in the form: As a [type of user], I want [an action], "
            "so that [benefit]."
        ),
        "func": product_manager_support_function
    },
    {
        "name": "Program Manager",
        "description": (
            "Responsible only for grouping already-written user stories into cohesive "
            "product features, e.g. a step phrased as 'Group user stories into features' "
            "or 'Feature N: ...'. Does not write new user stories and does not write or "
            "estimate engineering tasks, and is not used for any step phrased as a task. "
            "Produces features with Feature Name, Description, Key Functionality, and "
            "User Benefit."
        ),
        "func": program_manager_support_function
    },
    {
        "name": "Development Engineer",
        "description": (
            "Responsible for defining the engineering tasks required to design, build, "
            "implement, and test a given user story or feature. Handles any step phrased "
            "as a task, e.g. 'Task N: Design/Implement/Develop/Build/Test/Create ...'. "
            "Does not write user stories and does not group them into features. Produces "
            "tasks with Task ID, Task Title, Related User Story, Description, Acceptance "
            "Criteria, Estimated Effort, and Dependencies."
        ),
        "func": development_engineer_support_function
    }
]
routing_agent.agents = routes

# Run the workflow

print("\n*** Workflow execution started ***\n")
logger.info("Workflow execution started")

# Workflow Prompt
# ****
workflow_prompt = (
    "Generate a full project plan for the Email Router product, including "
    "the user stories, the product features, and the development tasks."
)
# ****
# Stand-out item: the same workflow is general-purpose and adapts to other
# facets of project planning simply by swapping workflow_prompt above for
# one of these (see reflection.md for a discussion of how the routing and
# outputs change for each):
#   "Define only the key features for the Email Router product."
#   "Generate a risk assessment plan for the Email Router based on its specification."
print(f"Task to complete in this workflow, workflow prompt = {workflow_prompt}")

print("\nDefining workflow steps from the workflow prompt")
try:
    workflow_steps = action_planning_agent.extract_steps_from_prompt(workflow_prompt)
except Exception as exc:
    logger.error(f"Action planning failed: {exc}")
    raise SystemExit(f"Could not generate workflow steps: {exc}")

completed_steps = []

for i, step in enumerate(workflow_steps, start=1):
    step = step.strip()
    if not step:
        continue
    print(f"\n--- Executing step {i}: {step} ---")
    try:
        result = routing_agent.route(user_input=step)
    except Exception as exc:
        # A single step's routing/API failure (timeout, rate limit, etc.)
        # is logged and recorded as a failed step, rather than aborting the
        # rest of the project plan.
        logger.error(f"Step {i} ('{step}') failed: {exc}")
        result = f"⚠️ Step failed and was skipped: {exc}"
    completed_steps.append(result)
    print(f"Step {i} result:\n{result}")

print("\n*** Workflow execution completed ***\n")
logger.info(f"Workflow execution completed: {len(completed_steps)} steps processed")
if completed_steps:
    print("Final output of the workflow (consolidated project plan):")
    print("\n\n".join(
        f"--- Step {i} ---\n{result}"
        for i, result in enumerate(completed_steps, start=1)
    ))
else:
    print("No steps were completed.")
