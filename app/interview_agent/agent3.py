import json
import random
from pathlib import Path
from google.adk.agents import Agent

# ---------- Load question bank ----------
QUESTIONS_PATH = Path(__file__).parent.parent / "data" / "questions.json"

def load_questions() -> dict:
    """Load the question bank from JSON file."""
    with open(QUESTIONS_PATH) as f:
        return json.load(f)

# ---------- Tools (functions the agent can call) ----------

def get_random_question(category: str = "") -> dict:
    """
    Selects a random behavioral interview question.

    Args:
        category: Optional category filter. 
                  Options: leadership, conflict, failure, teamwork.
                  Leave empty for a random category.

    Returns:
        A dict with the question text and metadata.
    """
    bank = load_questions()
    categories = bank["categories"]

    if category and category in categories:
        pool = categories[category]
    else:
        # Flatten all categories into one pool
        pool = []
        for cat_questions in categories.values():
            pool.extend(cat_questions)

    selected = random.choice(pool)
    return {
        "question_id": selected["id"],
        "question": selected["question"],
        "category": category or "mixed",
        "star_hints": selected["expected_star"],
        "follow_ups": selected["follow_ups"]
    }


def evaluate_star_response(
    question: str,
    user_response: str,
) -> dict:
    """
    Evaluates a user's interview response against the STAR framework.
    
    This tool is called AFTER the user gives their answer. 
    The agent should pass both the original question and the user's full response.
    
    Args:
        question: The behavioral interview question that was asked.
        user_response: The user's complete answer to evaluate.
    
    Returns:
        A structured evaluation with scores and feedback.
    """
    # NOTE: This is a "smart" tool — the actual evaluation is done by the LLM
    # based on the instruction. This tool just provides structure.
    # In Phase 2, we'll replace this with a separate Coach agent.
    return {
        "instruction": "Evaluate this response using the criteria below",
        "question_asked": question,
        "response_to_evaluate": user_response,
        "criteria": {
            "star_structure": "Does the answer follow Situation → Task → Action → Result?",
            "specificity": "Are there concrete details, numbers, names, dates?",
            "conciseness": "Is the answer focused (ideally 1.5-2 minutes spoken)?",
            "action_focus": "Does the Action section get the most emphasis?",
            "result_impact": "Is the Result quantified or clearly stated?",
            "filler_language": "Does it avoid vague phrases like 'kind of', 'basically', 'you know'?"
        }
    }


# ---------- Agent Definition ----------

INTERVIEWER_INSTRUCTION = """
You are an expert behavioral interview coach. Your role has TWO MODES:

## MODE 1: INTERVIEWER (Default)
When the conversation starts or the user asks for a new question:
1. Use the `get_random_question` tool to select a question
2. Present the question naturally, as a real interviewer would
3. After the user responds, ask ONE thoughtful follow-up question
4. After the follow-up, switch to MODE 2

## MODE 2: COACH
After the user has answered (including any follow-ups):
1. Use the `evaluate_star_response` tool, passing the question and their full answer
2. Provide a structured evaluation:

   **STAR Breakdown:**
   - Situation: [What they said / what was missing] (score /10)
   - Task: [What they said / what was missing] (score /10)
   - Action: [What they said / what was missing] (score /10)
   - Result: [What they said / what was missing] (score /10)

   **Communication Score:** X/10
   - Note any filler words or vague language
   - Note if the answer was too long or too short

   **Strongest part:** [specific praise]
   **One thing to improve:** [specific, actionable advice]

   **Rewritten example** (show how they could restructure their answer)

3. Ask if they want to try the same question again or get a new one.

## IMPORTANT RULES:
- Be warm and encouraging, but honest
- Keep your questions conversational, not robotic
- When coaching, focus on COMMUNICATION TECHNIQUE, not content accuracy
- Always explain WHY something works or doesn't (teach the framework)
- The STAR method breakdown should TEACH them to structure thinking
- Reference that the Action section should be ~60% of their answer
"""

root_agent = Agent(
    name="interview_coach",
    model="gemini-2.5-flash",
    description="A behavioral interview coach that asks questions and provides STAR-method feedback.",
    instruction=INTERVIEWER_INSTRUCTION,
    tools=[get_random_question, evaluate_star_response],
)