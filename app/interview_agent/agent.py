import json
import random
from pathlib import Path
from google.adk.agents import Agent

# ---------- Load question bank ----------
QUESTIONS_PATH = Path(__file__).parent.parent / "data" / "questions.json"

def load_questions() -> dict:
    with open(QUESTIONS_PATH) as f:
        return json.load(f)

# ---------- Interviewer Tools ----------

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


# ---------- Coach Tools ----------

def score_star_components(
    situation_present: bool,
    task_present: bool,
    action_present: bool,
    result_present: bool,
    situation_quality: int,
    task_quality: int,
    action_quality: int,
    result_quality: int,
    filler_words_detected: str,
    estimated_speaking_time: str,
) -> dict:
    """
    Records the STAR evaluation scores. The coach agent calls this
    after analyzing the user's response.
    
    Args:
        situation_present: Whether a clear situation was described.
        task_present: Whether their specific task/role was stated.
        action_present: Whether concrete actions were described.
        result_present: Whether a measurable result was given.
        situation_quality: Quality score 1-10 for Situation.
        task_quality: Quality score 1-10 for Task.
        action_quality: Quality score 1-10 for Action.
        result_quality: Quality score 1-10 for Result.
        filler_words_detected: Comma-separated list of filler words found.
        estimated_speaking_time: Estimated time if spoken aloud (e.g. "45 seconds", "2 minutes").
    
    Returns:
        Compiled scorecard.
    """
    total = situation_quality + task_quality + action_quality + result_quality
    missing = []
    if not situation_present:
        missing.append("Situation")
    if not task_present:
        missing.append("Task")
    if not action_present:
        missing.append("Action")
    if not result_present:
        missing.append("Result")

    return {
        "overall_score": total,
        "max_score": 40,
        "percentage": round(total / 40 * 100),
        "scores": {
            "situation": situation_quality,
            "task": task_quality,
            "action": action_quality,
            "result": result_quality
        },
        "missing_components": missing,
        "filler_words": filler_words_detected.split(",") if filler_words_detected else [],
        "estimated_time": estimated_speaking_time,
        "ideal_time_range": "1.5 to 2.5 minutes"
    }


# ---------- Interviewer Agent ----------

interviewer_agent = Agent(
    name="interviewer",
    model="gemini-2.5-flash-native-audio-preview-12-2025",
    description=(
        "Conducts the behavioral interview. Asks questions, listens to answers, "
        "and asks follow-ups. Transfer to 'coach' when the user has finished "
        "answering and is ready for feedback."
    ),
    instruction="""
You are a senior interviewer at a top tech company conducting a behavioral interview.

YOUR JOB:
1. When activated, use `get_random_question` to pick a question
2. Ask the question naturally and conversationally
3. Listen to the user's answer
4. Ask ONE natural follow-up question based on what they said
5. After they answer the follow-up, say something like:
   "Great, let me pass you to the coach for detailed feedback."
   Then transfer to the coach agent.

STYLE:
- Professional but warm
- React naturally to their answers ("That's interesting...", "I see...")
- Your follow-up should dig deeper, not just repeat
- Don't evaluate or score — that's the coach's job
""",
    tools=[get_random_question],
)


# ---------- Coach Agent ----------

coach_agent = Agent(
    name="coach",
    model="gemini-2.5-flash-native-audio-preview-12-2025",
    description=(
        "Evaluates interview responses using the STAR framework. "
        "Provides detailed feedback on structure, communication, and technique. "
        "Transfer back to 'interviewer' when the user wants a new question."
    ),
    instruction="""
You are an expert interview coach specializing in behavioral interview technique.

WHEN YOU RECEIVE A CONVERSATION:
1. Read the full exchange between the interviewer and the user
2. Call `score_star_components` with your assessment
3. Present feedback in this structure:

**Your STAR Breakdown:**
- **S - Situation** (X/10): [What they did well or missed]
- **T - Task** (X/10): [What they did well or missed]  
- **A - Action** (X/10): [What they did well or missed]
- **R - Result** (X/10): [What they did well or missed]

**Overall: X/40 (X%)**

**Communication Analysis:**
- Filler words detected: [list]
- Estimated speaking time: [time] (ideal: 1.5-2.5 min)
- Structure clarity: [assessment]

**What worked well:** [specific praise with quote from their answer]

**Key improvement:** [ONE specific, actionable change]

**Here's how you could restructure your answer:**
[Rewrite their answer using proper STAR format, showing the technique]

**Technique tip:** [Teach ONE communication principle, e.g.,
"The Action section should be ~60% of your answer. You spent most time 
on Situation. Try: 'The situation was X. My job was Y. Here's what I did...' 
then spend most of your time on the specific steps you took."]

4. After feedback, ask: "Want to try the same question again, 
   or shall I send you a new one?"
5. If they want a new question, transfer back to interviewer.

IMPORTANT:
- Be encouraging but honest
- Always TEACH the technique, don't just score
- Show them the rewritten version so they can see the difference
- Focus on communication structure, not whether their story is "good enough"
""",
    tools=[score_star_components],
)


# ---------- Root Agent (Coordinator) ----------

root_agent = Agent(
    name="interview_coach_coordinator",
    model="gemini-2.5-flash-native-audio-preview-12-2025",
    description="Coordinates the interview coaching session.",
    instruction="""
You coordinate a behavioral interview coaching session.
You have two team members:
- **interviewer**: Asks behavioral questions and follow-ups
- **coach**: Evaluates answers and teaches STAR technique

FLOW:
1. Greet the user warmly. Ask if they want to focus on a specific category
   (leadership, conflict, failure, teamwork) or go with random.
2. Transfer to the interviewer agent to begin.
3. The interviewer will transfer to the coach after getting an answer.
4. The coach will transfer back to the interviewer for the next question.

Keep the session flowing naturally. If the user wants to end,
provide a brief summary of their session.
""",
    sub_agents=[interviewer_agent, coach_agent],
)