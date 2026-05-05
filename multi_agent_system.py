"""
Multi-Agent Study Planner
=========================
A four-agent system built with LangChain + LangGraph and powered by Groq.

Workflow:
    Topic Analyzer  ->  Resource Curator  ->  Schedule Builder  ->  Quiz Generator

Each agent reads from and writes to a shared state object, so later agents can
build on the work of earlier ones (e.g. the scheduler knows which subtopics
the analyzer produced and how many resources the curator found).
"""

import os
import json
from typing import TypedDict, List, Dict, Any
from getpass import getpass

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END

load_dotenv()


# ---------------------------------------------------------------------------
# Shared state passed between every node in the graph
# ---------------------------------------------------------------------------
class StudyState(TypedDict):
    topic: str
    days_available: int
    hours_per_day: float
    skill_level: str

    subtopics: List[Dict[str, Any]]
    resources: List[Dict[str, Any]]
    schedule: List[Dict[str, Any]]
    quiz: List[Dict[str, Any]]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_llm() -> ChatGroq:
    """Build the Groq chat model using the GROQ_API_KEY from .env file."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Please add it to your .env file."
        )
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.4,
    )


def parse_json(raw: str) -> Any:
    """Pull the first JSON array/object out of an LLM response."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
    start = min(
        (raw.find(c) for c in "[{" if raw.find(c) != -1),
        default=-1,
    )
    if start == -1:
        return []
    depth = 0
    opener = raw[start]
    closer = "]" if opener == "[" else "}"
    for i in range(start, len(raw)):
        if raw[i] == opener:
            depth += 1
        elif raw[i] == closer:
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(raw[start : i + 1])
                except json.JSONDecodeError:
                    return []
    return []


def banner(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


# ---------------------------------------------------------------------------
# Agent 1 - Topic Analyzer
# Breaks the user's topic into ordered subtopics with difficulty estimates.
# ---------------------------------------------------------------------------
def topic_analyzer(state: StudyState) -> StudyState:
    banner("Agent 1: Topic Analyzer")
    llm = get_llm()
    prompt = f"""You are a curriculum designer. Break the topic below into 5-8
ordered subtopics suitable for a {state['skill_level']} learner.

Topic: {state['topic']}

Return ONLY a JSON array. Each element must have:
  "name"        : short subtopic title
  "summary"     : 1-2 sentence description
  "difficulty"  : "easy" | "medium" | "hard"
  "est_hours"   : approximate study hours (number)
"""
    response = llm.invoke([
        SystemMessage(content="You output strict JSON, nothing else."),
        HumanMessage(content=prompt),
    ])
    subtopics = parse_json(response.content) or []
    state["subtopics"] = subtopics

    print(f"Identified {len(subtopics)} subtopics:")
    for i, s in enumerate(subtopics, 1):
        print(f"  {i}. {s.get('name')}  [{s.get('difficulty')}, ~{s.get('est_hours')}h]")
    return state


# ---------------------------------------------------------------------------
# Agent 2 - Resource Curator
# For each subtopic, recommends learning resources of varied formats.
# ---------------------------------------------------------------------------
def resource_curator(state: StudyState) -> StudyState:
    banner("Agent 2: Resource Curator")
    llm = get_llm()
    subtopic_list = "\n".join(
        f"- {s['name']}: {s.get('summary', '')}" for s in state["subtopics"]
    )
    prompt = f"""You are a learning-resource librarian. For each subtopic below,
recommend 2 high-quality resources. Mix formats (video, article, book,
interactive, course).

Subtopics:
{subtopic_list}

Return ONLY a JSON array. Each element:
  "subtopic" : the subtopic name (must match exactly)
  "title"    : resource title
  "format"   : "video" | "article" | "book" | "course" | "interactive"
  "why"      : one sentence on why this fits a {state['skill_level']} learner
"""
    response = llm.invoke([
        SystemMessage(content="You output strict JSON, nothing else."),
        HumanMessage(content=prompt),
    ])
    resources = parse_json(response.content) or []
    state["resources"] = resources

    print(f"Curated {len(resources)} resources across {len(state['subtopics'])} subtopics.")
    by_format: Dict[str, int] = {}
    for r in resources:
        by_format[r.get("format", "?")] = by_format.get(r.get("format", "?"), 0) + 1
    for fmt, count in by_format.items():
        print(f"  - {fmt}: {count}")
    return state


# ---------------------------------------------------------------------------
# Agent 3 - Schedule Builder
# Produces a day-by-day study plan that respects the user's time budget.
# ---------------------------------------------------------------------------
def schedule_builder(state: StudyState) -> StudyState:
    banner("Agent 3: Schedule Builder")
    llm = get_llm()
    subtopic_list = json.dumps(state["subtopics"], indent=2)
    prompt = f"""You are a study coach. Build a {state['days_available']}-day study
schedule for the subtopics below. Each day has {state['hours_per_day']} hours
available. Distribute work so harder subtopics get more time, and include
short review/reflection slots.

Subtopics:
{subtopic_list}

Return ONLY a JSON array, one element per day:
  "day"        : day number (1..N)
  "focus"      : short headline for that day
  "blocks"     : array of objects with "subtopic", "activity", "minutes"
  "reflection" : one sentence prompting end-of-day review
"""
    response = llm.invoke([
        SystemMessage(content="You output strict JSON, nothing else."),
        HumanMessage(content=prompt),
    ])
    schedule = parse_json(response.content) or []
    state["schedule"] = schedule

    print(f"Built a {len(schedule)}-day plan:")
    for day in schedule:
        print(f"  Day {day.get('day')}: {day.get('focus')}")
    return state


# ---------------------------------------------------------------------------
# Agent 4 - Quiz Generator
# Creates a practice quiz so the learner can self-test after the plan.
# ---------------------------------------------------------------------------
def quiz_generator(state: StudyState) -> StudyState:
    banner("Agent 4: Quiz Generator")
    llm = get_llm()
    subtopic_names = [s["name"] for s in state["subtopics"]]
    prompt = f"""You are an assessment designer. Write a {len(subtopic_names)}-question
quiz - one question per subtopic - calibrated for a {state['skill_level']}
learner of "{state['topic']}".

Subtopics: {subtopic_names}

Return ONLY a JSON array. Each element:
  "subtopic" : subtopic name
  "question" : the question
  "type"     : "multiple_choice" | "short_answer"
  "options"  : array of 4 strings (only for multiple_choice, else [])
  "answer"   : the correct answer
"""
    response = llm.invoke([
        SystemMessage(content="You output strict JSON, nothing else."),
        HumanMessage(content=prompt),
    ])
    quiz = parse_json(response.content) or []
    state["quiz"] = quiz

    print(f"Generated {len(quiz)} practice questions.")
    return state


# ---------------------------------------------------------------------------
# Build the LangGraph workflow
# ---------------------------------------------------------------------------
def build_graph():
    graph = StateGraph(StudyState)

    graph.add_node("analyzer", topic_analyzer)
    graph.add_node("curator", resource_curator)
    graph.add_node("scheduler", schedule_builder)
    graph.add_node("quizzer", quiz_generator)

    graph.set_entry_point("analyzer")
    graph.add_edge("analyzer", "curator")
    graph.add_edge("curator", "scheduler")
    graph.add_edge("scheduler", "quizzer")
    graph.add_edge("quizzer", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Pretty-printer for the final report
# ---------------------------------------------------------------------------
def print_report(state: StudyState) -> None:
    banner("FINAL STUDY PLAN")
    print(f"Topic       : {state['topic']}")
    print(f"Skill level : {state['skill_level']}")
    print(f"Time budget : {state['days_available']} days x {state['hours_per_day']} h/day")

    print("\n--- Subtopics ---")
    for i, s in enumerate(state["subtopics"], 1):
        print(f"{i}. {s.get('name')} ({s.get('difficulty')}, ~{s.get('est_hours')}h)")
        print(f"   {s.get('summary')}")

    print("\n--- Resources ---")
    for r in state["resources"]:
        print(f"- [{r.get('format')}] {r.get('title')}  ->  {r.get('subtopic')}")
        print(f"    {r.get('why')}")

    print("\n--- Daily schedule ---")
    for day in state["schedule"]:
        print(f"\nDay {day.get('day')} - {day.get('focus')}")
        for block in day.get("blocks", []):
            print(
                f"  * {block.get('minutes')} min | {block.get('subtopic')}: "
                f"{block.get('activity')}"
            )
        if day.get("reflection"):
            print(f"  Reflection: {day['reflection']}")

    print("\n--- Practice quiz ---")
    for i, q in enumerate(state["quiz"], 1):
        print(f"\nQ{i} ({q.get('subtopic')}): {q.get('question')}")
        if q.get("type") == "multiple_choice":
            for opt in q.get("options", []):
                print(f"   - {opt}")
        print(f"   Answer: {q.get('answer')}")


# ---------------------------------------------------------------------------
# Entry point - dynamic user input
# ---------------------------------------------------------------------------
def main() -> None:
    banner("Multi-Agent Study Planner (LangChain + LangGraph + Groq)")
    print("Tell me what you want to learn and I'll assemble a study plan.\n")

    topic = input("What topic do you want to study? ").strip()
    while not topic:
        topic = input("Please enter a topic: ").strip()

    skill_level = input("Your skill level [beginner/intermediate/advanced] (default: beginner): ").strip().lower()
    if skill_level not in {"beginner", "intermediate", "advanced"}:
        skill_level = "beginner"

    try:
        days_available = int(input("How many days do you have? (default: 7): ").strip() or "7")
    except ValueError:
        days_available = 7

    try:
        hours_per_day = float(input("Hours per day? (default: 2): ").strip() or "2")
    except ValueError:
        hours_per_day = 2.0

    initial_state: StudyState = {
        "topic": topic,
        "days_available": days_available,
        "hours_per_day": hours_per_day,
        "skill_level": skill_level,
        "subtopics": [],
        "resources": [],
        "schedule": [],
        "quiz": [],
    }

    app = build_graph()
    final_state = app.invoke(initial_state)
    print_report(final_state)

    banner("Done")
    print("Good luck with your studies!\n")


if __name__ == "__main__":
    main()
