# Multi-Agent Study Planner

A four-agent study-planning system built with **LangChain + LangGraph**, powered by **Groq** (Llama 3.3 70B).

## Agents & workflow

```
Topic Analyzer  ->  Resource Curator  ->  Schedule Builder  ->  Quiz Generator
```

1. **Topic Analyzer** – breaks the topic into ordered subtopics with difficulty + hour estimates.
2. **Resource Curator** – recommends 2 resources per subtopic across mixed formats.
3. **Schedule Builder** – produces a day-by-day study plan respecting the time budget.
4. **Quiz Generator** – writes a practice quiz, one question per subtopic.

State is shared via a `TypedDict` (`StudyState`) — every node reads and enriches it.

## Setup

1. Create a `.env` file in the project root and add your Groq API key:
   ```
   GROQ_API_KEY=your_key_here
   ```

2. Install dependencies and run:
   ```bash
   pip install -r requirements.txt
   python multi_agent_system.py
   ```

You'll be prompted for: topic, skill level, days available, hours per day. The final report prints subtopics, resources, the daily schedule, and the quiz.