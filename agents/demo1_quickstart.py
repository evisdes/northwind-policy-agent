"""Demo 1: ADK's getting-started agent (weather + time), run with OpenAI via LiteLLM.

This is the stock ADK quickstart ("multi_tool_agent") kept as the starting point.
The real assignment agent adapted from it is agents/policy_agent.py.

Run from the project folder:
    .venv/bin/python -m agents.demo1_quickstart
"""

import asyncio
import datetime
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

from agents.trace import run_with_trace

load_dotenv()


def get_weather(city: str) -> dict:
    """Retrieves the current weather report for a specified city."""
    if city.lower() == "new york":
        return {
            "status": "success",
            "report": "The weather in New York is sunny with a temperature of 25 degrees Celsius.",
        }
    return {"status": "error", "error_message": f"Weather information for '{city}' is not available."}


def get_current_time(city: str) -> dict:
    """Returns the current time in a specified city."""
    if city.lower() != "new york":
        return {"status": "error", "error_message": f"Sorry, I don't have timezone information for {city}."}
    now = datetime.datetime.now(ZoneInfo("America/New_York"))
    return {"status": "success", "report": f"The current time in New York is {now:%Y-%m-%d %H:%M:%S %Z%z}"}


root_agent = Agent(
    name="weather_time_agent",
    model=LiteLlm(model="openai/gpt-4o-mini"),
    description="Agent to answer questions about the time and weather in a city.",
    instruction="You are a helpful agent who can answer user questions about the time and weather in a city.",
    tools=[get_weather, get_current_time],
)


if __name__ == "__main__":
    result = asyncio.run(run_with_trace(root_agent, "What is the weather and the time in New York?", "demo1"))
    print("\nFINAL ANSWER:", result["answer"])
