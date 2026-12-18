import os
from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch


class Source(BaseModel):
    """[EN] One cited source / [中] 一条引用来源"""
    url: str = Field(description="The URL of the source")


class Posting(BaseModel):
    """One job posting """
    company: str = Field(description="Hiring company")
    role: str = Field(description="Job title")
    location: str = Field(description="City / district")
    url: str = Field(description="Job posting URL")
    posted: str = Field(default="unknown", description="Posting date or relative time, e.g. '5 days ago'")

class AgentResponse(BaseModel):
    summary: str = Field(description="One-paragraph summary")
    postings: List[Posting] = Field(default_factory=list, description="Job postings found")


llm = ChatOpenAI(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    temperature=0,
)

search = TavilySearch(max_results=3, include_raw_content=False)

SYSTEM_PROMPT = """You are a research assistant. You have exactly two tools:
- `tavily_search`: search the web
- `AgentResponse`: submit the final answer (the ONLY way to finish)

Hard rules:
1. Call `tavily_search` at most 2 times. One good query is usually enough.
2. Stop searching as soon as you have any usable results. Partial is acceptable.
3. If you cannot find all 3 postings, report the ones you found and state how many are missing.
4. Never invent urls, company names or salaries.
5. Finish by calling `AgentResponse` exactly once. Never answer in plain text.
"""

agent = create_agent(
    model=llm,
    tools=[search],
    system_prompt=SYSTEM_PROMPT,                              # ← 关键：必须传进去
    response_format=ToolStrategy(AgentResponse, handle_errors=False),
)


def main():
    result = agent.invoke(
        {"messages": [HumanMessage(content="search for 3 job posting for an ai engineer using langchain in HK on linkedin and list their details")]},
        config={"recursion_limit": 40},                        # ← 关键：留余量
    )
    print(result["structured_response"].model_dump_json(indent=2))


if __name__ == "__main__":
    main()
