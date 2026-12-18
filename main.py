import os
from dotenv import load_dotenv

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch


# @tool 
# def search(query: str) -> str:
#     """
#     Tool that searches the web for information
#     Args:
#         query: The query to search for
#     Returns:
#         The search results
#     """
#     print(f"Searching the web for {query}")
#     return tavily.search(query=query)

llm = ChatOpenAI(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    temperature=0,
)

tools = [TavilySearch()]
agent = create_agent(model = llm,tools = tools)

def main():
    print("Hello from langgraph!")
    result = agent.invoke({"messages":[HumanMessage(content="search for 3 job posting for an ai engineer using langchain in HK on linkedin (they are still hiring)and list their details")]})
    print(result["messages"][-1].content)
if __name__ == "__main__":
    main()
