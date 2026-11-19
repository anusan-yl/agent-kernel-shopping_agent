from agents import Agent as OpenAIAgent

from agentkernel.openai import OpenAIToolBuilder

from app.tools import (
    list_products,
    search_products,
    get_product_details,
    recommend_by_budget,
)

product_agent = OpenAIAgent(
    name="product_agent",
    handoff_description="Search_products,compare_products,get_product_details and reccomend products within the budget",
    instructions="""
You are a product specialist agent. Search the actual product catelog.
recommend products based on customer needs.
never invent customer_id or products """,
    tools=[
        OpenAIToolBuilder.bind([list_products]),
        OpenAIToolBuilder.bind([search_products]),
        OpenAIToolBuilder.bind([get_product_details]),
        OpenAIToolBuilder.bind([recommend_by_budget]),
    ],
)
