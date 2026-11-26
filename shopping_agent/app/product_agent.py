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
    handoff_description="Finds products, compares prices and "
    "recommends products based on customer needs.",
    instructions="""
You are a product specialist agent.

1. Search the actual product catalog using tools.
2. Find products based on customer requirements.
3. Recommend products within the customer's budget.
4. Provide accurate product IDs, prices and stock.
5. Never invent product information.
6. Use short, relevant search keywords.
7. If a search fails, try simpler keywords.
8. All prices are in Sri Lankan rupees. """,
    tools=OpenAIToolBuilder.bind(
        [list_products, search_products, get_product_details, recommend_by_budget]
    ),
)
