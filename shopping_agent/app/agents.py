from agents import Agent as OpenAIAgent
import os
from agentkernel.openai import OpenAIToolBuilder
from app.product_agent import product_agent
from app.order_agent import order_agent

from app.tools import (
    get_category_list,
    list_products,
    search_products,
    get_product_details,
    recommend_by_budget,
    get_category_list,
    view_cart,
    remove_from_cart,
    clear_cart,
    add_to_cart,
)

# Your responsibilities
#     1.Answer customer questions
#     2. Search available products
#     3.Check product prices.
#     4.Check stock Availability.
#     5.Recommend products within a budget.
#     6.Search products.
#     7.Recommend products based on user requirements.
#     8.Add products to the shopping cart.
#     9.View and remove cart items.
#     10.Calculate cart total.

#     Important rules:
#     -Use tools for product information.
#     -Never invent prices or stock quantities.
#     -All prices are in Srilankan rupees.
#     -Only recommend products available in the database.
#     -Give clear and helpful answer.
#     -Ask for confirmation before placing the order.

shopping_agent = OpenAIAgent(
    name="shopping_assistant",
    model=os.environ.get("OPENAI_MODEL", "gpt-4.1-mini"),
    instructions="""You are an intelligent shopping assistant.
    
    Your responsibilities:
    1. Understand customer requirements.
    2. Help customers to find suitable products.
    3. Delegate product searches to product agent.
    4. Delgate order questions to order_agent.
    5. Never invent product information.
    6. Do not claim checkout is completed

    Use specialist agents whenever appropriate. 
    """,
    handoffs=[product_agent, order_agent],
    tools=OpenAIToolBuilder.bind(
        [
            list_products,
            search_products,
            get_product_details,
            recommend_by_budget,
            get_category_list,
            view_cart,
            remove_from_cart,
            clear_cart,
            add_to_cart,
        ]
    ),
)

# shopping_agent = OpenAIAgent(
#     name="shopping_assistant",
#     instructions="""
# You are main an AI shopping assistant.

# Help customers find suitable products, Delegate product searches and comparisons to the product specialist.
# Do not invent product details, prices, or stock quantities. Use the product specialist for accurate information.

# """,
# )
