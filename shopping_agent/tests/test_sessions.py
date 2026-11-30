from agentkernel.core import ToolContext
from agentkernel.core.base import Session
from shopping_agent.app.tools import get_current_cart


def _get_cart(session):
    context = ToolContext(runtime=None, agent=None, session=session, requests=[])
    context.set()
    try:
        return get_current_cart()
    finally:
        context.reset()


def test_customers_have_separate_carts():
    customer_a = Session("customer-a")
    customer_b = Session("customer-b")

    _get_cart(customer_a).add(1, 2)
    _get_cart(customer_b).add(3, 1)

    assert _get_cart(customer_a).items == {1: 2}
    assert _get_cart(customer_b).items == {3: 1}


def test_same_customer_keeps_cart():
    session = Session("customer-a")

    _get_cart(session).add(1, 1)
    _get_cart(session).add(1, 1)

    assert _get_cart(session).items == {1: 2}
