import pytest
import pytest_asyncio
from agentkernel.test import Test

pytestmark = pytest.mark.asyncio(loop_scope="session")  # uses a single session for all tests


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def test_client():
    test = Test("demo.py")
    await test.start()
    try:
        yield test
    finally:
        await test.stop()


def cart_line(response: str) -> str:
    """The line the post-hook appends, read from the session rather than written by the model."""
    return response.lower().split("current cart:")[-1]


@pytest.mark.order(1)
async def test_native_tool_writes_the_context(test_client):
    response = await test_client.send("Add milk to my cart.")
    assert "milk" in cart_line(response)


@pytest.mark.order(2)
async def test_cart_persists_across_turns(test_client):
    response = await test_client.send("Add eggs as well.")
    assert "milk" in cart_line(response) and "eggs" in cart_line(response)


@pytest.mark.order(3)
async def test_bound_tool_reads_the_context(test_client):
    response = await test_client.send("What's in my cart right now?")
    answer = response.lower().split("current cart:")[0]
    assert "milk" in answer and "eggs" in answer
