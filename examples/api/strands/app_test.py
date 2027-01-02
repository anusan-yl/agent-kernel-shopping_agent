"""REST API tests for the Strands example. Requires OPENAI_API_KEY."""

import asyncio
import base64
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from agentkernel.test import Test

pytestmark = pytest.mark.asyncio(loop_scope="session")  # uses a single session for all tests

URL = "http://localhost:8000"
STARTUP_TIMEOUT = 90
IMAGE, PDF = Path("test_image.jpeg"), Path("test_pdf.pdf")


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def client():
    proc = subprocess.Popen([sys.executable, "app.py"])
    try:
        async with httpx.AsyncClient(base_url=URL, timeout=90.0) as http:
            deadline = time.monotonic() + STARTUP_TIMEOUT
            while True:
                assert proc.poll() is None, "app.py exited before it began serving"
                assert time.monotonic() < deadline, "app.py did not start in time"
                try:
                    await http.get("/")
                    break
                except httpx.TransportError:
                    await asyncio.sleep(0.25)
            yield http
    finally:
        proc.terminate()
        proc.wait()


async def chat(client, **body) -> str:
    response = await client.post("/api/v1/chat", json=body)
    assert response.status_code == 200, response.text
    return response.json()["result"]


async def test_tool_and_conversation(client):
    session_id = str(uuid.uuid4())
    reply = await chat(
        client, agent="support", session_id=session_id, prompt="I am Andy Dufresne. How much did I deposit?"
    )
    assert "250" in reply

    # The name is only in the first turn, so the answer comes from the restored conversation.
    reply = await chat(client, agent="support", session_id=session_id, prompt="What is my name?")
    assert "andy" in reply.lower()


async def test_image(client):
    prompt = "Describe this image in one sentence."
    image = {
        "name": "people",
        "mime_type": "image/jpeg",
        "image_data": base64.b64encode(IMAGE.read_bytes()).decode(),
    }
    reply = await chat(client, agent="general", session_id=str(uuid.uuid4()), prompt=prompt, images=[image])
    Test.compare(
        reply,
        ["The image is a grayscale illustration of a group of diverse, stylized people standing together."],
        user_input=prompt,
        threshold=0.3,
    )


async def test_pdf(client):
    file = {
        "name": "news",
        "mime_type": "application/pdf",
        "file_data": base64.b64encode(PDF.read_bytes()).decode(),
    }
    reply = await chat(
        client,
        agent="general",
        session_id=str(uuid.uuid4()),
        prompt="What is the new deadline in this file?",
        files=[file],
    )
    assert "12" in reply and "december" in reply.lower()


async def test_pdf_multipart(client):
    response = await client.post(
        "/api/v1/chat-multipart",
        data={
            "agent": "general",
            "session_id": str(uuid.uuid4()),
            "prompt": "What is the new deadline in this file?",
        },
        files={"files": (PDF.name, PDF.read_bytes(), "application/pdf")},
    )
    assert response.status_code == 200, response.text
    reply = response.json()["result"]
    assert "12" in reply and "december" in reply.lower()
