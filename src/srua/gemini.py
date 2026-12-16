"""Optional single-edit Gemini Live adapter. Only accepts simulated left/right edits."""

import os
from contextlib import asynccontextmanager
from dataclasses import dataclass

MODEL = "gemini-robotics-er-2-streaming-preview"
NAME = "select_simulated_side"


@dataclass(frozen=True)
class Edit:
    direction: str
    call_id: str | None = None


def config():
    from google.genai import types

    tool = dict(
        name=NAME,
        behavior="BLOCKING",
        description="Send one side to the simulated insertion controller.",
        parameters=dict(
            type="OBJECT",
            required=["side"],
            properties={"side": dict(type="STRING", enum=["LEFT", "RIGHT"])},
        ),
    )
    return types.LiveConnectConfig(
        response_modalities=["TEXT"],
        tools=[{"function_declarations": [tool]}],
        system_instruction=types.Content(
            parts=[
                types.Part(
                    text="Use the provided simulation tool exactly once for the requested side."
                )
            ]
        ),
    )


@asynccontextmanager
async def connect():
    from google import genai

    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError("Set GEMINI_API_KEY for the opt-in live demo.")
    client = genai.Client(api_key=key, vertexai=False, http_options={"api_version": "v1beta"})
    async with client.aio as api:
        async with api.live.connect(model=MODEL, config=config()) as session:
            yield session


async def request(session, direction):
    from google.genai import types

    if direction not in ("LEFT", "RIGHT"):
        raise ValueError("Direction must be LEFT or RIGHT")
    message = types.Content(
        role="user",
        parts=[types.Part(text=f"Simulation fixture update. Switch to {direction} now.")],
    )
    await session.send_client_content(turns=message, turn_complete=True)
    async for response in session.receive():
        call = response.tool_call
        if call is None:
            continue
        calls = call.function_calls or []
        if len(calls) != 1:
            raise ValueError("Expected a single tool call")
        item = calls[0]
        args = item.args or {}
        if item.name != NAME or set(args) != {"side"} or args["side"] not in ("LEFT", "RIGHT"):
            raise ValueError("Invalid tool or side")
        return Edit(args["side"], item.id)
    return None


async def receipt(session, edit, applied, completed):
    """Send the measured task outcome after simulation has actually ended."""
    from google.genai import types

    result = types.FunctionResponse(
        id=edit.call_id, name=NAME, response={"applied": applied, "completed": completed}
    )
    await session.send_tool_response(function_responses=[result])
