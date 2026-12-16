import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace as Data
from unittest.mock import AsyncMock

from srua import gemini
from srua.__main__ import evaluate


class TaskTests(unittest.TestCase):
    def test_example(self):
        file = Path(__file__).resolve().parents[1] / "examples" / "task.json"
        result = evaluate(json.loads(file.read_text()))
        self.assertEqual(result["values"], {"early": "1", "late": "2/3"})
        self.assertEqual(result["last_full_reveal_tick"], 0)
        self.assertEqual(result["observed_pass_runs"], [(10, 20), (40, 40)])
        self.assertEqual(result["first_exclusions"], {"near": None, "far": 2})


def optional_sdk():
    return find_spec("google") and find_spec("google.genai")


@unittest.skipUnless(optional_sdk(), "optional google-genai")
class AdapterTests(unittest.IsolatedAsyncioTestCase):
    def session(self, side):
        async def receive():
            yield Data(tool_call=None)
            call = Data(name=gemini.NAME, args={"side": side}, id="test")
            yield Data(tool_call=Data(function_calls=[call]))

        return Data(
            receive=receive, send_client_content=AsyncMock(), send_tool_response=AsyncMock()
        )

    async def test_edit(self):
        cfg = gemini.config()
        self.assertEqual(cfg.tools[0].function_declarations[0].behavior.value, "BLOCKING")
        session = self.session("LEFT")
        edit = await gemini.request(session, "RIGHT")
        self.assertEqual(edit.direction, "LEFT")
        session.send_tool_response.assert_not_called()
        await gemini.receipt(session, edit, True, False)
        item = session.send_tool_response.await_args.kwargs["function_responses"][0]
        self.assertEqual(item.response, {"applied": True, "completed": False})

    async def test_reject(self):
        with self.assertRaises(ValueError):
            await gemini.request(self.session("UNKNOWN"), "LEFT")
