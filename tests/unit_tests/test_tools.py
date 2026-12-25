import json
from typing import Any, Callable, Dict

import httpx
from fileverity import Fileverity
from langchain_core.messages import ToolMessage
from langchain_tests.unit_tests import ToolsUnitTests

from langchain_fileverity import (
    FileverityCheckGrammar,
    FileverityCheckPlagiarism,
    FileverityDetectAIImage,
    FileverityDetectAIText,
    FileverityDetectAIVoice,
    FileverityToolkit,
    FileverityVerifyDocument,
    FileverityVerifyImage,
)

ESSAY = " ".join(["Remote work changed how teams plan their weeks, share decisions and measure progress."] * 12)
FILE_ID = "file_8Hk2pQ4vN9sL1xR7cW3mY6zB"


class Standard(ToolsUnitTests):
    tool_constructor_params = {"api_key": "fv_test_unit"}
    init_from_env_params = ({"FILEVERITY_API_KEY": "fv_test_env"}, {}, {"api_key": "fv_test_env"})


class TestDetectAIText(Standard):
    tool_constructor = FileverityDetectAIText
    tool_invoke_params_example = {"text": ESSAY}


class TestCheckGrammar(Standard):
    tool_constructor = FileverityCheckGrammar
    tool_invoke_params_example = {"text": ESSAY, "language": "en"}


class TestCheckPlagiarism(Standard):
    tool_constructor = FileverityCheckPlagiarism
    tool_invoke_params_example = {"text": ESSAY}


class TestDetectAIImage(Standard):
    tool_constructor = FileverityDetectAIImage
    tool_invoke_params_example = {"file": "https://example.com/photo.jpg"}


class TestVerifyImage(Standard):
    tool_constructor = FileverityVerifyImage
    tool_invoke_params_example = {"file": FILE_ID}


class TestVerifyDocument(Standard):
    tool_constructor = FileverityVerifyDocument
    tool_invoke_params_example = {"file": "statement.pdf", "locale": "en"}


class TestDetectAIVoice(Standard):
    tool_constructor = FileverityDetectAIVoice
    tool_invoke_params_example = {"file": "voice-message.mp3"}


def mocked(tool: Any, handler: Callable[[httpx.Request], httpx.Response]) -> Any:
    tool._client = Fileverity("fv_test_unit", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return tool


def call(tool: Any, args: Dict[str, Any]) -> ToolMessage:
    return tool.invoke({"name": tool.name, "args": args, "id": "call_1", "type": "tool_call"})


def test_text_detection_returns_excerpts_and_keeps_the_raw_result() -> None:
    sent: Dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "txt_1", "object": "text_detection", "livemode": False, "verdict": "mixed", "score": 0.93, "ai_fraction": 0.4,
            "language": "en", "segments": [{"start": 0, "end": 11, "score": 0.93, "level": "strong"}],
            "passages": [{"start": 0, "end": 11, "score": 0.93}], "usage": {"credits": 1},
        })

    message = call(mocked(FileverityDetectAIText(api_key="fv_test_unit"), handler), {"text": ESSAY, "language": "en"})
    content = json.loads(message.content)
    assert sent == {"text": ESSAY, "language": "en"}
    assert content["verdict"] == "mixed" and content["ai_fraction"] == 0.4
    assert content["segments"][0]["excerpt"] == ESSAY[:11]
    assert "passages" not in content and "usage" not in content
    assert message.artifact["passages"]


def test_api_errors_reach_the_model_as_tool_output() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, json={"error": {"type": "invalid_request_error", "code": "insufficient_balance", "message": "Not enough credits."}})

    message = call(mocked(FileverityCheckGrammar(api_key="fv_test_unit"), handler), {"text": ESSAY})
    assert message.status == "error"
    assert message.content == "Fileverity error insufficient_balance: Not enough credits."


def test_document_verification_returns_the_report_summary() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/analyses"
        assert json.loads(request.content) == {"model": "veread-1", "file": FILE_ID, "options": {"locale": "fr"}}
        return httpx.Response(200, json={
            "id": "ana_1", "status": "succeeded", "report_id": "FV-AAAA-BBBB-CCCC", "report_url": "https://fileverity.com/verify/FV-AAAA-BBBB-CCCC",
            "summary": {"kind": "document", "level": "L4", "action": "reject", "findings": ["font_mismatch"]}, "error": None,
            "result": {"findings": [{"id": "font_mismatch", "strength": "strong", "pages": [1]}], "digest": "x"},
        })

    message = call(mocked(FileverityVerifyDocument(api_key="fv_test_unit"), handler), {"file": FILE_ID, "locale": "fr"})
    content = json.loads(message.content)
    assert content["summary"]["level"] == "L4"
    assert content["report_url"].endswith("FV-AAAA-BBBB-CCCC")
    assert content["findings"][0]["id"] == "font_mismatch"
    assert "digest" not in content


def test_text_detection_needs_text_or_file() -> None:
    message = call(FileverityDetectAIText(api_key="fv_test_unit"), {})
    assert message.status == "error"
    assert "text or file" in message.content


def test_toolkit_returns_every_tool_with_the_shared_key() -> None:
    tools = FileverityToolkit(api_key="fv_test_toolkit").get_tools()
    assert len(tools) == 7
    assert len({tool.name for tool in tools}) == 7
    assert all(tool.api_key.get_secret_value() == "fv_test_toolkit" for tool in tools)
