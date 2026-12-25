import atexit
import math
import os
import shutil
import struct
import tempfile
import wave
import zlib
from pathlib import Path

import pytest
from langchain_tests.integration_tests import ToolsIntegrationTests

from langchain_fileverity import (
    FileverityCheckGrammar,
    FileverityCheckPlagiarism,
    FileverityDetectAIImage,
    FileverityDetectAIText,
    FileverityDetectAIVoice,
    FileverityVerifyDocument,
    FileverityVerifyImage,
)

pytestmark = pytest.mark.skipif(not os.environ.get("FILEVERITY_API_KEY", "").startswith("fv_test_"), reason="needs a Fileverity test key in FILEVERITY_API_KEY")

ESSAY = (
    "Our city library moved its evening hours last spring, and the change has been more interesting than anyone expected. "
    "Students who used to arrive after football practice now find the doors closed, while retirees who prefer quiet mornings "
    "have taken over the reading room. The staff kept a simple tally of visitors for six months. Weekday mornings grew by about "
    "a third, but late afternoons lost nearly half of their regulars. Several parents wrote to the council asking for at least "
    "two late nights a week, and the librarians support the idea if funding allows another part-time position. A public meeting "
    "is planned for next month, where residents can compare both schedules and suggest a compromise that serves everyone."
)
DOCUMENT = "https://fileverity.com/samples/document-review/signed-original.pdf"
FOLDER = Path(tempfile.mkdtemp(prefix="langchain-fileverity-"))
atexit.register(shutil.rmtree, FOLDER, True)


def png(path: Path, size: int = 256) -> str:
    rows = b"".join(b"\x00" + bytes((x * 7 + y * 3) % 256 for x in range(size) for _ in range(3)) for y in range(size))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    return str(path)


def wav(path: Path, seconds: int = 4, rate: int = 16000) -> str:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / rate))) for i in range(seconds * rate)))
    return str(path)


IMAGE = png(FOLDER / "pattern.png")
AUDIO = wav(FOLDER / "tone.wav")


class TestDetectAIText(ToolsIntegrationTests):
    tool_constructor = FileverityDetectAIText
    tool_invoke_params_example = {"text": ESSAY}


class TestCheckGrammar(ToolsIntegrationTests):
    tool_constructor = FileverityCheckGrammar
    tool_invoke_params_example = {"text": ESSAY, "language": "en"}


class TestCheckPlagiarism(ToolsIntegrationTests):
    tool_constructor = FileverityCheckPlagiarism
    tool_invoke_params_example = {"text": ESSAY, "language": "en"}


class TestDetectAIImage(ToolsIntegrationTests):
    tool_constructor = FileverityDetectAIImage
    tool_invoke_params_example = {"file": IMAGE}


class TestVerifyImage(ToolsIntegrationTests):
    tool_constructor = FileverityVerifyImage
    tool_invoke_params_example = {"file": IMAGE}


class TestVerifyDocument(ToolsIntegrationTests):
    tool_constructor = FileverityVerifyDocument
    tool_invoke_params_example = {"file": DOCUMENT}


class TestDetectAIVoice(ToolsIntegrationTests):
    tool_constructor = FileverityDetectAIVoice
    tool_invoke_params_example = {"file": AUDIO}
