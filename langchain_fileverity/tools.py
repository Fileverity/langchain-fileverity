from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Type, Union

from fileverity import Fileverity, FileverityError
from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool, BaseToolkit, ToolException
from langchain_core.utils import secret_from_env
from pydantic import BaseModel, Field, PrivateAttr, SecretStr, model_validator

TextLanguage = Literal["en", "fr", "de", "es", "zh", "vi", "ar"]
CheckLanguage = Literal["en", "es", "fr", "ar"]
META = ("object", "created", "livemode", "usage", "model", "version")
FILE_HELP = "Local file path, public https link to the file, or a Fileverity file ID (file_...)."
EXCERPT = 400


class TextInput(BaseModel):
    text: Optional[str] = Field(default=None, description="The writing to check, unchanged. At least 100 words. Leave out when sending file.")
    file: Optional[str] = Field(default=None, description=f"A PDF, DOCX, DOC, RTF, ODT, PPTX or TXT document instead of text. {FILE_HELP}")
    language: Optional[TextLanguage] = Field(default=None, description="ISO 639-1 code of the text. Leave out to detect it automatically.")


class CheckInput(BaseModel):
    text: str = Field(description="The text to check. At least 100 words.")
    language: Optional[CheckLanguage] = Field(default=None, description="ISO 639-1 code of the text. Leave out to detect it automatically.")


class FileInput(BaseModel):
    file: str = Field(description=FILE_HELP)


class DocumentInput(BaseModel):
    file: str = Field(description=FILE_HELP)
    password: Optional[str] = Field(default=None, description="Password of the document, when it is encrypted.")
    locale: Optional[TextLanguage] = Field(default=None, description="Language of the findings in the report. Defaults to en.")


def _strip(result: Dict[str, Any], *drop: str) -> Dict[str, Any]:
    return {key: value for key, value in result.items() if key not in META and key not in drop}


def _excerpt(source: Optional[str], start: int, end: int) -> Optional[str]:
    return source[start:end][:EXCERPT] if source else None


def _report(analysis: Dict[str, Any], *keep: str) -> Dict[str, Any]:
    result = analysis.get("result") or {}
    content = {key: analysis.get(key) for key in ("id", "status", "report_id", "report_url", "summary", "error")}
    content.update({key: result[key] for key in keep if key in result})
    return content


class FileverityBaseTool(BaseTool):
    api_key: SecretStr = Field(
        default_factory=secret_from_env(
            "FILEVERITY_API_KEY",
            error_message="Set FILEVERITY_API_KEY or pass api_key. Create a key at https://fileverity.com/console/keys",
        )
    )
    base_url: Optional[str] = None
    timeout: float = 180.0
    max_retries: int = 2
    handle_tool_error: Union[bool, str, Callable[[ToolException], str], None] = True
    response_format: Literal["content_and_artifact"] = "content_and_artifact"
    _client: Fileverity = PrivateAttr()

    @model_validator(mode="after")
    def _connect(self) -> "FileverityBaseTool":
        self._client = Fileverity(self.api_key.get_secret_value(), base_url=self.base_url, timeout=self.timeout, max_retries=self.max_retries)
        return self

    def _call(self, request: Any, shape: Any) -> Tuple[str, Dict[str, Any]]:
        try:
            result = request()
        except FileverityError as error:
            raise ToolException(f"Fileverity error {error.code}: {error.message}") from error
        except (ValueError, OSError) as error:
            raise ToolException(str(error)) from error
        return json.dumps(shape(result), ensure_ascii=False), result


class FileverityDetectAIText(FileverityBaseTool):
    """Detects AI-written passages in text or in a document file with Fileverity.

    Setup:
        Install `langchain-fileverity` and set `FILEVERITY_API_KEY`.

    Instantiate:
        tool = FileverityDetectAIText()

    Invoke:
        tool.invoke({"text": essay})
    """

    name: str = "fileverity_detect_ai_text"
    description: str = (
        "Use this to check whether an essay, article, draft or document contains AI-written passages and how much of it is flagged. "
        "Send text, or file for a PDF or Word document. Returns verdict (ai, mixed or human), ai_fraction (share of the text inside "
        "AI-written segments), score (the most AI-like passage, not a probability that AI wrote the document) and the flagged segments "
        "with excerpts. Needs at least 100 words. Results are estimates, never proof of authorship."
    )
    args_schema: Type[BaseModel] = TextInput

    def _run(self, text: Optional[str] = None, file: Optional[str] = None, language: Optional[str] = None, run_manager: Optional[CallbackManagerForToolRun] = None) -> Tuple[str, Dict[str, Any]]:
        def shape(result: Dict[str, Any]) -> Dict[str, Any]:
            source = text if text is not None else result.get("text")
            segments = [{**segment, "excerpt": _excerpt(source, segment["start"], segment["end"])} for segment in result.get("segments", [])]
            return {**_strip(result, "passages", "text", "segments"), "segments": segments}

        return self._call(lambda: self._client.text.detect(text, file=file, language=language), shape)


class FileverityCheckGrammar(FileverityBaseTool):
    """Checks spelling, grammar and punctuation with Fileverity."""

    name: str = "fileverity_check_grammar"
    description: str = (
        "Use this to proofread English, Spanish, French or Arabic text. Returns suggested corrections with offsets, the original "
        "and replacement text, a category (spelling, grammar, punctuation, word or style) and a short explanation."
    )
    args_schema: Type[BaseModel] = CheckInput

    def _run(self, text: str, language: Optional[str] = None, run_manager: Optional[CallbackManagerForToolRun] = None) -> Tuple[str, Dict[str, Any]]:
        return self._call(lambda: self._client.text.grammar(text, language=language), lambda result: _strip(result))


class FileverityCheckPlagiarism(FileverityBaseTool):
    """Compares text with public web pages with Fileverity."""

    name: str = "fileverity_check_plagiarism"
    description: str = (
        "Use this to find passages of an English, Spanish, French or Arabic text that match public web pages. Returns similarity "
        "(matched words divided by scored words, a share of matching text and not a verdict), the matching sources and the "
        "matching passages."
    )
    args_schema: Type[BaseModel] = CheckInput

    def _run(self, text: str, language: Optional[str] = None, run_manager: Optional[CallbackManagerForToolRun] = None) -> Tuple[str, Dict[str, Any]]:
        return self._call(lambda: self._client.text.plagiarism(text, language=language), lambda result: _strip(result, "queries", "pages"))


class FileverityDetectAIImage(FileverityBaseTool):
    """Detects AI-generated images with Fileverity."""

    name: str = "fileverity_detect_ai_image"
    description: str = (
        "Use this for a quick answer on whether a picture was generated by an AI image model, in whole or in part. Examines the "
        "pixels, Content Credentials, watermarks and AI labels. Returns a verdict, the likelihood, the declared generator when "
        "there is one and what limits the result. Accepts JPEG, PNG or WebP. It does not look for other edits; use "
        "fileverity_verify_image for that."
    )
    args_schema: Type[BaseModel] = FileInput

    def _run(self, file: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> Tuple[str, Dict[str, Any]]:
        return self._call(lambda: self._client.images.detect(file), lambda result: _strip(result, "regions"))


class FileverityVerifyImage(FileverityBaseTool):
    """Runs a full Fileverity image verification and returns a verifiable report."""

    name: str = "fileverity_verify_image"
    description: str = (
        "Use this when a photo or screenshot will be relied on as evidence, such as an insurance claim, an ID photo, a receipt or "
        "a news image. Checks AI generation, local edits such as pasted, cloned or regenerated areas, compression history, "
        "Content Credentials and metadata. Returns a risk level from L0 to L5 with a recommended action and a link to a "
        "timestamped report that anyone can verify. Usually takes 20 to 60 seconds."
    )
    args_schema: Type[BaseModel] = FileInput

    def _run(self, file: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> Tuple[str, Dict[str, Any]]:
        return self._call(lambda: self._client.images.verify(file), lambda analysis: _report(analysis, "questions", "score", "confidence"))


class FileverityVerifyDocument(FileverityBaseTool):
    """Checks a document for tampering and forgery with Fileverity."""

    name: str = "fileverity_verify_document"
    description: str = (
        "Use this to check a PDF or office document for tampering or forgery, such as an altered bank statement, payslip, invoice, "
        "diploma or resume. Returns a risk level from L0 to L5 with a recommended action, the findings behind it and a link to a "
        "timestamped report that anyone can verify. For AI writing in an essay use fileverity_detect_ai_text."
    )
    args_schema: Type[BaseModel] = DocumentInput

    def _run(self, file: str, password: Optional[str] = None, locale: Optional[str] = None, run_manager: Optional[CallbackManagerForToolRun] = None) -> Tuple[str, Dict[str, Any]]:
        return self._call(lambda: self._client.documents.verify(file, password=password, locale=locale), lambda analysis: _report(analysis, "findings"))


class FileverityDetectAIVoice(FileverityBaseTool):
    """Detects AI-generated or cloned speech with Fileverity."""

    name: str = "fileverity_detect_ai_voice"
    description: str = (
        "Use this to check whether the speech in a recording was generated or cloned by AI: a voice message, a call recording or "
        "a clip from a video. Returns a verdict, the likelihood, evidence carried by the file and what limits the result. Accepts "
        "MP3, WAV, M4A, AAC, OGG, FLAC, WebM, AMR, MP4 or MOV. It does not identify the speaker or transcribe the recording."
    )
    args_schema: Type[BaseModel] = FileInput

    def _run(self, file: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> Tuple[str, Dict[str, Any]]:
        return self._call(lambda: self._client.audio.detect(file), lambda result: _strip(result, "timeline", "speech"))


TOOLS: Tuple[Type[FileverityBaseTool], ...] = (
    FileverityDetectAIText,
    FileverityCheckGrammar,
    FileverityCheckPlagiarism,
    FileverityDetectAIImage,
    FileverityVerifyImage,
    FileverityVerifyDocument,
    FileverityDetectAIVoice,
)


class FileverityToolkit(BaseToolkit):
    """All Fileverity tools, sharing one API key.

    Instantiate:
        toolkit = FileverityToolkit()
        tools = toolkit.get_tools()
    """

    api_key: SecretStr = Field(
        default_factory=secret_from_env(
            "FILEVERITY_API_KEY",
            error_message="Set FILEVERITY_API_KEY or pass api_key. Create a key at https://fileverity.com/console/keys",
        )
    )
    base_url: Optional[str] = None
    timeout: float = 180.0

    def get_tools(self) -> List[BaseTool]:
        return [tool(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout) for tool in TOOLS]
