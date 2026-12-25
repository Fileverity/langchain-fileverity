from importlib.metadata import PackageNotFoundError, version

from langchain_fileverity.tools import (
    FileverityBaseTool,
    FileverityCheckGrammar,
    FileverityCheckPlagiarism,
    FileverityDetectAIImage,
    FileverityDetectAIText,
    FileverityDetectAIVoice,
    FileverityToolkit,
    FileverityVerifyDocument,
    FileverityVerifyImage,
)

try:
    __version__ = version(__package__ or __name__)
except PackageNotFoundError:
    __version__ = ""

__all__ = [
    "FileverityBaseTool",
    "FileverityCheckGrammar",
    "FileverityCheckPlagiarism",
    "FileverityDetectAIImage",
    "FileverityDetectAIText",
    "FileverityDetectAIVoice",
    "FileverityToolkit",
    "FileverityVerifyDocument",
    "FileverityVerifyImage",
    "__version__",
]
