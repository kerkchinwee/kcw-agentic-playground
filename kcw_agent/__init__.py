from dotenv import load_dotenv

load_dotenv()

from . import _tracing  # noqa: F401  (import triggers tracer-provider setup)
from ._models import ModelResponse, ToolCall, ToolSpec, invoke, stream
from ._orchestrator import JudgeResult, OrchestratorConfig, OrchestratorResponse
from ._orchestrator import run as run_orchestrated

__version__ = "0.1.0"

__all__ = [
    "ModelResponse",
    "ToolCall",
    "ToolSpec",
    "invoke",
    "stream",
    "run_orchestrated",
    "OrchestratorConfig",
    "OrchestratorResponse",
    "JudgeResult",
]
