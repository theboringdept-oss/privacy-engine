"""Privacy Engine: fail-closed PII filtering, safe LLM restoration, and disclosure budgets."""

from .async_api import AsyncLLMGuard, AsyncPrivacyEngine
from .detectors import (
    CallableDetector,
    Detector,
    GlinerDetector,
    HuggingFaceTokenDetector,
    ModelInfo,
    ModelUnavailable,
    NativeOnnxDetector,
    NativeTransformerDetector,
    PresidioDetector,
    Registration,
    load_native_detector,
)
from .engine import PrivacyEngine
from .hub import MODEL_ALIASES, MODEL_REGISTRY, ModelSpec, download_model, resolve_model, resolve_model_name
from .llm import LLMGuard, ProtectedMessages, StreamRestorer
from .middleware import PrivacyASGIMiddleware
from .normalize import NormalizedView, normalize
from .policy import Policy
from .session import Protected, Receipt, Session
from .taxonomy import CATEGORIES
from .types import (
    Action,
    Audit,
    Entity,
    Finding,
    InvalidPolicy,
    ProtectionError,
    Recogniser,
    ReleaseCheck,
    RestoreCheck,
    RetentionCheck,
    Source,
)

__version__ = "0.3.0a1"
__all__ = [
    "__version__",
    "PrivacyEngine",
    "AsyncPrivacyEngine",
    "LLMGuard",
    "AsyncLLMGuard",
    "ProtectedMessages",
    "StreamRestorer",
    "PrivacyASGIMiddleware",
    "MODEL_ALIASES",
    "MODEL_REGISTRY",
    "ModelSpec",
    "resolve_model",
    "resolve_model_name",
    "download_model",
    "Policy",
    "Protected",
    "Session",
    "Receipt",
    "NormalizedView",
    "normalize",
    "Registration",
    "ModelUnavailable",
    "ModelInfo",
    "NativeOnnxDetector",
    "NativeTransformerDetector",
    "load_native_detector",
    "Detector",
    "CallableDetector",
    "HuggingFaceTokenDetector",
    "GlinerDetector",
    "PresidioDetector",
    "Action",
    "Audit",
    "Entity",
    "Finding",
    "InvalidPolicy",
    "ProtectionError",
    "Recogniser",
    "Source",
    "RestoreCheck",
    "RetentionCheck",
    "ReleaseCheck",
    "CATEGORIES",
]
