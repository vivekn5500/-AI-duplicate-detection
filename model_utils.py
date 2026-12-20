"""Safe SentenceTransformer model loading with cached offline recovery."""

import inspect
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


class ModelLoadError(RuntimeError):
    """Raised with a user-safe message when the semantic model cannot load."""


def _supports_local_files_only(model_cls):
    """Return True if model_cls accepts a local_files_only keyword argument."""
    try:
        signature = inspect.signature(model_cls)
    except (TypeError, ValueError):
        return False

    return "local_files_only" in signature.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in signature.parameters.values()
    )


def _format_unavailable_model_message(model_name, local_exc):
    """Classify local-cache failure into a concise, actionable user message."""
    detail = str(local_exc).lower()
    corrupt_markers = (
        "corrupt",
        "safetensors",
        "unpickling",
        "invalid",
        "unexpected",
        "truncated",
        "json",
        "config",
    )
    if isinstance(local_exc, ValueError) or any(marker in detail for marker in corrupt_markers):
        return (
            f"Could not download the semantic model ('{model_name}'), and the local "
            "cached model appears unavailable or corrupted. Please restore internet "
            "connectivity or repair the local model cache and try again."
        )

    return (
        f"Could not download the semantic model ('{model_name}') and no valid cached "
        "model was found locally. Please check your internet connection for initial "
        "download or ensure a valid cached model is available."
    )


def load_sentence_transformer(
    model_name=DEFAULT_MODEL_NAME,
    model_cls=None,
):
    """Load SentenceTransformer online first, falling back to local cache if needed.

    Raises ModelLoadError with an actionable message for OSError, RuntimeError,
    ValueError, or MemoryError instead of letting raw tracebacks crash startup.
    """
    if model_cls is None:
        model_cls = SentenceTransformer

    try:
        return model_cls(model_name)
    except MemoryError as exc:
        raise ModelLoadError(
            f"Insufficient memory to load the semantic model ('{model_name}'). "
            "Please close other applications and try again."
        ) from exc
    except (OSError, RuntimeError, ValueError) as online_exc:
        if not _supports_local_files_only(model_cls):
            raise ModelLoadError(
                f"Could not load the semantic model ('{model_name}'). Please check your "
                "internet connection or local model cache and try again."
            ) from online_exc

        try:
            return model_cls(model_name, local_files_only=True)
        except MemoryError as mem_exc:
            raise ModelLoadError(
                f"Insufficient memory to load the cached semantic model ('{model_name}'). "
                "Please close other applications and try again."
            ) from mem_exc
        except (OSError, RuntimeError, ValueError) as local_exc:
            raise ModelLoadError(
                _format_unavailable_model_message(model_name, local_exc)
            ) from local_exc
