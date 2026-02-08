"""
Unified LLM interface: local GGUF (dev) or remote API (prod).

Set LLM_MODE=local (default) to use llama-cpp-python with GGUF files.
Set LLM_MODE=remote to call an OpenAI-compatible API (Distil Labs hosted, OpenRouter, Groq, etc).

Environment variables:
    LLM_MODE        - "local" or "remote" (default: local)
    LLM_API_URL     - API base URL for remote mode (e.g. https://api.distillabs.ai/v1)
    LLM_API_KEY     - API key for remote mode
    LLM_MODEL_NAME  - Model name for remote mode (e.g. "distil-labs-slm")
"""

import os
import json
import requests

# Optional: only import llama_cpp in local mode to keep deployed image slim
_llama_cpp = None
_local_model = None
_mode = None


def _get_mode():
    return os.getenv("LLM_MODE", "local")


def init_llm(model_paths: list[tuple[str, str]] | None = None):
    """
    Initialize the LLM backend.
    For local mode, pass a list of (path, name) tuples to try in order.
    For remote mode, no model loading needed.
    """
    global _local_model, _llama_cpp, _mode
    _mode = _get_mode()

    if _mode == "remote":
        print(f"LLM mode: remote ({os.getenv('LLM_API_URL', 'not set')})")
        return

    # Local mode: load GGUF via llama-cpp-python
    from llama_cpp import Llama
    _llama_cpp = Llama

    if model_paths is None:
        model_paths = []

    for path, name in model_paths:
        if os.path.exists(path):
            print(f"Loading {name} LLM from {path}...")
            _local_model = Llama(model_path=path, n_ctx=4096, n_batch=512, verbose=False)
            print(f"{name} LLM loaded.")
            return

    print("WARNING: No LLM model found. LLM features disabled.")


def get_llm_response(system_prompt: str, user_prompt: str, max_tokens: int = 512) -> str:
    """Generate a chat completion using either local or remote LLM."""
    mode = _mode or _get_mode()

    if mode == "remote":
        return _remote_completion(system_prompt, user_prompt, max_tokens)
    return _local_completion(system_prompt, user_prompt, max_tokens)


def _local_completion(system_prompt: str, user_prompt: str, max_tokens: int) -> str:
    if _local_model is None:
        return "No local LLM loaded. Set LLM_MODE=remote or place GGUF files in models/."
    response = _local_model.create_chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.3,
    )
    return response["choices"][0]["message"]["content"]


def _remote_completion(system_prompt: str, user_prompt: str, max_tokens: int) -> str:
    api_url = os.getenv("LLM_API_URL")
    api_key = os.getenv("LLM_API_KEY", "")
    model_name = os.getenv("LLM_MODEL_NAME", "distil-labs-slm")

    if not api_url:
        return "LLM_API_URL not set. Configure a remote LLM endpoint."

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.3,
    }

    try:
        r = requests.post(
            f"{api_url.rstrip('/')}/chat/completions",
            headers=headers,
            json=payload,
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Remote LLM error: {e}"


def is_available() -> bool:
    """Check if LLM is ready (local model loaded or remote configured)."""
    mode = _mode or _get_mode()
    if mode == "remote":
        return bool(os.getenv("LLM_API_URL"))
    return _local_model is not None


def get_model_name() -> str:
    mode = _mode or _get_mode()
    if mode == "remote":
        return os.getenv("LLM_MODEL_NAME", "remote")
    if _local_model is not None:
        return "distil-labs-local"
    return "none"


def stream_llm_response(system_prompt: str, user_prompt: str, max_tokens: int = 512):
    """
    Stream LLM tokens as they're generated.
    Yields individual tokens (str) for local mode or chunks for remote mode.
    """
    mode = _mode or _get_mode()

    if mode == "remote":
        yield from _remote_streaming(system_prompt, user_prompt, max_tokens)
    else:
        yield from _local_streaming(system_prompt, user_prompt, max_tokens)


def _local_streaming(system_prompt: str, user_prompt: str, max_tokens: int):
    """Stream tokens from local GGUF model."""
    if _local_model is None:
        yield "No local LLM loaded."
        return

    # Stop sequences to prevent instruction tags and repetition
    stop_sequences = ["[/INST]", "</s>", "<|im_end|>", "\n\nQuestion:", "\n\nContext:"]

    response_stream = _local_model.create_chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.3,
        stream=True,
        stop=stop_sequences,
    )

    accumulated = ""
    for chunk in response_stream:
        if "choices" in chunk and len(chunk["choices"]) > 0:
            delta = chunk["choices"][0].get("delta", {})
            if "content" in delta:
                content = delta["content"]
                # Filter out instruction tokens
                if "[/INST]" not in content and "</s>" not in content:
                    accumulated += content
                    # Check if we're hitting repetition (same text appears twice)
                    if len(accumulated) > 100:
                        half = len(accumulated) // 2
                        first_half = accumulated[:half]
                        second_half = accumulated[half:]
                        # If second half starts with significant overlap from first half, stop
                        if len(second_half) > 20 and first_half[-20:] in second_half[:40]:
                            break
                    yield content


def _remote_streaming(system_prompt: str, user_prompt: str, max_tokens: int):
    """Stream tokens from remote API."""
    api_url = os.getenv("LLM_API_URL")
    api_key = os.getenv("LLM_API_KEY", "")
    model_name = os.getenv("LLM_MODEL_NAME", "distil-labs-slm")

    if not api_url:
        yield "LLM_API_URL not set."
        return

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.3,
        "stream": True,
    }

    try:
        r = requests.post(
            f"{api_url.rstrip('/')}/chat/completions",
            headers=headers,
            json=payload,
            stream=True,
            timeout=60,
        )
        r.raise_for_status()

        for line in r.iter_lines():
            if line:
                line = line.decode("utf-8")
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        if "choices" in data and len(data["choices"]) > 0:
                            delta = data["choices"][0].get("delta", {})
                            if "content" in delta:
                                yield delta["content"]
                    except json.JSONDecodeError:
                        continue
    except Exception as e:
        yield f"Streaming error: {e}"
