import json
import os
import urllib.error
import urllib.request

OPENAI_CLIENT_SECRETS_URL = "https://api.openai.com/v1/realtime/client_secrets"
OPENAI_REALTIME_CALLS_URL = "https://api.openai.com/v1/realtime/calls"


class VoiceConfigurationError(RuntimeError):
    """Missing or invalid Realtime configuration."""


class RealtimeAPIError(RuntimeError):
    """OpenAI Realtime REST call failed."""


def require_api_key() -> str:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise VoiceConfigurationError("OPENAI_API_KEY is not configured.")
    return key


def create_ephemeral_client_secret(
    session: dict,
    *,
    safety_identifier: str = "",
    expires_seconds: int = 600,
) -> dict:
    """Mint a short-lived Realtime client secret. Never return the permanent API key."""
    api_key = require_api_key()
    payload = {
        "expires_after": {"anchor": "created_at", "seconds": expires_seconds},
        "session": session,
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if safety_identifier:
        headers["OpenAI-Safety-Identifier"] = safety_identifier[:128]
    request = urllib.request.Request(
        OPENAI_CLIENT_SECRETS_URL,
        data=body,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RealtimeAPIError(
            f"OpenAI Realtime client_secrets failed ({exc.code}): {detail}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RealtimeAPIError("Could not reach the OpenAI Realtime API.") from exc
