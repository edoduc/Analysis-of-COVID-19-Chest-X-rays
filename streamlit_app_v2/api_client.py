from __future__ import annotations

import json
import os
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4


API_BASE_URL = os.getenv("XRAY_API_BASE_URL", "http://nginx:8081").rstrip("/")
API_TIMEOUT_SECONDS = float(os.getenv("XRAY_API_TIMEOUT_SECONDS", "120"))
HEALTH_TIMEOUT_SECONDS = 3.0


class ApiError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _request(path: str, *, data: bytes | None = None, headers: dict[str, str] | None = None,
             timeout: float = API_TIMEOUT_SECONDS) -> dict:
    method = "POST" if data is not None else "GET"
    request = Request(
        f"{API_BASE_URL}/{path.lstrip('/')}",
        data=data,
        headers=headers or {},
        method=method,
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        try:
            payload = json.loads(error.read().decode("utf-8"))
            detail = payload.get("detail")
            if isinstance(detail, list):
                detail = "; ".join(str(item.get("msg", item)) for item in detail)
        except (UnicodeDecodeError, json.JSONDecodeError):
            detail = None
        raise ApiError(detail or f"API request failed with HTTP {error.code}.", error.code) from error
    except (TimeoutError, URLError) as error:
        reason = getattr(error, "reason", error)
        raise ApiError(f"Could not reach the inference API: {reason}") from error


def get_health() -> dict:
    return _request("health", timeout=HEALTH_TIMEOUT_SECONDS)


def predict_image(
    image_bytes: bytes, filename: str, content_type: str
) -> dict:
    if not image_bytes:
        raise ValueError("The uploaded image is empty.")

    boundary = f"----XRayBoundary{uuid4().hex}"
    safe_filename = re.sub(r"[^A-Za-z0-9._-]", "_", filename.replace("\\", "/").rsplit("/", 1)[-1])
    body = b"".join(
        [
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="file"; filename="{safe_filename}"\r\n'.encode(),
            f"Content-Type: {content_type or 'application/octet-stream'}\r\n\r\n".encode(),
            image_bytes,
            f"\r\n--{boundary}--\r\n".encode(),
        ]
    )
    return _request(
        "predict",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )