from urllib.error import HTTPError
from io import BytesIO

import pytest

from streamlit_app_v2 import api_client


class FakeResponse:
    def __init__(self, payload: dict):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self) -> bytes:
        import json

        return json.dumps(self.payload).encode("utf-8")


def test_health_uses_internal_nginx_api_route(monkeypatch):
    calls = []

    def fake_urlopen(request, timeout):
        calls.append((request, timeout))
        return FakeResponse({"status": "ok"})

    monkeypatch.setattr(api_client, "urlopen", fake_urlopen)

    assert api_client.get_health() == {"status": "ok"}
    assert calls[0][0].full_url == "http://nginx:8081/health"
    assert calls[0][1] == api_client.HEALTH_TIMEOUT_SECONDS


def test_predict_sends_multipart_file(monkeypatch):
    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request)
        return FakeResponse({"prediction": "COVID"})

    monkeypatch.setattr(api_client, "urlopen", fake_urlopen)

    result = api_client.predict_image(b"image-bytes", "x ray.png", "image/png")

    assert result["prediction"] == "COVID"
    assert calls[0].full_url == "http://nginx:8081/predict"
    assert calls[0].get_method() == "POST"
    assert calls[0].headers["Content-type"].startswith("multipart/form-data; boundary=")
    assert b'name="file"; filename="x_ray.png"' in calls[0].data
    assert calls[0].data.endswith(b"image-bytes\r\n--" + calls[0].headers["Content-type"].split("boundary=")[1].encode() + b"--\r\n")
    assert b'name="model_name"' not in calls[0].data


def test_predict_turns_rate_limit_into_api_error(monkeypatch):
    def fake_urlopen(_request, timeout):
        raise HTTPError("http://nginx:8081/predict", 429, "Too Many Requests", {}, BytesIO(b"rate limited"))

    monkeypatch.setattr(api_client, "urlopen", fake_urlopen)

    with pytest.raises(api_client.ApiError) as error:
        api_client.predict_image(b"image-bytes", "x.png", "image/png")

    assert error.value.status_code == 429
    assert "HTTP 429" in str(error.value)


def test_predict_rejects_empty_image():
    with pytest.raises(ValueError, match="empty"):
        api_client.predict_image(b"", "x.png", "image/png")