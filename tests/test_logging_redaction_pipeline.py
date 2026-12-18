import io
import logging

from ai_marketplace_monitor.logging_redaction import SecretRedactionFilter, register_config_secrets
from ai_marketplace_monitor.webui.log_handler import LogBroadcastHandler


def test_all_handlers_redact_named_secrets_and_exception(monkeypatch):
    password = "example-secret-password-924"
    api_key = "sk-proj-test-credential-92837465"
    token = "example-token-92837465"
    monkeypatch.setenv("OPENAI_API_KEY", api_key)
    register_config_secrets({"marketplace": {"facebook": {"password": password}}, "notification": {"bot_token": token}})
    stream = io.StringIO()
    console = logging.StreamHandler(stream)
    web = LogBroadcastHandler()
    for handler in (console, web):
        handler.addFilter(SecretRedactionFilter())
    logger = logging.getLogger("redaction-test-pipeline")
    logger.handlers = [console, web]
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    try:
        raise ValueError(f"provider rejected {password} and {api_key}")
    except ValueError:
        logger.exception("Running config password=%r; Authorization: Bearer %s; token=%s", password, api_key, token, extra={"aimm": {"kind": "test", "api_key": api_key, "nested": {"message": token}}})
    text = stream.getvalue()
    web_text = str(web.snapshot())
    for secret in (password, api_key, token):
        assert secret not in text
        assert secret not in web_text
    assert "<REDACTED>" in text
    assert web.snapshot()[0]["extra"]["kind"] == "test"
    assert web.snapshot()[0]["extra"]["api_key"] == "<REDACTED>"


def test_benign_log_messages_remain_useful():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(SecretRedactionFilter())
    logger = logging.getLogger("redaction-ordinary-test")
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.info("Scubapro regulator rated %s stars", 4)
    assert "Scubapro regulator rated 4 stars" in stream.getvalue()
