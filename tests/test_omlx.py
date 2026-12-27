"""Tests for the oMLX client, run against the fake oMLX server.

These never touch a real oMLX server; everything goes to ``FakeOmlx``.
"""

from __future__ import annotations

import pytest

from dream.omlx import (
    OmlxClient,
    OmlxError,
    OmlxNoMemory,
    OmlxTruncated,
    OmlxUnreachable,
    OmlxUnsupported,
)
from fake_omlx import FakeOmlx


@pytest.fixture
def fake():
    f = FakeOmlx()
    f.start()
    yield f
    f.stop()


@pytest.fixture
def client(fake):
    c = OmlxClient(fake.base_url)
    yield c
    c.close()


def test_loaded_model_ids(client, fake):
    fake.set_loaded(["qwen", "llama"])
    assert sorted(client.loaded_model_ids()) == ["llama", "qwen"]


def test_is_loaded(client, fake):
    fake.set_loaded(["qwen"])
    assert client.is_loaded("qwen") is True
    assert client.is_loaded("nope") is False


def test_active_and_waiting_requests(client, fake):
    fake.active_requests = 3
    fake.waiting_requests = 1
    assert client.active_requests() == 3
    assert client.waiting_requests() == 1


def test_unload_removes_model(client, fake):
    fake.set_loaded(["qwen"])
    client.unload("qwen")
    assert client.is_loaded("qwen") is False
    assert fake.unload_count("qwen") == 1


def test_load_adds_model(client, fake):
    client.load("qwen")
    assert client.is_loaded("qwen") is True
    assert fake.load_count("qwen") == 1


def test_stubborn_unload_keeps_model_loaded(client, fake):
    # oMLX reports success but the model stays resident.
    fake.stubborn_unload = True
    fake.set_loaded(["qwen"])
    client.unload("qwen")
    assert client.is_loaded("qwen") is True


def test_missing_memory_endpoints_raise_unsupported(fake):
    fake.no_memory_endpoints = True
    fake.set_loaded(["qwen"])
    c = OmlxClient(fake.base_url)
    try:
        with pytest.raises(OmlxUnsupported):
            c.unload("qwen")
        with pytest.raises(OmlxUnsupported):
            c.load("qwen")
        # The refused calls left oMLX state untouched.
        assert fake.loaded_snapshot() == ["qwen"]
        assert fake.unload_calls == []
        assert fake.load_calls == []
    finally:
        c.close()


def test_chat_returns_content(client, fake):
    fake.chat_response = "hello world"
    out = client.chat([{"role": "user", "content": "write a prompt"}])
    assert out == "hello world"
    assert len(fake.chat_requests) == 1


def test_client_sends_bearer_credential(fake):
    # The credential is sent as a Bearer token; the fake records the scheme
    # only, never the value.
    c = OmlxClient(fake.base_url, "a-test-credential")
    try:
        fake.set_loaded(["qwen"])
        assert c.loaded_model_ids() == ["qwen"]
        assert fake.auth_schemes == ["Bearer"]
    finally:
        c.close()


def test_connection_failure_is_unreachable():
    # Issue #1 item 11: a server that is not listening raises OmlxUnreachable
    # (a subclass of OmlxError), so the engine can tell "nothing loaded,
    # nothing to unload" from "answered with an error". Port 1 refuses
    # connections; nothing real is contacted.
    c = OmlxClient("http://127.0.0.1:1")
    try:
        with pytest.raises(OmlxUnreachable):
            c.loaded_model_ids()
    finally:
        c.close()


def test_chat_forwards_timeout(monkeypatch):
    # Issue #1 item 13: the chat request must use the caller's timeout, not
    # the client's fixed 60s default. The timeout is forwarded to the request
    # so a slow first chat (which may have to load a large model) is not cut
    # short. _json is stubbed so no real server is contacted.
    client = OmlxClient("http://127.0.0.1:1")
    recorded = {}

    def fake_json(method, path, **kwargs):
        recorded.update(kwargs)
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(client, "_json", fake_json)
    try:
        client.chat([{"role": "user", "content": "hi"}], timeout=42.0)
    finally:
        client.close()
    assert recorded.get("timeout") == 42.0

# -- issue #2 steps 3 and 4 ------------------------------------------------


def test_chat_retries_409_until_the_unload_is_over(client, fake):
    client.busy_retry_interval = 0.01
    fake.unloading.add("prompt-model")
    fake.busy_answers = 3
    assert client.chat([{"role": "user", "content": "hi"}], model="prompt-model")
    assert len(fake.chat_requests) == 4


def test_a_409_that_stays_is_an_error(client, fake):
    client.busy_retry_seconds, client.busy_retry_interval = 0.05, 0.01
    fake.unloading.add("prompt-model")
    with pytest.raises(OmlxError, match="busy"):
        client.chat([{"role": "user", "content": "hi"}], model="prompt-model")


def test_507_is_reported_as_no_memory_and_not_retried(client, fake):
    fake.too_big.add("huge")
    with pytest.raises(OmlxNoMemory, match="memory"):
        client.load("huge")
    assert fake.load_count("huge") == 1


def test_chat_returns_only_the_content(client, fake):
    fake.chat_reasoning = "secret thoughts"
    assert client.chat([{"role": "user", "content": "hi"}]) == fake.chat_response


def test_a_cut_off_answer_is_an_error(client, fake):
    fake.finish_reason = "length"
    with pytest.raises(OmlxTruncated, match="cut off"):
        client.chat([{"role": "user", "content": "hi"}])
