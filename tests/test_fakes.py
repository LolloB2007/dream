"""Tests for the FakeOmlx test double itself (issue #2 step 7).

These verify the recording and guard behaviour the engine tests in
test_memory.py rely on: the ordered call log, the two-models-loaded guard,
the 409 "still unloading" answer, and ``reasoning_content`` in the chat
reply. Nothing here touches a real oMLX server.
"""

from __future__ import annotations

import httpx
import pytest

from dream.omlx import OmlxClient, OmlxError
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


def test_call_log_records_exact_order(client, fake):
    # The fake records the order of load, unload and chat calls as
    # (kind, model_id), so a test can assert the exact sequence the engine
    # made (issue #2 step 2 relies on this).
    client.load("chat-model")
    client.unload("chat-model")
    client.load("prompt-model")
    client.chat([{"role": "user", "content": "write"}], model="prompt-model")
    client.unload("prompt-model")
    assert fake.call_log == [
        ("load", "chat-model"),
        ("unload", "chat-model"),
        ("load", "prompt-model"),
        ("chat", "prompt-model"),
        ("unload", "prompt-model"),
    ]


def test_two_models_never_loaded_together(client, fake):
    # Issue #2 step 7: the fake refuses a load that would put two different
    # models in memory at once, so no test can silently load both.
    client.load("chat-model")
    with pytest.raises(OmlxError):
        client.load("prompt-model")
    # Only the first model is loaded; the refused load changed nothing.
    assert fake.loaded_snapshot() == ["chat-model"]
    assert fake.double_load_violations == [("chat-model", "prompt-model")]


def test_chat_answers_409_while_unloading(fake):
    # Issue #2 step 3: a chat request for a model that is still unloading is
    # answered HTTP 409. Checked over raw HTTP so the assertion is stable
    # regardless of how the client later chooses to retry.
    fake.set_loaded(["prompt-model"])
    fake.unloading.add("prompt-model")
    with httpx.Client(base_url=fake.base_url, timeout=10.0) as http:
        resp = http.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "model": "prompt-model"},
        )
    assert resp.status_code == 409


def test_chat_returns_reasoning_content(fake):
    # Issue #2 step 4: the fake model thinks before answering. oMLX returns
    # the reasoning in ``reasoning_content`` and the answer in ``content``;
    # the client must use only ``content``. The fake must offer both.
    fake.set_loaded([])
    with httpx.Client(base_url=fake.base_url, timeout=10.0) as http:
        resp = http.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
    message = resp.json()["choices"][0]["message"]
    assert message["content"]
    assert message["reasoning_content"]