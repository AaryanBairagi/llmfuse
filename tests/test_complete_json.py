import asyncio
from typing import Any

import pytest

from llmfuse import (
    AllProvidersFailedError,
    AsyncFuseClient,
    CircuitState,
    InvalidResponseError,
    RetryExhaustedError,
    RetryPolicy,
    extract_json,
    strip_thinking,
)

FAST = RetryPolicy(max_attempts=3, jitter=False, base_delay=0.01, multiplier=1.0)


class ScriptedProvider:
    """Answers with `replies` in order, repeating the last one forever."""

    def __init__(self, name: str, *replies: str) -> None:
        self.name = name
        self.replies = list(replies)
        self.calls = 0

    async def complete(self, prompt: str) -> str:
        self.calls += 1
        return self.replies[min(self.calls, len(self.replies)) - 1]


def needs_answer(data: Any) -> None:
    if "answer" not in data:
        raise ValueError("missing 'answer'")


def run_json(client: AsyncFuseClient, **kwargs: Any) -> Any:
    return asyncio.run(client.complete_json("question", **kwargs))


# ---------- extract_json and strip_thinking ----------


def test_extract_json_ignores_thinking_and_extra_text() -> None:
    reply = '<think>maybe {"draft": 1}?</think> Sure! Here it is: {"answer": 42} Hope this helps.'
    assert extract_json(reply) == {"answer": 42}


@pytest.mark.parametrize("reply", ["no json here", '{"answer": 42', "<think>{}</think> nothing"])
def test_extract_json_raises_value_error_when_there_is_no_valid_json(reply: str) -> None:
    with pytest.raises(ValueError):
        extract_json(reply)


def test_strip_thinking() -> None:
    assert strip_thinking("<think>\nhmm\n</think>\n\nParis") == "Paris"


# ---------- complete_json ----------


def test_returns_the_parsed_json() -> None:
    client = AsyncFuseClient(providers=[ScriptedProvider("groq", 'Result: {"answer": 42}')])
    assert run_json(client) == {"answer": 42}


def test_broken_json_is_retried_on_the_same_provider() -> None:
    groq = ScriptedProvider("groq", "oops, not json", '{"answer": 1}')
    client = AsyncFuseClient(providers=[groq], retry=FAST)
    assert run_json(client) == {"answer": 1}
    assert groq.calls == 2


def test_a_provider_that_keeps_sending_bad_json_fails_over() -> None:
    groq = ScriptedProvider("groq", "oops")
    gemini = ScriptedProvider("gemini", '{"answer": 2}')
    client = AsyncFuseClient(providers=[groq, gemini], retry=FAST)
    assert run_json(client) == {"answer": 2}
    assert groq.calls == 3  # every retry spent on groq first


def test_validate_rejects_json_with_the_wrong_shape() -> None:
    groq = ScriptedProvider("groq", '{"wrong": 1}')
    gemini = ScriptedProvider("gemini", '{"answer": 3}')
    client = AsyncFuseClient(providers=[groq, gemini], retry=FAST)
    assert run_json(client, validate=needs_answer) == {"answer": 3}


def test_when_every_reply_is_invalid_you_see_why() -> None:
    client = AsyncFuseClient(providers=[ScriptedProvider("groq", "oops")], retry=FAST)
    with pytest.raises(AllProvidersFailedError) as caught:
        run_json(client)
    error = caught.value.errors["groq"]
    assert isinstance(error, RetryExhaustedError)
    assert isinstance(error.last_error, InvalidResponseError)


def test_bad_json_counts_against_the_circuit_breaker() -> None:
    client = AsyncFuseClient(providers=[ScriptedProvider("groq", "oops")], retry=FAST, failure_threshold=1)
    with pytest.raises(AllProvidersFailedError):
        run_json(client)
    assert client.circuit_state("groq") is CircuitState.OPEN


def test_bad_json_fails_over_right_away_when_hedging() -> None:
    groq = ScriptedProvider("groq", "oops")
    gemini = ScriptedProvider("gemini", '{"answer": 4}')
    client = AsyncFuseClient(providers=[groq, gemini], retry=FAST, hedge_after=5.0)
    assert run_json(client) == {"answer": 4}


def test_plain_complete_does_not_check_anything() -> None:
    client = AsyncFuseClient(providers=[ScriptedProvider("groq", "just text")])
    assert asyncio.run(client.complete("question")).text == "just text"