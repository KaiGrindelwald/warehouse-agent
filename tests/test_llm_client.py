from types import SimpleNamespace

import pytest

from warehouse_agent.llm.client import LLMClient, QuotaExhausted, RateLimiter, parse_json


class FakeErr(Exception):
    def __init__(self, status, msg, headers=None):
        super().__init__(msg)
        self.status_code = status
        self.response = SimpleNamespace(headers=headers or {})


class FakeOpenAI:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        msg = SimpleNamespace(content=item)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


MSGS = [{"role": "user", "content": "say JSON"}]


def client(script, tmp_path, **kw):
    sleeps = []
    c = LLMClient("x", "k", cache_path=tmp_path / "c.sqlite", client=FakeOpenAI(script), sleep=sleeps.append, **kw)
    return c, sleeps


def test_parse_json_variants():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('Here: ```json\n{"sql": "SELECT 1"}\n```') == {"sql": "SELECT 1"}
    assert parse_json('blah {"a": "x}y", "b": {"c": 2}} trailing') == {"a": "x}y", "b": {"c": 2}}
    assert parse_json("no json") is None


def test_cache_avoids_second_call(tmp_path):
    c, _ = client(['{"ok": true}'], tmp_path)
    r1 = c.complete(MSGS, model="m")
    r2 = c.complete(MSGS, model="m")
    assert r1.data == r2.data == {"ok": True} and r2.cached and c.calls == 1


def test_retries_429_with_retry_after(tmp_path):
    c, sleeps = client([FakeErr(429, "rate limit", {"retry-after": "2"}), '{"ok": 1}'], tmp_path)
    assert c.complete(MSGS, model="m").data == {"ok": 1}
    assert 2.0 in sleeps


def test_daily_quota_raises(tmp_path):
    c, _ = client([FakeErr(429, "Rate limit reached on tokens per day (TPD): Limit 200000")], tmp_path)
    with pytest.raises(QuotaExhausted):
        c.complete(MSGS, model="m")


def test_json_mode_fallback(tmp_path):
    c, _ = client([FakeErr(400, "json_validate_failed"), 'Sure! {"sql": "SELECT 1"}'], tmp_path)
    assert c.complete(MSGS, model="m").data == {"sql": "SELECT 1"}
    assert "response_format" not in c.client.calls[-1]


def test_rate_limiter_waits_when_window_full():
    clock = [0.0]
    sleeps = []
    rl = RateLimiter(rpm=2, tpm=10_000)
    for _ in range(2):
        rl.acquire("m", 10, sleep=sleeps.append, now=lambda: clock[0])

    def sleep(d):
        sleeps.append(d)
        clock[0] += d
    rl.acquire("m", 10, sleep=sleep, now=lambda: clock[0])
    assert sleeps and sleeps[-1] == pytest.approx(60.05)
