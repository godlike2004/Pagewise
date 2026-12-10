import logging

import pytest
from conftest import FakeLLM, KeywordEmbedder, make_pdf
from fastapi.testclient import TestClient

from app.config import LimitSettings, Settings
from app.limits import DAY, RateLimited, RateLimiter, client_ip
from app.main import create_app


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def test_per_ip_limit_is_a_sliding_window():
    clock = Clock()
    rl = RateLimiter(per_minute=3, clock=clock)
    for _ in range(3):
        rl.check("1.1.1.1")
    with pytest.raises(RateLimited) as exc:
        rl.check("1.1.1.1")
    assert 1 <= exc.value.retry_after <= 60
    rl.check("2.2.2.2")  # another IP is unaffected
    clock.t += 61
    rl.check("1.1.1.1")  # window has slid past the old hits


def test_daily_cap_is_global_and_resets_next_utc_day():
    clock = Clock()
    rl = RateLimiter(per_minute=100, daily_cap=3, clock=clock)
    for ip in ("a", "b", "c"):
        rl.check(ip)
    with pytest.raises(RateLimited, match="daily"):
        rl.check("d")
    clock.t += DAY
    rl.check("d")


def test_rejected_requests_do_not_burn_the_daily_cap():
    rl = RateLimiter(per_minute=1, daily_cap=2, clock=Clock())
    rl.check("a")
    for _ in range(10):
        with pytest.raises(RateLimited):
            rl.check("a")  # spamming from one IP...
    rl.check("b")  # ...must not have used up the shared cap


def test_memory_is_bounded_when_many_ips_appear():
    clock = Clock()
    rl = RateLimiter(per_minute=5, clock=clock, max_ips=50)
    for i in range(50):
        rl.check(f"ip{i}")
    clock.t += 120
    for i in range(50, 120):
        rl.check(f"ip{i}")
    assert len(rl._hits) <= 75


def test_client_ip_only_trusts_proxy_header_when_configured():
    headers = {"x-forwarded-for": "6.6.6.6, 9.9.9.9"}  # left value is client-forged
    assert client_ip(headers, "10.0.0.1", trust_proxy=False) == "10.0.0.1"
    assert client_ip(headers, "10.0.0.1", trust_proxy=True) == "9.9.9.9"
    assert client_ip({}, None, trust_proxy=False) == "unknown"


def make_client(store, **limits):
    settings = Settings(limits=LimitSettings(**limits))
    return TestClient(create_app(store=store, embedder=KeywordEmbedder(), llm=FakeLLM(), settings=settings))


def test_chat_endpoint_returns_429_with_retry_after(store):
    client = make_client(store, rate_per_minute=2, daily_cap=0)
    for _ in range(2):
        assert client.post("/api/chat", json={"question": "hello?"}).status_code == 200
    r = client.post("/api/chat", json={"question": "hello?"})
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
    assert "slow down" in r.json()["detail"]


def test_daily_cap_returns_429_for_everyone(store):
    client = make_client(store, rate_per_minute=100, daily_cap=1)
    assert client.post("/api/chat", json={"question": "hello?"}).status_code == 200
    r = client.post("/api/chat", json={"question": "hello?"})
    assert r.status_code == 429 and "daily" in r.json()["detail"]


def test_uploads_have_their_own_limit_and_oversize_is_rejected_early(store):
    client = make_client(store, upload_per_minute=1)
    pdf = make_pdf(["hello world"])
    assert client.post("/api/documents", files={"file": ("a.pdf", pdf, "application/pdf")}).status_code == 200
    r = client.post("/api/documents", files={"file": ("a.pdf", pdf, "application/pdf")})
    assert r.status_code == 429
    big = TestClient(create_app(store=store, embedder=KeywordEmbedder(), settings=Settings()))
    r = big.post("/api/documents", content=b"x", headers={"content-length": str(50 * 1024 * 1024)})
    assert r.status_code == 413


def test_security_headers_present(store):
    r = make_client(store).get("/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'self'" in r.headers["content-security-policy"]


def test_logs_never_contain_document_text_or_questions(store, caplog):
    caplog.set_level(logging.DEBUG)
    client = make_client(store)
    secret_doc, secret_q = "confidential merger codename Bluebird", "what is codename Bluebird?"
    client.post("/api/documents", files={"file": ("x.pdf", make_pdf([secret_doc]), "application/pdf")})
    client.post("/api/chat", json={"question": secret_q})
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "Bluebird" not in logged
    assert "ingested doc" in logged  # we do log metadata
