import pytest

from radar import aisa, judge

_REAL_POST = aisa._post   # before conftest replaces it


@pytest.fixture
def sent(monkeypatch):
    """Records what chat() hands to _post (the suite blocks _post itself: no paid calls)."""
    calls = []

    def fake_post(url, body, timeout, token=None, own_model=False):
        calls.append({"url": url, "token": token, "own_model": own_model, "model": body["model"],
                      "thinking": body.get("thinking")})
        return {"choices": [{"message": {"content": '[{"i": 0, "score": 0.9}]'}}]}

    monkeypatch.setattr(aisa, "_post", fake_post)
    return calls


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ("RADAR_LLM_BASE_URL", "RADAR_LLM_API_KEY", "RADAR_LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)


@pytest.mark.parametrize("base", [
    "https://api.deepseek.com/v1",
    "https://api.deepseek.com/v1/",
    "https://api.deepseek.com/v1/chat/completions",
    " https://api.deepseek.com/v1/chat/completions/ ",
])
def test_own_endpoint_gets_its_own_key_and_model(sent, monkeypatch, base):
    monkeypatch.setenv("RADAR_LLM_BASE_URL", base)
    monkeypatch.setenv("RADAR_LLM_API_KEY", "llm-key")
    monkeypatch.setenv("RADAR_LLM_MODEL", "deepseek-flash")
    monkeypatch.delenv("AISA_API_KEY", raising=False)   # no AIsa key at all
    assert aisa.chat("qwen3.7-flash", "sys", "user") == '[{"i": 0, "score": 0.9}]'
    assert sent == [{"url": "https://api.deepseek.com/v1/chat/completions", "token": "llm-key",
                     "own_model": True, "model": "deepseek-flash", "thinking": {"type": "disabled"}}]


@pytest.mark.parametrize("base,want", [
    ("https://api.deepseek.com", "https://api.deepseek.com/chat/completions"),
    ("https://api.deepseek.com/", "https://api.deepseek.com/chat/completions"),
    ("https://api.deepseek.com/chat/completions", "https://api.deepseek.com/chat/completions"),
])
def test_base_without_v1_is_not_given_one(sent, monkeypatch, base, want):
    monkeypatch.setenv("RADAR_LLM_BASE_URL", base)
    monkeypatch.setenv("RADAR_LLM_API_KEY", "llm-key")
    aisa.chat("qwen3.7-flash", "s", "u")
    assert sent[0]["url"] == want
    assert sent[0]["model"] == "qwen3.7-flash"   # no RADAR_LLM_MODEL: the caller's model stays


def test_judge_runs_with_only_the_own_endpoint(sent, monkeypatch, tmp_path):
    monkeypatch.setenv("RADAR_LLM_BASE_URL", "https://api.deepseek.com/v1")
    monkeypatch.setenv("RADAR_LLM_API_KEY", "llm-key")
    monkeypatch.delenv("AISA_API_KEY", raising=False)
    monkeypatch.setattr(aisa.Path, "home", lambda: tmp_path)
    rows = [{"term": "seedance", "examples": []}]
    assert judge.score(rows, "qwen3.7-flash") == {"judged": 1}
    assert rows[0]["named"] == 0.9


def test_own_endpoint_without_its_key_fails_instead_of_sending_the_aisa_key(sent, monkeypatch):
    monkeypatch.setenv("RADAR_LLM_BASE_URL", "https://api.deepseek.com/v1")
    monkeypatch.setenv("AISA_API_KEY", "aisa-key")
    with pytest.raises(aisa.AisaError, match="RADAR_LLM_API_KEY"):
        aisa.chat("m", "s", "u")
    assert sent == []


def test_without_radar_llm_chat_still_goes_to_aisa(sent, monkeypatch):
    monkeypatch.setenv("AISA_API_KEY", "aisa-key")
    monkeypatch.setenv("RADAR_LLM_MODEL", "deepseek-flash")   # ignored without a base URL
    aisa.chat("qwen3.7-flash", "s", "u")
    assert sent == [{"url": aisa.CHAT, "token": None, "own_model": False, "model": "qwen3.7-flash",
                     "thinking": None}]


def test_other_own_endpoints_get_no_deepseek_thinking_field(sent, monkeypatch):
    monkeypatch.setenv("RADAR_LLM_BASE_URL", "https://llm.example.com/v1")
    monkeypatch.setenv("RADAR_LLM_API_KEY", "llm-key")
    aisa.chat("some-model", "s", "u")
    assert sent[0]["thinking"] is None



def test_post_sends_the_given_token_and_not_the_aisa_source_header(monkeypatch):
    """_post's request building, with urlopen replaced (conftest blocks _post itself)."""
    import io

    seen = {}

    class Res(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout):
        seen["auth"] = req.get_header("Authorization")
        seen["source"] = req.get_header("X-aisa-source")
        return Res(b'{"ok": true}')

    monkeypatch.setattr(aisa._NO_REDIRECT, "open", opener)
    monkeypatch.setattr(aisa.urllib.request, "urlopen",
                        lambda *a, **k: pytest.fail("own endpoint must use the no-redirect opener"))
    monkeypatch.setattr(aisa, "key", lambda: "aisa-key")
    real_post = _REAL_POST
    assert real_post("https://api.deepseek.com/v1/chat/completions", {}, 5, token="llm-key", own_model=True) == {"ok": True}
    assert seen == {"auth": "Bearer llm-key", "source": None}
    with pytest.raises(aisa.AisaError, match="redirect refused"):
        aisa._NoRedirect().redirect_request(None, None, 302, "Found", {}, "https://elsewhere")
