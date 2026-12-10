"""Evals tests: a MockTransport stands in for the endpoint; no network."""

import json
import re

import httpx

from evals import run
from evals import tasks as T
from evals.common import Client, strip_think, wilson


def test_strip_think_variants():
    assert strip_think("<think>a</think>42") == "42"
    assert strip_think("reasoning</think>42") == "42"
    assert strip_think("42<think>cut off") == "42"


def test_wilson():
    lo, hi = wilson(5, 10)
    assert 0.23 < lo < 0.24 and 0.76 < hi < 0.77
    assert wilson(0, 0) == (None, None)


def test_last_number():
    assert T.last_number("so 1,234.") == "1234"
    assert T.last_number("\\boxed{12} done 3") == "12"


def test_tool_cases_deterministic_and_scored():
    assert T.tool_cases(5, 1) == T.tool_cases(5, 1)
    assert T.tool_cases(5, 1) != T.tool_cases(5, 2)
    case = T.tool_cases(1, 1)[0]
    msg = {"tool_calls": [{"function": {"name": case["name"], "arguments": json.dumps(case["args"])}}]}
    name, args = T.parse_tool_call(msg)
    assert name == case["name"] and T._args_equal(args, case["args"])
    assert not T._args_equal({**args, "extra": 1}, case["args"])


def test_needle_case():
    prompt, code = T.needle_case(2000, 0.5, 3)
    assert code in prompt and len(prompt) > 8000


def test_run_program():
    assert T.run_program("assert 1 + 1 == 2", 5)
    assert not T.run_program("assert False", 5)
    assert not T.run_program("while True: pass", 1)


def test_truncated_kld_zero_for_identical():
    top = [{"a": -0.5, "b": -1.2}]
    assert abs(T.truncated_kld(top, top)) < 1e-9
    assert T.truncated_kld(top, [{"a": -2.0, "b": -1.2}]) > 0


def _server(seen):
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body)
        if req.url.path.endswith("/v1/completions"):
            n = 6
            return httpx.Response(200, json={"choices": [{"logprobs": {
                "token_logprobs": [None] + [-1.0] * (n - 1),
                "top_logprobs": [None] + [{"x": -1.0, "y": -2.0}] * (n - 1)}}]})
        text = body["messages"][0]["content"]
        if body.get("tools"):
            case = next(c for c in T.tool_cases(5, 0) if c["prompt"] == text)
            msg = {"content": "", "tool_calls": [{"function": {
                "name": case["name"], "arguments": json.dumps(case["args"])}}]}
        else:
            m = re.search(r"code is (\d+)", text)
            msg = {"content": "<think>hmm</think>" + (m.group(1) if m else "x")}
        return httpx.Response(200, json={"choices": [{"message": msg}], "usage": {"prompt_tokens": 7}})
    return handler


def test_cli_end_to_end(tmp_path):
    seen = []
    out = tmp_path / "s.jsonl"
    rc = run.main(["--base-url", "http://fake/v1", "--model", "m", "--tasks", "tools,needle",
                   "--n", "5", "--needle-n", "3", "--no-thinking", "--needle-lengths", "1000", "--out", str(out)],
                  transport=httpx.MockTransport(_server(seen)))
    assert rc == 0, out.read_text()
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    summaries = {x["task"]: x for x in lines if x["kind"] == "summary"}
    assert summaries["tools"]["score"] == 1.0 and summaries["tools"]["ci_method"] == "wilson"
    assert summaries["needle"]["score"] == 1.0 and summaries["needle"]["n"] == 3
    assert all(b["chat_template_kwargs"] == {"enable_thinking": False} for b in seen if "messages" in b)
    assert lines[0]["settings"]["enable_thinking"] is False
    assert "fake" not in out.read_text() and "vault" not in out.read_text()


def test_ppl_and_failure_recorded(tmp_path, monkeypatch):
    rows = [{"text": "word " * 5000}]
    monkeypatch.setattr(T, "fetch_rows", lambda *a, **k: rows)
    c = Client("http://fake/v1", "m", transport=httpx.MockTransport(_server([])))
    ref = tmp_path / "ref"
    first = list(T.perplexity(c, 2, 0, ctx_tokens=64, ref_dir=ref))
    second = list(T.perplexity(c, 2, 0, ctx_tokens=64, ref_dir=ref))
    assert abs(first[0]["score"] - 2.718281828) < 1e-6 and first[0]["kld"] is None
    assert second[0]["kld"] == 0.0

    out = tmp_path / "e.jsonl"
    monkeypatch.setitem(T.TASKS, "ppl", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no echo")))
    rc = run.main(["--base-url", "http://fake", "--model", "m", "--tasks", "ppl", "--out", str(out)],
                  transport=httpx.MockTransport(_server([])))
    assert rc == 1 and "no echo" in out.read_text()


def test_samples_written_incrementally_and_partial_failure_kept(tmp_path, monkeypatch):
    out = tmp_path / "i.jsonl"
    seen_on_disk = []

    def gen(client, n, seed, **_):
        yield {"score": 1.0}
        seen_on_disk.append(out.read_text().count('"kind": "sample"'))  # first sample already flushed
        raise RuntimeError("boom")

    monkeypatch.setitem(T.TASKS, "needle", gen)
    rc = run.main(["--base-url", "http://fake", "--model", "m", "--tasks", "needle", "--out", str(out)],
                  transport=httpx.MockTransport(_server([])))
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert seen_on_disk == [1] and rc == 1
    assert lines[-1]["n"] == 1 and "boom" in lines[-1]["error"]


def test_vision_cases_deterministic_balanced_and_valid_png():
    cases = [T.vision_case(i, 4) for i in range(9)]
    assert cases == [T.vision_case(i, 4) for i in range(9)]
    assert [c[3] for c in cases].count("count") == 3 and {c[3] for c in cases} == set(T.VISION_KINDS)
    assert all(c[0][:8] == b"\x89PNG\r\n\x1a\n" for c in cases)
    for png, q, ans, kind in cases:
        if kind == "count":
            assert ans in "123456789"
        elif kind == "number":
            assert ans.isdigit() and 4 <= len(ans) <= 6
        else:
            assert ans in T._COLORS


def test_vision_answer_checking():
    assert T.vision_correct("count", "3", "There are three red shapes.")
    assert T.vision_correct("count", "3", "3")
    assert not T.vision_correct("count", "3", "4")
    assert T.vision_correct("number", "48213", "48,213")
    assert not T.vision_correct("number", "48213", "48214")
    assert T.vision_correct("colour", "red", "Red.")
    assert not T.vision_correct("colour", "red", "red or blue")


def test_vision_task_sends_image_content_list():
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "red"}}], "usage": {}})

    c = Client("http://fake/v1", "m", transport=httpx.MockTransport(handler))
    rows = list(T.vision(c, 3, 0))
    part = seen[0]["messages"][0]["content"][0]
    assert part["image_url"]["url"].startswith("data:image/png;base64,")
    assert [r["kind"] for r in rows] == list(T.VISION_KINDS)


def test_tools_long_case_deterministic_and_context_sized():
    a, b = T.tools_long_case(4000, 7), T.tools_long_case(4000, 7)
    assert a == b and len(a["steps"]) == T.TOOLS_LONG_TURNS and len(a["filler"]) > 15000
    offered = {t["function"]["name"] for t in a["tools"]}
    assert all(st["name"] in offered for st in a["steps"])


def test_tools_long_scores_each_turn_with_teacher_forced_history():
    case = T.tools_long_case(500, 0)
    seen = []

    class FakeClient:
        def chat(self, messages, tools=None, max_tokens=None):
            seen.append(list(messages))
            st = case["steps"][sum(m["role"] == "user" for m in messages) - 1]
            call = {"function": {"name": st["name"], "arguments": json.dumps(st["args"])}}
            return {"content": "", "tool_calls": [call]}, {"prompt_tokens": 1, "completion_tokens": 1}

    rows = list(T.tools_long(FakeClient(), 1, 0, lengths=(500,)))
    assert [r["score"] for r in rows] == [1.0] * T.TOOLS_LONG_TURNS
    assert [m["role"] for m in seen[-1]] == ["user", "assistant", "tool"] * (T.TOOLS_LONG_TURNS - 1) + ["user"]


def test_tools_counts_a_server_rejected_tool_call_as_a_failed_sample():
    case = T.tool_cases(2, 0)

    class FakeClient:
        calls = 0

        def chat(self, messages, tools=None, max_tokens=None):
            FakeClient.calls += 1
            if FakeClient.calls == 1:
                r = httpx.Response(500, text="Model output contains an unrecoverable tool call.",
                                   request=httpx.Request("POST", "http://x/v1/chat/completions"))
                r.raise_for_status()
            c = case[1]
            call = {"function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
            return {"content": "", "tool_calls": [call]}, {"completion_tokens": 3}

    rows = list(T.tools(FakeClient(), 2, 0))
    assert rows[0]["score"] == 0.0 and rows[0]["malformed_tool_call"] == 1.0 and rows[0]["completion_tokens"] is None
    assert rows[1]["score"] == 1.0


def _http_error(status, text):
    req = httpx.Request("POST", "http://x/v1/chat/completions")
    return httpx.HTTPStatusError("e", request=req, response=httpx.Response(status, text=text, request=req))


def test_tools_long_scores_unrecoverable_tool_call_as_failed_turn_and_reraises_others():
    class C:
        def __init__(self, err): self.err = err
        def chat(self, messages, tools=None, max_tokens=None): raise self.err

    rows = list(T.tools_long(C(_http_error(500, "unrecoverable tool call")), 1, 0, lengths=(500,)))[:1]
    assert rows[0]["score"] == 0.0 and rows[0]["malformed_tool_call"] == 1.0 and rows[0]["parsed"] == 0.0
    import pytest
    with pytest.raises(httpx.HTTPStatusError):
        list(T.tools_long(C(_http_error(500, "boom")), 1, 0, lengths=(500,)))
    with pytest.raises(httpx.HTTPStatusError):
        list(T.tools(C(_http_error(503, "unrecoverable tool call")), 1, 0))


def test_choice_letter_and_script():
    assert T.choice_letter("理由如下。\n答案：C") == "C"
    assert T.choice_letter("Answer: (b)") == "B"
    assert T.choice_letter("選 D 因為其他都不對") == "D"
    assert T.choice_letter("沒有") is None


def test_boxed_and_math_equal():
    assert T.boxed(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert T.boxed(r"\boxed{a} then \boxed{f{x}}") == "f{x}"
    assert T.boxed("none") is None
    assert T.math_equal(r"\dfrac{1}{2}", r"\frac12".replace("12", "{1}{2}"))
    assert T.math_equal("1,000", "1000") and T.math_equal("90^\\circ", "90")
    assert not T.math_equal(None, "1") and not T.math_equal("2", "3")


def test_shards_partition_a_sample():
    from evals import common

    rows = list(range(20))
    try:
        parts = []
        for i in range(3):
            common.SHARD = (i, 3)
            parts.append(common.sample(rows, 12, 5))
        common.SHARD = None
        assert sorted(sum(parts, [])) == sorted(common.sample(rows, 12, 5))
    finally:
        common.SHARD = None
