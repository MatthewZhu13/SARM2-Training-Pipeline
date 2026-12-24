"""Claude API stage labeler (vlm_label label-claude / score-claude) with a fake client: no API calls."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from sarm_pipeline import vlm_label as v
from sarm_pipeline.config import load_config

ROOT = Path(__file__).resolve().parents[1]
PROMPT = str(ROOT / "prompts/hqf_folding_claude.yaml")
TIMES = [float(t) for t in range(10)]
ST = ["Not started", "Do first fold with both arms", "Slide t-shirt closer", "Do second fold with both arms",
      "Do third fold with one arm", "Do final fold with one arm to make a nice square folded t-shirt", "Done"]


def N(code):
    """Shorthand for tests: "AB..G" -> stage names (A = not started ... G = done)."""
    return [ST["ABCDEFG".index(c)] for c in code]


OPTS = N("AABBCDEFGG")             # start 2, stages 2,4,5,6,7, done 8


def _cfg():
    return load_config(str(ROOT / "configs/hqf_pilot.yaml"), [])


def _usage(inp=1000, out=500, model=None, iterations=None):
    return SimpleNamespace(input_tokens=inp, output_tokens=out, cache_creation_input_tokens=0,
                           cache_read_input_tokens=0, iterations=iterations, model=model)


def _msg(content, stop="tool_use", model="claude-opus-5-5", usage=None, category=None):
    return SimpleNamespace(content=content, stop_reason=stop, model=model, usage=usage or _usage(),
                           stop_details=SimpleNamespace(category=category) if stop == "refusal" else None)


def _tool(opts, times=TIMES):
    inp = {"frame_notes": [{"t": t, "note": f"note {t:g}"} for t in times],
           "labels": [{"t": t, "stage": o} for t, o in zip(times, opts)]}
    return SimpleNamespace(type="tool_use", name="label_frames", id="tu_1", input=inp)


def _text(t="thinking out loud"):
    return SimpleNamespace(type="text", text=t)


class FakeStream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.msg


class FakeClient:
    """Same surface the labeler uses: client.beta.messages.stream(**kw) -> context manager."""

    def __init__(self, responses):
        self.responses, self.calls = list(responses), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kw):
        self.calls.append({**kw, "messages": list(kw["messages"])})
        return FakeStream(self.responses.pop(0))


def _prompt():
    return v.load_claude_prompt(PROMPT, list(_cfg().stages.names))


def _req(times=TIMES, every_s=None, duration=10.0):
    jpg = v.stamp_jpeg(Image.new("RGB", (64, 48)), 0.0)
    return v.claude_request(_prompt(), times, [jpg] * len(times), duration, v.CLAUDE_MODEL, "medium", 32000, True,
                            every_s)


def test_prompt_and_request_shape():
    req = _req()
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"} and "{" not in req["system"][0]["text"]
    assert req["thinking"] == {"type": "adaptive"} and req["output_config"] == {"effort": "medium"}
    assert req["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert req["tools"][0]["strict"] is True
    lab = req["tools"][0]["input_schema"]["properties"]["labels"]["items"]
    assert lab["required"] == ["t", "stage"] and lab["properties"]["stage"]["enum"] == ST      # names, not letters
    assert all(f'"{nm}"' in req["system"][0]["text"] for nm in ST)
    assert req["fallbacks"] == "default" and req["betas"] == [v.FALLBACK_BETA]
    assert not {"temperature", "top_p", "top_k"} & set(req)
    content = req["messages"][0]["content"]
    assert content[0]["text"] == "You receive 10 frames, one every second, covering the whole 10-second episode."
    assert content[1] == {"type": "text", "text": "t=0s"} and content[2]["type"] == "image"
    assert sum(b["type"] == "image" for b in content) == 10


def test_system_prompt_same_for_every_episode_and_chunk():
    a, b = _req(), _req(TIMES[:4], duration=77.0)
    assert a["system"] == b["system"] and a["tools"] == b["tools"]
    intro = b["messages"][0]["content"][0]["text"]
    assert "4 frames" in intro and "77-second" in intro
    c = _req([float(t) for t in range(1, 700, 3)], every_s=3.0, duration=700.0)["messages"][0]["content"][0]["text"]
    assert c == "You receive 233 frames, one every 3 seconds, covering the whole 700-second episode."


def test_public_data_guard(tmp_path):
    for override in (["dataset.repo_id=acme/client_shirts"], ["dataset.format=v2.1"]):
        cfg = load_config(str(ROOT / "configs/hqf_pilot.yaml"), override)
        with pytest.raises(ValueError, match="public"):
            v.label_claude(cfg, PROMPT, [1], str(tmp_path / "x.json"), client=FakeClient([]), ds=FakeDS({1: 300}))


def test_check_labels():
    ok, problems = v.check_labels(_tool(OPTS).input, TIMES, ST)
    assert not problems and ok[0] == OPTS and ok[1][3] == "note 3"
    assert v.check_labels(_tool(OPTS[:-1], TIMES[:-1]).input, TIMES, ST)[1]
    shifted = _tool(OPTS, [t + 1 for t in TIMES]).input
    assert any("times do not match" in p for p in v.check_labels(shifted, TIMES, ST)[1])
    bad = _tool(OPTS).input
    bad["labels"][2]["stage"] = "B"
    assert any("stage names" in p for p in v.check_labels(bad, TIMES, ST)[1])


def test_prompt_stages_must_match_config(tmp_path):
    bad = tmp_path / "p.yaml"
    bad.write_text(Path(PROMPT).read_text().replace("  - Slide t-shirt closer\n", "  - Slide\n"))
    with pytest.raises(ValueError, match="stages"):
        v.load_claude_prompt(str(bad), list(_cfg().stages.names))


def test_nudge_then_ok():
    client = FakeClient([_msg([_text()], stop="end_turn"), _msg([_tool(OPTS)])])
    u = v.new_usage()
    res, status, _ = v.claude_call(client, _req(), TIMES, "submit please", u)
    assert status == "ok" and res[0] == OPTS
    assert u["calls"] == 2 and u["nudges"] == 1 and u["retries"] == 0
    second = client.calls[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"] and second[2]["content"] == "submit please"


def test_retry_then_ok_and_then_fail():
    bad = _tool(OPTS[:-1], TIMES[:-1])
    client = FakeClient([_msg([bad]), _msg([_tool(OPTS)])])
    u = v.new_usage()
    res, status, _ = v.claude_call(client, _req(), TIMES, "n", u)
    assert status == "ok" and u["retries"] == 1
    tr = client.calls[1]["messages"][2]["content"][0]
    assert tr["type"] == "tool_result" and tr["is_error"] and tr["tool_use_id"] == "tu_1"
    assert client.calls[1]["messages"][1]["content"] == [bad]          # response content passed back unchanged
    res, status, err = v.claude_call(FakeClient([_msg([bad]), _msg([bad])]), _req(), TIMES, "n", v.new_usage())
    assert res is None and status == "failed_invalid" and "entries" in err


def test_fallback_picks_final_tool_use():
    old = SimpleNamespace(type="tool_use", name="label_frames", id="tu_old", input={})
    fb = SimpleNamespace(type="fallback")
    think = SimpleNamespace(type="thinking")
    new = SimpleNamespace(type="tool_use", name="label_frames", id="tu_new", input={"labels": []})
    client = FakeClient([_msg([think, old, fb, new], model="claude-opus-4-8"), _msg([_tool(OPTS)])])
    u = v.new_usage()
    res, status, _ = v.claude_call(client, _req(), TIMES, "n", u)
    assert status == "ok" and u["retries"] == 1
    msgs = client.calls[1]["messages"]
    assert msgs[1]["content"] == [fb, new] and msgs[2]["content"][0]["tool_use_id"] == "tu_new"


def test_call_budget():
    u = v.new_usage()
    res, status, err = v.claude_call(FakeClient([]), _req(), TIMES, "n", u, input_tokens=1000, room_usd=0.5)
    assert status == "failed_budget" and u["calls"] == 0                 # 32000 out x $25/M x 2 attempts > $0.5
    worst = v.worst_call_usd(1000, 32000, True)
    assert worst == pytest.approx(2 * (1000 * 5 * 1.25 + 32000 * 25) / 1e6)
    client = FakeClient([_msg([_text()], stop="end_turn", usage=_usage(0, 100_000)), _msg([_tool(OPTS)])])
    res, status, _ = v.claude_call(client, _req(), TIMES, "n", u, input_tokens=1000, room_usd=worst + 0.5)
    assert status == "failed_budget" and u["calls"] == 1 and len(client.calls) == 1   # nudge would pass the cap


def test_refusal_and_max_tokens():
    u = v.new_usage()
    res, status, err = v.claude_call(FakeClient([_msg([], stop="refusal", category="bio")]), _req(), TIMES, "n", u)
    assert res is None and status == "failed_refusal" and "bio" in err and u["calls"] == 1
    res, status, _ = v.claude_call(FakeClient([_msg([_text()], stop="max_tokens")]), _req(), TIMES, "n", u)
    assert status == "failed_max_tokens"


def test_usage_cost_with_fallback_iterations():
    u = v.new_usage()
    v.add_usage(u, _msg([], usage=_usage(1_000_000, 0)), v.CLAUDE_MODEL)
    assert u["cost_usd"] == pytest.approx(4.0)
    it = [SimpleNamespace(type="message", model=None, input_tokens=1_000_000, output_tokens=0,
                          cache_creation_input_tokens=0, cache_read_input_tokens=0),
          SimpleNamespace(type="fallback_message", model="claude-opus-4-8", input_tokens=0, output_tokens=1_000_000,
                          cache_creation_input_tokens=0, cache_read_input_tokens=1_000_000)]
    u = v.new_usage()
    v.add_usage(u, _msg([], model="claude-opus-4-8", usage=_usage(iterations=it)), v.CLAUDE_MODEL)
    assert u["cost_usd"] == pytest.approx(4.0 + 25.0 + 0.5) and u["answered_by_model"] == "claude-opus-4-8"


@pytest.mark.parametrize("opts,want", [
    ("AABBCDEFGG", [0, 0, 1, 1, 2, 3, 4, 5, 6, 6]),        # with A and G
    ("BBCCDDEEFF", [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]),        # no A, no G
    ("ABBCBCDEFG", [0, 1, 1, 1, 1, 2, 3, 4, 5, 6]),        # backward blip -> repaired (tie: one frame flips)
    ("ABBDDEEFFG", [0, 1, 1, 3, 3, 4, 4, 5, 5, 6]),        # slide skipped
    ("GGGGGGGGGG", [6] * 10),                              # no stage frame at all
])
def test_decode_options(opts, want):
    cls = v.decode_options(N(opts), ST)
    assert cls.tolist() == want
    tm = v.option_times(TIMES, cls)
    assert tm["start_s"] == float(want.index(next(c for c in want if c > 0)))
    if set(want) == {6}:
        assert all(s is None for s in tm["stage_starts_s"])
    assert (tm["done_s"] is None) == (6 not in want)


@pytest.mark.parametrize("n", [1, 77, 250, 251, 600, 751])
def test_interleaved_chunks(n):
    chunks = v.chunk_indices(n)
    assert len(chunks) == max(1, -(-n // v.CHUNK_FRAMES)) and all(len(c) <= v.CHUNK_FRAMES for c in chunks)
    assert sorted(i for c in chunks for i in c) == list(range(n))           # every frame exactly once
    assert all(c == sorted(c) for c in chunks)                              # each chunk in time order
    if len(chunks) > 1:                                                     # each chunk spans the whole episode
        assert all(c[0] < len(chunks) and c[-1] >= n - len(chunks) for c in chunks)
    parts = [[f"x{i}" for i in c] for c in chunks]
    assert v.merge_chunks(chunks, parts) == [f"x{i}" for i in range(n)]


def test_label_claude_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "CHUNK_FRAMES", 4)
    monkeypatch.setattr(v, "episode_frames", _fake_frames)
    out = tmp_path / "k.json"
    chunks = v.chunk_indices(10)                                            # 3 chunks: 0,3,6,9 / 1,4,7 / 2,5,8
    resp = [_msg([_tool([OPTS[i] for i in idx], [TIMES[i] for i in idx])]) for idx in chunks]
    client = FakeClient(resp)
    v.label_claude(_cfg(), PROMPT, [1], str(out), client=client, ds=FakeDS({1: 300}))
    assert len(client.calls) == 3
    intro = client.calls[1]["messages"][0]["content"][0]["text"]
    assert intro == "You receive 3 frames, one every 3 seconds, covering the whole 10-second episode."
    assert client.calls[1]["messages"][0]["content"][1]["text"] == "t=1s"
    rows = pd.read_parquet(out.with_suffix(".frames.parquet"))
    assert rows.t_s.tolist() == TIMES and rows.stage.tolist() == OPTS
    assert json.loads(out.read_text())["_times"]["1"]["stage_starts_s"] == [2.0, 4.0, 5.0, 6.0, 7.0]


class FakeDS:
    def __init__(self, lengths):
        self.episodes = pd.DataFrame({"length": lengths}).rename_axis("episode_index")


def _fake_frames(ds, ep, cam, step_s, size):
    return [(t, Image.new("RGB", (64, 48), (int(t) * 20, 0, 0))) for t in TIMES]


def test_label_claude_writes_segments(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "episode_frames", _fake_frames)
    cfg = _cfg()
    names = list(cfg.stages.names)
    out = tmp_path / "claude.json"
    client = FakeClient([_msg([_tool(OPTS)]), _msg([_tool(N("BBCBDEFFFF"))]), _msg([], stop="refusal")])
    v.label_claude(cfg, PROMPT, [1, 2, 3], str(out), client=client, ds=FakeDS({1: 300, 2: 300, 3: 300}))
    d = json.loads(out.read_text())
    assert d["1"] == [names, [0, 120, 150, 180, 210], [120, 150, 180, 210, 240]]      # A frames -> first stage
    assert d["_times"]["1"] == {"start_s": 2.0, "stage_starts_s": [2.0, 4.0, 5.0, 6.0, 7.0], "done_s": 8.0,
                                "length": 300}
    assert d["2"][1][0] == 0 and d["2"][2][-1] == 300                     # no A, no G
    assert d["_status"] == {"1": "ok", "2": "repaired", "3": "failed_refusal"} and "3" not in d
    assert d["_usage"]["2"]["backward_labels"] == 1 and d["_usage"]["1"]["answered_by_model"] == v.CLAUDE_MODEL
    assert d["_meta"]["model"] == v.CLAUDE_MODEL and len(d["_meta"]["prompt_sha256"]) == 64
    assert set(v._segments(str(out))) == {1, 2}                            # readers skip "_" keys
    rows = pd.read_parquet(out.with_suffix(".frames.parquet"))
    assert len(rows) == 20 and rows.iloc[0].stage == "Not started" and rows.iloc[0].note == "note 0"
    assert rows.iloc[2].decoded == "Do first fold with both arms" and d["_meta"]["stages"] == ST
    assert set(rows.columns) == {"episode_index", "t_s", "frame_index", "stage", "decoded", "note"}


def test_cost_cap_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "episode_frames", _fake_frames)
    out = tmp_path / "c.json"
    expensive = _msg([_tool(OPTS)], usage=_usage(0, 100_000))              # $2.00
    client = FakeClient([expensive, expensive])
    v.label_claude(_cfg(), PROMPT, [1, 2], str(out), max_usd=2.1, max_tokens=1000, client=client,
                   ds=FakeDS({1: 300, 2: 300}))
    d = json.loads(out.read_text())
    assert d["_status"] == {"1": "ok", "2": "not_run_budget"} and len(client.calls) == 1
    assert d["_meta"]["spent_usd"] == pytest.approx(2.0)
    # per-call cap: with the default max_tokens the worst case of one call (~$3.2) is above the cap
    out2 = tmp_path / "c2.json"
    v.label_claude(_cfg(), PROMPT, [1, 2], str(out2), max_usd=2.1, client=FakeClient([]), ds=FakeDS({1: 300, 2: 300}))
    d = json.loads(out2.read_text())
    assert d["_status"] == {"1": "not_run_budget", "2": "not_run_budget"}
    assert "left under --max-usd" in d["_errors"]["1"]


def test_resume_and_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "episode_frames", _fake_frames)
    out, ds = tmp_path / "r.json", FakeDS({1: 300, 2: 300})
    v.label_claude(_cfg(), PROMPT, [1, 2], str(out), client=FakeClient([_msg([_tool(OPTS)]), _msg([], stop="refusal")]),
                   ds=ds)
    first = json.loads(out.read_text())["_meta"]["spent_usd"]
    client = FakeClient([_msg([_tool(OPTS)])])
    v.label_claude(_cfg(), PROMPT, [1, 2], str(out), client=client, ds=ds)
    d = json.loads(out.read_text())
    assert len(client.calls) == 1 and d["_status"] == {"1": "ok", "2": "ok"} and "2" not in d["_errors"]
    assert d["_meta"]["spent_usd"] == pytest.approx(first + 0.014) and len(d["_meta"]["runs"]) == 2
    assert sorted(pd.read_parquet(out.with_suffix(".frames.parquet")).episode_index.unique()) == [1, 2]
    with pytest.raises(ValueError, match="different settings"):
        v.label_claude(_cfg(), PROMPT, [1], str(out), effort="high", client=FakeClient([]), ds=ds)
    client = FakeClient([_msg([_tool(OPTS)]), _msg([_tool(OPTS)])])
    v.label_claude(_cfg(), PROMPT, [1, 2], str(out), overwrite=True, client=client, ds=ds)
    assert len(client.calls) == 2 and json.loads(out.read_text())["_meta"]["spent_usd"] == pytest.approx(0.028)


def test_score_claude(tmp_path):
    names = list(_cfg().stages.names)
    tm = {"start_s": 2.0, "stage_starts_s": [2.0, 4.0, 5.0, 6.0, 7.0], "done_s": 8.0, "length": 300}
    labels = {"_meta": {"model": v.CLAUDE_MODEL}, "_status": {"1": "ok", "2": "ok"}, "_times": {"1": tm, "2": tm},
              "_usage": {"1": {"cost_usd": 0.1}, "2": {"cost_usd": 0.2}}}
    lp = tmp_path / "l.json"
    lp.write_text(json.dumps(labels))
    gold = tmp_path / "g.json"
    gold.write_text(json.dumps({"_protocol": "x", "1": {"stages_s": [[0, 4], [4, 6], [6, 7], [7, 8], [8, 9]]},
                                "3": {"stages_s": [[0, 4], [4, 6], [6, 7], [7, 8], [8, 9999]]}}))
    hand = tmp_path / "h.json"
    hand.write_text(json.dumps({"_unclear": [], "2": [names, [0, 120, 150, 180, 210], [120, 150, 180, 210, 240]]}))
    done = tmp_path / "d.json"
    done.write_text(json.dumps({"done_s": {"1": 9}}))
    res = v.score_claude(_cfg(), str(lp), str(tmp_path / "rep"), str(gold), str(hand), str(done), review=False)
    e1, e2 = res["per_episode"]["1"], res["per_episode"]["2"]
    assert e1["reference"] == "test_gold_v3" and e2["reference"] == "hand_train_end"
    assert e1["accuracy_every_frame"] == pytest.approx(0.6) and e1["accuracy_excl_1s_of_change"] == 1.0
    assert e2["accuracy_every_frame"] == 1.0                                # A counts as the first stage
    assert e1["change_error_s"] == {names[1]: 0.0, names[2]: -1.0, names[3]: -1.0, names[4]: -1.0, "done": -1.0}
    sc = res["stage_changes"]["done"]
    assert sc["n"] == 2 and sc["median_abs_s"] == 0.5 and sc["within_1s"] == 1.0 and sc["within_0.5s"] == 0.5
    assert res["cost_usd"] == pytest.approx(0.3) and (tmp_path / "rep/summary.json").exists()
    g = json.loads(gold.read_text())
    assert v.reference_stages(3, g, {}, {}, names, 300)[2] == 300                # 9999 end -> episode length


def test_review_page(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "episode_frames", _fake_frames)
    cfg = _cfg()
    out = tmp_path / "claude.json"
    v.label_claude(cfg, PROMPT, [1], str(out), client=FakeClient([_msg([_tool(OPTS)])]), ds=FakeDS({1: 300}))
    gold = tmp_path / "g.json"
    gold.write_text(json.dumps({"1": {"stages_s": [[0, 4], [4, 6], [6, 7], [7, 8], [8, 9]]}}))
    done = tmp_path / "d.json"
    done.write_text(json.dumps({"done_s": {}}))
    v.score_claude(cfg, str(out), str(tmp_path / "rep"), str(gold), str(ROOT / "labels/hand_train_end.json"),
                   str(done), ds=FakeDS({1: 300}))
    page = (tmp_path / "rep/review.html").read_text()
    assert page.count("<figure") == 10 and page.count("class='bad'") == 4 and "note 3" in page
    assert len(list((tmp_path / "rep/frames/ep1").glob("*.jpg"))) == 10
    assert np.isfinite(json.loads((tmp_path / "rep/summary.json").read_text())["accuracy_every_frame"])
