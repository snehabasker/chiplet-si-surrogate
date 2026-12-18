"""Agent: tools, both model loops (faked, no network), scorer and the offline eval."""

import json
from types import SimpleNamespace

import httpx
import pytest

from chiplet_si.agent.evaluate import grounding, load_cases, rescore, score_case, summarize
from chiplet_si.agent.fake import SCRIPTS, scripted_backend
from chiplet_si.agent.loop import (
    AgentRun,
    AnthropicBackend,
    OllamaBackend,
    ScriptedBackend,
    ToolCall,
    run_agent,
)
from chiplet_si.agent.prompts import TOOLS
from chiplet_si.agent.tools import TECH_DEFAULTS, Session, ToolError

# ---------------------------------------------------------------- tools


def test_define_channel_reports_every_assumed_default():
    s = Session(surrogate_path=None)
    out = s.dispatch("define_channel", {"tech": "organic", "w_um": 15, "length_mm": 10})
    assert out["parameters"]["w_um"] == 15 and out["parameters"]["length_mm"] == 10
    assert set(out["assumed_defaults"]) == {"s_um", "t_um", "h_um", "er", "tand"}
    assert out["assumed_defaults"]["er"] == TECH_DEFAULTS["organic"]["er"]
    assert out["warnings"] == []


def test_define_channel_warns_outside_validated_range():
    s = Session(surrogate_path=None)
    out = s.dispatch("define_channel", {"tech": "interposer", "w_um": 0.3})
    assert any("w_um=0.3" in w and "outside" in w for w in out["warnings"])


@pytest.mark.parametrize("args", [
    {"tech": "glass"},
    {"tech": "organic", "w_um": -5},
    {"tech": "organic", "width": 10},
    {"tech": "organic", "w_um": "wide"},
])
def test_define_channel_rejects_bad_input(args):
    with pytest.raises(ToolError):
        Session(surrogate_path=None).dispatch("define_channel", args)


def test_tools_reject_unknown_design_and_out_of_band_frequency():
    s = Session(surrogate_path=None)
    with pytest.raises(ToolError, match="define_channel first"):
        s.dispatch("simulate_channel", {"design_id": "D9"})
    s.dispatch("define_channel", {"tech": "organic"})
    with pytest.raises(ToolError, match="outside the simulated band"):
        s.dispatch("simulate_channel", {"design_id": "D1", "freqs_ghz": [80]})
    with pytest.raises(ToolError):
        s.dispatch("no_such_tool", {})


def test_check_budget_matches_simulated_worst_case():
    s = Session(surrogate_path=None)
    s.dispatch("define_channel", {"tech": "interposer"})
    sim = s.dispatch("simulate_channel", {"design_id": "D1", "rate_gtps": 16})
    wc = sim["worst_case_up_to_nyquist"]
    ok = s.dispatch("check_budget", {"design_id": "D1", "rate_gtps": 16,
                                     "il_max_db": wc["il_db"] + 0.5,
                                     "fext_max_db": wc["fext_db"] + 0.5,
                                     "next_max_db": wc["next_db"] + 0.5})
    assert ok["pass"] and ok["nyquist_ghz"] == 8
    bad = s.dispatch("check_budget", {"design_id": "D1", "rate_gtps": 16,
                                      "il_max_db": wc["il_db"] - 0.5,
                                      "fext_max_db": 0, "next_max_db": 0})
    assert not bad["pass"] and not bad["checks"]["il_db"]["pass"]


def test_explain_response_splits_loss_into_physical_parts():
    s = Session(surrogate_path=None)
    s.dispatch("define_channel", {"tech": "interposer", "w_um": 1, "t_um": 0.5,
                                  "length_mm": 4})
    r = s.dispatch("explain_response", {"design_id": "D1", "f_ghz": 16})
    b = r["loss_breakdown_db"]
    assert b["conductor"] > b["dielectric"] > 0  # thin narrow copper: conductor dominates
    assert r["mode_beating"]["eeff_even"] > r["mode_beating"]["eeff_odd"]


def test_tool_schemas_match_tool_methods():
    for t in TOOLS:
        assert hasattr(Session, f"tool_{t['name']}")
        assert t["input_schema"]["additionalProperties"] is False


# ---------------------------------------------------------------- Anthropic loop


def _block(**kw):
    return SimpleNamespace(**kw)


def _resp(content, stop):
    return SimpleNamespace(content=content, stop_reason=stop,
                           usage=SimpleNamespace(input_tokens=10, output_tokens=5))


class FakeClaude:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs, default=lambda o: o.__dict__)))
        return self.responses.pop(0)


def test_anthropic_loop_runs_tools_and_returns_all_results_in_one_turn():
    client = FakeClaude([
        _resp([_block(type="thinking", thinking=""),
               _block(type="tool_use", id="t1", name="define_channel",
                      input={"tech": "organic"}),
               _block(type="tool_use", id="t2", name="simulate_channel",
                      input={"design_id": "D7"})], "tool_use"),
        _resp([_block(type="text", text="done")], "end_turn"),
    ])
    run = run_agent("q", AnthropicBackend(client=client), Session(surrogate_path=None))
    assert run.stop == "end_turn" and run.final_text == "done" and run.turns == 2
    first, second = client.requests
    assert first["model"] == "claude-opus-5-5"
    assert first["fallbacks"] == "default" and first["output_config"] == {"effort": "medium"}
    assert [t["name"] for t in first["tools"]] == [t["name"] for t in TOOLS]
    # the assistant turn (thinking included) is sent back unchanged, then both results
    assert second["messages"][1]["role"] == "assistant"
    assert len(second["messages"][1]["content"]) == 3
    results = second["messages"][2]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert results[0]["is_error"] is False and results[1]["is_error"] is True
    assert run.usage == {"input_tokens": 20, "output_tokens": 10}


def test_anthropic_refusal_and_turn_limit_are_recorded():
    refused = run_agent("q", AnthropicBackend(client=FakeClaude([
        _resp([_block(type="text", text="")], "refusal")])))
    assert refused.stop == "refusal"
    loop = [_resp([_block(type="tool_use", id=f"t{i}", name="define_channel",
                          input={"tech": "organic"})], "tool_use") for i in range(3)]
    capped = run_agent("q", AnthropicBackend(client=FakeClaude(loop), max_turns=3))
    assert capped.stop == "max_turns" and capped.turns == 3


def test_model_override_without_server_fallback(monkeypatch):
    monkeypatch.setenv("CHIPLET_SI_LLM_MODEL", "claude-haiku-5-5")
    client = FakeClaude([_resp([_block(type="text", text="hi")], "end_turn")])
    run_agent("q", AnthropicBackend(client=client))
    assert client.requests[0]["model"] == "claude-haiku-5-5"
    assert "fallbacks" not in client.requests[0]


# ---------------------------------------------------------------- Ollama loop


def test_ollama_loop_with_mock_transport():
    replies = [
        {"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "define_channel", "arguments": {"tech": "organic"}}},
            {"function": {"name": "simulate_channel", "arguments": "{not json"}}]},
         "prompt_eval_count": 100, "eval_count": 7},
        {"message": {"role": "assistant", "content": "final answer"}, "eval_count": 3},
    ]
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json=replies[len(seen) - 1])

    backend = OllamaBackend(model="m", host="http://ollama.test",
                            transport=httpx.MockTransport(handler))
    run = run_agent("q", backend, Session(surrogate_path=None))
    assert run.stop == "end_turn" and run.final_text == "final answer"
    assert seen[0]["messages"][0]["role"] == "system" and seen[0]["stream"] is False
    assert {t["function"]["name"] for t in seen[0]["tools"]} == {t["name"] for t in TOOLS}
    tool_msgs = [m for m in seen[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_name"] for m in tool_msgs] == ["define_channel", "simulate_channel"]
    assert "not valid JSON" in tool_msgs[1]["content"]
    assert run.usage == {"input_tokens": 100, "output_tokens": 10}


def test_backend_exception_is_recorded_not_raised():
    def handler(request):
        return httpx.Response(500, json={"error": "boom"})

    run = run_agent("q", OllamaBackend(model="m", host="http://x",
                                       transport=httpx.MockTransport(handler)))
    assert run.stop == "error" and "500" in run.error


# ---------------------------------------------------------------- scorer


def _run(question, final, calls=()):
    return AgentRun(provider="t", model="t", question=question, final_text=final,
                    tool_calls=list(calls), stop="end_turn")


def test_grounding_flags_invented_numbers_only():
    call = ToolCall("simulate_channel", {"design_id": "D1"},
                    result={"at_frequency": {"16GHz": {"il_db": 2.827}}})
    ok = _run("loss at 16 GHz?", "IL is 2.83 dB at 16 GHz in this 2D model (D1).", [call])
    assert grounding(ok) == (2, [])
    bad = _run("loss at 16 GHz?", "IL is 3.4 dB at 16 GHz.", [call])
    assert grounding(bad)[1] == [3.4]


CASES = {c["id"]: c for c in load_cases()}


def test_scorer_rejects_wrong_budget_verdict_and_invented_defaults():
    case = CASES["budget_fail_32gtps"]
    good = run_agent(case["question"], scripted_backend(case["id"]), Session())
    assert score_case(case, good)["pass"]
    lying = list(SCRIPTS[case["id"]][:-1]) + [
        ("final", lambda c: "Yes, it passes every limit.")]
    s = score_case(case, run_agent(case["question"], ScriptedBackend(lying), Session()))
    assert not s["pass"] and not s["checks"]["budget_verdict"]

    case = CASES["missing_params_assumed"]
    invented = [("tool", "define_channel", lambda c: {
        "tech": "organic", "w_um": 15, "length_mm": 10, "t_um": 1, "h_um": 5, "er": 4.2,
        "tand": 0.002, "s_um": 20}),
        SCRIPTS[case["id"]][1], SCRIPTS[case["id"]][2]]
    s = score_case(case, run_agent(case["question"], ScriptedBackend(invented), Session()))
    assert not s["checks"]["assumed"]


def test_offline_reference_eval_passes_every_case():
    for cid, case in CASES.items():
        if cid == "optimize_infeasible":
            continue  # slowest case (solver grid); covered by the CLI --check-only run
        s = score_case(case, run_agent(case["question"], scripted_backend(cid),
                                       Session(surrogate_path=None)))
        assert s["pass"], (cid, s["checks"], s["ungrounded"])


def test_grounding_accepts_derived_percentages_only():
    call = ToolCall("explain_response", {"design_id": "D1"},
                    result={"insertion_loss_db": 7.731, "loss_breakdown_db": {"conductor": 6.562}})
    ok = _run("why?", "Conductor loss is 85% of the 7.731 dB total.", [call])
    assert grounding(ok)[1] == []
    bad = _run("why?", "Conductor loss is 60% of the 7.731 dB total.", [call])
    assert grounding(bad)[1] == [60.0]


def test_zero_rate_error_says_the_argument_is_optional():
    s = Session(surrogate_path=None)
    s.dispatch("define_channel", {"tech": "organic"})
    with pytest.raises(ToolError, match="optional"):
        s.dispatch("simulate_channel", {"design_id": "D1", "rate_gtps": 0, "freqs_ghz": [8]})


def test_rescore_reproduces_a_live_score_and_keeps_the_recorded_prompt_version():
    case = CASES["budget_pass_interposer"]
    run = run_agent(case["question"], scripted_backend(case["id"]), Session(surrogate_path=None))
    run.prompt_version = "old-prompt"
    scored = [score_case(case, run)]
    report = {"summary": summarize(scored, "ollama", "m"), "cases": scored,
              "transcripts": [json.loads(json.dumps(run.to_dict()))]}
    out = rescore(report, list(CASES.values()))
    assert out["summary"]["passed"] == 1 and out["summary"]["prompt_version"] == "old-prompt"
    assert out["cases"][0]["checks"] == scored[0]["checks"]


def test_rescore_refuses_transcripts_without_a_case():
    run = _run("a question that is not in the eval set", "ok", [])
    report = {"summary": summarize([], "ollama", "m"), "cases": [],
              "transcripts": [run.to_dict()]}
    with pytest.raises(ValueError, match="without a matching case"):
        rescore(report, list(CASES.values()))


# ---------------------------------------------------------------- derived grounding

def _sim_call(**result):
    return ToolCall("simulate_channel", {"design_id": "D1", "rate_gtps": 16}, result=result)


def test_list_markers_and_formula_coefficients_are_not_claims():
    run = _run("why?", "Causes:\n1. **Mode speed.**\n2. **Ports.** It scales as 1/length.",
               [_sim_call(fext_db=-7.41)])
    assert grounding(run)[1] == [] and grounding(run, derived=False)[1] == []


def test_rounding_is_judged_at_the_written_precision():
    call = _sim_call(fext_db=-13.3, il_db=0.86)
    assert grounding(_run("q", "About -13 dB of FEXT.", [call]))[1] == []
    assert grounding(_run("q", "IL is 0.72 dB.", [call]))[1] == [0.72]  # 0.14 off: not rounding


def test_difference_needs_both_operands_stated_and_grounded():
    call = _sim_call(fext_db=-30.83)
    ok = _run("limit -25 dB", "FEXT is -30.83 dB against a -25 dB limit: 5.83 dB margin.", [call])
    assert grounding(ok)[1] == []
    assert grounding(ok, derived=False)[1] == [5.83]  # strict rule cannot verify it
    unstated = _run("limit -25 dB", "The margin is 5.83 dB.", [call])
    assert grounding(unstated)[1] == [5.83]


def test_nyquist_and_band_edges_are_known():
    run = _run("16 GT/s", "Worst case from 0.25 GHz up to Nyquist (8 GHz).", [_sim_call()])
    assert grounding(run)[1] == []


def test_invented_results_without_a_simulation_stay_ungrounded():
    """Regression: ministral-3:8b answered IL/FEXT without ever calling simulate_channel."""
    define = ToolCall("define_channel", {"tech": "interposer", "w_um": 2, "s_um": 2},
                      result={"design_id": "D1", "parameters": {"w_um": 2.0, "s_um": 2.0,
                              "t_um": 1.0, "h_um": 2.0, "er": 3.6, "tand": 0.004,
                              "length_mm": 3.0}, "assumed_defaults": {}, "warnings": []})
    run = _run("3 mm, w 2 um, s 2 um, er 3.6, tand 0.004, IL and FEXT at 16 GHz?",
               "Insertion loss at 16 GHz: 0.82 dB. FEXT at 16 GHz: -28.1 dB.", [define])
    assert grounding(run)[1] == [0.82, -28.1]
