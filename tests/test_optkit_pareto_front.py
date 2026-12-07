from tools.optkit.pareto_front import candidates, dominates, front


def pt(total, kl, dec, **kw):
    return {"total_gb": total, "kl": kl, "decode_1k": dec, **kw}


def test_dominance_and_front():
    a, b, c = pt(30, 0.05, 1.1), pt(31, 0.05, 1.1), pt(29, 0.06, 1.0)
    assert dominates(a, b) and not dominates(b, a) and not dominates(a, a)
    assert not dominates(a, c) and not dominates(c, a)
    assert front([a, b, c]) == [a, c]


def test_additive_candidates_and_built_override():
    F = lambda total, read, u=0: {"total_gb": total, "read_gb": read, "unfused_gdn_layers": u, "oqh_experts": 1}  # noqa: E731
    feats = {"base": F(35, 3.0), "ple": F(30, 3.0), "gdn": F(34.5, 2.5), "both": F(29.4, 2.5)}
    kl = {"base": 0.03, "ple": 0.04, "gdn": 0.035, "both": 0.05}
    spec = {"bases": [{"name": "B", "feature": "base", "built": [{"options": ["ple", "gdn"], "feature": "both"}],
                       "components": [{"options": [{"name": "ple", "feature": "ple"}]}, {"options": [{"name": "gdn", "feature": "gdn"}]}]}]}
    par = {"c": {"1k": 1.0, "8k": 1.0}, "p": 0.0, "q": 0.0}
    got = {tuple(c["options"]): c for c in candidates(spec, feats, kl, par, "base")}
    assert len(got) == 4 and got[()]["built"]  # the base itself is a built, measured candidate
    assert abs(got[("gdn",)]["total_gb"] - 34.5) < 1e-9 and got[("gdn",)]["decode_1k"] > 1.0
    assert abs(got[("gdn", "ple")]["total_gb"] - 29.4) < 1e-9 and got[("gdn", "ple")]["built"]  # measured, not 29.5 additive
    assert got[("gdn", "ple")]["kl"] == 0.05 and got[("ple",)]["basis"]["kl"].startswith("additive")


def test_tools_risk_takes_the_worst_option():
    from tools.optkit.pareto_front import tools_risk

    assert tools_risk([]) == "width-only"
    assert tools_risk([{"tools_risk": "untested"}, {}]) == "untested"
    assert tools_risk([{"tools_risk": "untested"}, {"tools_risk": "structure"}]) == "structure"
