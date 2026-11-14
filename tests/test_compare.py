"""Paired comparison helpers. No network."""


def test_sign_test_matches_report_6():
    from lab.agents.compare import sign_test

    assert abs(sign_test(26, 18) - 0.291) < 0.005    # ReAct vs SingleRAG EM: p ≈ 0.3
    assert sign_test(0, 0) == 1.0 and sign_test(5, 5) == 1.0
