from datetime import date

from warehouse_agent.eval.scoring import answer_contains, results_match


def test_extra_columns_and_order_insensitive():
    assert results_match(["region"], [("APAC",), ("EMEA",)], ["region", "pct"], [("emea", 1.0), ("APAC", 2.0)])


def test_ordered_when_required():
    g = (["p", "s"], [("a", 3.0), ("b", 2.0)])
    assert results_match(*g, ["p", "s"], [("a", 3.0), ("b", 2.0)], ordered=True)
    assert not results_match(*g, ["p", "s"], [("b", 2.0), ("a", 3.0)], ordered=True)


def test_numeric_tolerance_and_percent_scaling():
    assert results_match(["x"], [(25.23,)], ["y"], [(25.2304,)])
    assert results_match(["x"], [(25.23,)], ["y"], [(0.2523,)])
    assert not results_match(["x"], [(25.23,)], ["y"], [(26.0,)])


def test_row_count_must_match_and_compare_subset():
    assert not results_match(["x"], [(1,)], ["x"], [(1,), (2,)])
    assert results_match(["name", "v"], [("Austin", 10.0)], ["store"], [("Austin",)], compare=["name"])
    assert results_match(["d"], [(date(2025, 1, 1),)], ["d"], [("2025-01-01",)])


def test_answer_contains():
    assert answer_contains("Gold members get a 30-day window", ["30"])
    assert answer_contains("It costs 5000 USD", ["5,000|5000"])
    assert not answer_contains("April and May", ["April", "May", "June"])
