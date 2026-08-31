"""End-to-end UI test (M12) using Streamlit's AppTest harness.

Runs app.py in-process (no browser), asserts it executes without exception,
that both models are selectable, and that the metrics rendered on screen match
metrics.json exactly (no hardcoded/fake numbers in the UI).
Run: python e2e_test.py
"""
import json
import os

from streamlit.testing.v1 import AppTest

HERE = os.path.dirname(__file__)


def main():
    with open(os.path.join(HERE, "metrics.json")) as f:
        metrics = json.load(f)

    at = AppTest.from_file(os.path.join(HERE, "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, f"App raised: {at.exception}"
    print("[M12] app.py ran with no exception (default = Model A).")

    # There should be a radio with both model options.
    radio = at.radio[0]
    assert set(radio.options) == {
        "Model A (unrestricted)", "Model B (max_depth=3)"
    }, radio.options
    print(f"[M12] model toggle options: {radio.options}")

    # Collect all rendered dataframes; the metric-comparison table must
    # contain both models' real accuracy values from metrics.json.
    rendered = "".join(
        json.dumps(df.value.to_dict()) for df in at.dataframe
    )
    for key, label in (("model_a", "Model A"), ("model_b", "Model B")):
        acc = metrics[key]["accuracy"]
        assert str(acc) in rendered, f"{label} accuracy {acc} not shown on screen"
    print("[M12] on-screen metric table matches metrics.json accuracies.")

    # Switch to Model B and re-run; must not raise.
    at.radio[0].set_value("Model B (max_depth=3)").run()
    assert not at.exception, f"App raised after switching to Model B: {at.exception}"
    print("[M12] switched to Model B; no exception. Toggle works.")

    print("[M12] PASS")


if __name__ == "__main__":
    main()
