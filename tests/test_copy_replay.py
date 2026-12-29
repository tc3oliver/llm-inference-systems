import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "research-threads/qwen4-mlxfast/scripts/copy_replay.py"
spec = importlib.util.spec_from_file_location("copy_replay", SCRIPT)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def test_replay_cycles_and_cost():
    output = list(range(100, 133))  # 33 tokens, the first from prefill
    mtp = replay.simulate(output, output, replay.NoCopy(), 2.0)
    assert (mtp["cycles"], mtp["tokens"], mtp["cost"]) == (16, 32, 16.0)
    copy = replay.simulate(output, output, replay.Oracle(2.0), 2.0)
    # 15 drafts + bonus twice, each a 16-row window.
    assert (copy["cycles"], copy["tokens"], copy["accepted"]) == (2, 32, 30)
    assert copy["cost"] == 2 * replay.WIDE_COST
    assert replay.splice([1, 2, 9, 9, 3, 4], [1, 2, 3, 4], 0, 4) == [1, 2, 3, 4]
