"""mcns_nulls.online_rl.run on the cheapest possible config (tiny synthetic net, --no-cx equivalent,
short episodes) -- confirms the full online actor-critic loop runs end-to-end and writes a correct
per-episode CSV log, matching what scripts/12_online_rl.py relies on. Not a learning-quality test (that
needs real episode counts / real circuits, done manually per docs/PLAN_connectome_rl.md); this is the
fast, always-run correctness check.
"""
import csv

from mcns_nulls.online_rl import LOG_FIELDS, run


def test_run_writes_a_complete_log(tmp_path):
    log_path = tmp_path / "log.csv"
    logs = run("gym:CartPole-v1", episodes=4, k_steps=2, max_steps=10, use_cx_circuit=False,
               verbose=False, log_path=log_path)

    assert len(logs) == 4
    assert log_path.exists()
    with open(log_path) as f:
        rows = list(csv.DictReader(f))
    assert [r["episode"] for r in rows] == ["0", "1", "2", "3"]
    assert set(rows[0].keys()) == set(LOG_FIELDS)
    # cumulative_seconds is monotonically non-decreasing
    cumulative = [float(r["cumulative_seconds"]) for r in rows]
    assert cumulative == sorted(cumulative)
    # every logged episode actually ran (steps capped at max_steps, never 0)
    assert all(0 < float(r["steps"]) <= 10 for r in rows)
