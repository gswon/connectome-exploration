"""Export the recorded matched comparisons used by the public demo."""
import json

from export_three_cue_replay import PILOT, ROOT, SMOKE, load_trial
from serve_three_cue_demo import COMPARISONS, paired_result


def main():
    comparisons = {}
    for comparison, arms in COMPARISONS.items():
        for cue in ("loom", "female", "food"):
            results = []
            for graph, arm in arms:
                directory = PILOT if arm == "intact" else SMOKE
                suffix = "" if arm == "intact" else f"-{arm}"
                trial = f"{graph}-701-{cue}{suffix}"
                if not (directory / trial).is_dir():
                    break
                blank = f"{graph}-701-blank{suffix}"
                results.append(paired_result(load_trial(directory, trial), load_trial(directory, blank)))
            if len(results) == len(arms):
                comparisons[f"{comparison}/{cue}"] = [{"seed": 701, "arms": results}]
    directory = ROOT / "results/three_cue_fixed_food"
    arms = [paired_result(load_trial(directory, f"{graph}-701-food"),
                          load_trial(directory, f"{graph}-701-blank")) for graph in ("native", "global")]
    comparisons["fixed-food"] = {"cue": "food", "comparison": "wiring", "results": [{"seed": 701, "arms": arms}]}
    output = ROOT / "site/public/three-cue/demo-data.js"
    output.write_text("window.threeCueDemo = " + json.dumps(comparisons, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()
