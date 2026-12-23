"""Bridge the two graph_clas sweeps: stage-1 search -> stage-2 seed-stability arms -> ranking.

    python scripts/sweep_stability.py propose   --dataset chen22 --sweep_id <stage-1 id> [--top_k 8]
    python scripts/sweep_stability.py summarize --dataset chen22 --sweep_id <stage-2 id> [--csv out.csv]

Per dataset it reads ``config_files/sweeps/hyperparameters_<dataset>.yaml`` (stage 1) and
``config_files/sweeps/stability_<dataset>.yaml`` (stage-2 template).

``propose`` reads the finished stage-1 trials, keeps the top-k distinct configurations by
val_f1_macro, and writes them as arms of a copy of the stage-2 template,
``stability_<dataset>_candidates.yaml``.

``summarize`` groups the stage-2 runs by arm and reports mean / std / min of val_f1_macro over
seeds (plus test_f1_macro, for reference only), then names the best-mean and the most stable
(highest mean - std) configuration.

Needs network access to api.wandb.ai and credentials in ~/.netrc.
"""

import argparse
import math
import statistics
from pathlib import Path

import wandb
import yaml

REPO = Path(__file__).resolve().parents[1]
SWEEPS = REPO / "config_files/sweeps"

METRIC = "val_f1_macro"
TEST_METRIC = "test_f1_macro"
# Tie-breaker for propose. A validation split with few patients saturates val_f1_macro: on
# vannan25, 41 of 48 CombinedModel trials tie at 0.9889, so ranking on F1 alone picks whichever
# tied trial wandb lists first. Lower val_loss ranks first among equal F1.
TIE_METRIC = "val_loss"


def _sweep_runs(sweep_id, project, entity):
    api = wandb.Api()
    sweep = api.sweep(f"{entity or api.default_entity}/{project}/{sweep_id}")
    return [r for r in sweep.runs if r.state == "finished" and METRIC in r.summary]


def _paths(dataset):
    """Stage-1 yaml, stage-2 template and stage-2 output for ``dataset``."""
    paths = (
        SWEEPS / f"hyperparameters_{dataset}.yaml",
        SWEEPS / f"stability_{dataset}.yaml",
        SWEEPS / f"stability_{dataset}_candidates.yaml",
    )
    for p in paths[:2]:
        if not p.exists():
            raise SystemExit(f"{p} not found -- is '{dataset}' a dataset with a two-stage graph_clas sweep?")
    return paths


def _search_keys(stage1_yaml):
    """The stage-1 search axes, i.e. what a candidate arm has to pin."""
    params = yaml.safe_load(stage1_yaml.read_text())["sweep_config"]["parameters"]
    # Single-valued entries are overrides, not part of what distinguishes a candidate.
    return [k for k, v in params.items() if len(v.get("values", [])) > 1]


def propose(args):
    stage1_yaml, stage2_template, stage2_out = _paths(args.dataset)
    keys = _search_keys(stage1_yaml)
    runs = sorted(
        _sweep_runs(args.sweep_id, args.project, args.entity),
        key=lambda r: (-r.summary[METRIC], r.summary.get(TIE_METRIC, math.inf)),
    )
    if not runs:
        raise SystemExit(f"no finished runs with {METRIC} in sweep {args.sweep_id}")

    # One stage-1 yaml can serve several model types: config/sweep.py drops the parameters a
    # model type has no component for, so a LocalModel sweep's runs carry no
    # model.global_component.* values at all. Keep only the keys this sweep actually varied,
    # or run.config[k] below raises KeyError on exactly those shared-file arms.
    varied = [k for k in keys if all(k in r.config for r in runs)]
    if dropped := [k for k in keys if k not in varied]:
        print(f"not varied by this sweep (model type has no such component), ignoring: {', '.join(dropped)}")
    keys = varied

    template = yaml.safe_load(stage2_template.read_text())
    arms = dict(template["arms"])
    # The baseline arm must pin exactly the keys a candidate pins, or load_arms rejects the file.
    # It is written for the widest model type, so trim it to this sweep's keys the same way.
    expected = set(keys) | {"dataset.name"}
    if missing := sorted(expected - set(arms["baseline"])):
        raise SystemExit(
            f"baseline arm in {stage2_template.name} is out of sync with {stage1_yaml.name}: missing {missing}"
        )
    arms["baseline"] = {k: v for k, v in arms["baseline"].items() if k in expected}

    seen = {tuple(arms["baseline"][k] for k in keys)}
    picked = []
    for run in runs:
        values = tuple(run.config[k] for k in keys)
        # Random search can draw the same configuration twice; one arm per configuration.
        if values in seen:
            continue
        seen.add(values)
        picked.append((run, values))
        if len(picked) == args.top_k:
            break

    for rank, (run, values) in enumerate(picked, start=1):
        name = f"cand{rank:02d}"
        # Prefixed like the baseline's name (e.g. Chen22_baseline -> Chen22_cand01), so each arm
        # keeps its own checkpoint prefix.
        prefix = arms["baseline"]["dataset.name"].rsplit("_", 1)[0]
        arms[name] = {"dataset.name": f"{prefix}_{name}", **dict(zip(keys, values, strict=True))}
        print(
            f"{name}: {METRIC}={run.summary[METRIC]:.4f} {TIE_METRIC}={run.summary.get(TIE_METRIC, math.nan):.4f}"
            f"  (stage-1 run {run.id}, {run.name})"
        )

    template["arms"] = arms
    template["sweep_config"]["parameters"]["arm"]["values"] = list(arms)

    header = (
        f"# GENERATED by scripts/sweep_stability.py from stage-1 sweep {args.sweep_id}\n"
        f"# (top {len(picked)} distinct configurations by {METRIC}, ties broken by lower {TIE_METRIC},\n"
        f"# plus baseline).\n"
        f"# See {stage2_template.relative_to(REPO)} for how to run and read it. Do not edit by hand.\n\n"
    )
    out = Path(args.out) if args.out else stage2_out
    out.write_text(header + yaml.safe_dump(template, sort_keys=False))
    n_seeds = len(template["sweep_config"]["parameters"]["optim.seed"]["values"])
    print(f"\nwrote {out} -- {len(arms)} arms x {n_seeds} seeds = {len(arms) * n_seeds} runs")


def _stats(xs):
    mean = statistics.fmean(xs)
    std = statistics.stdev(xs) if len(xs) > 1 else math.nan
    return mean, std


def summarize(args):
    by_arm = {}
    for run in _sweep_runs(args.sweep_id, args.project, args.entity):
        by_arm.setdefault(run.config["arm"], []).append(run)

    rows = []
    for arm, runs in by_arm.items():
        val = [r.summary[METRIC] for r in runs]
        test = [r.summary[TEST_METRIC] for r in runs if TEST_METRIC in r.summary]
        mean, std = _stats(val)
        test_mean, test_std = _stats(test) if test else (math.nan, math.nan)
        rows.append(
            {
                "arm": arm,
                "n_seeds": len(val),
                f"{METRIC}_mean": mean,
                f"{METRIC}_std": std,
                f"{METRIC}_min": min(val),
                "stability_score": mean - std,
                f"{TEST_METRIC}_mean": test_mean,
                f"{TEST_METRIC}_std": test_std,
            }
        )
    if not rows:
        raise SystemExit(f"no finished runs with {METRIC} in sweep {args.sweep_id}")

    rows.sort(key=lambda r: r["stability_score"], reverse=True)
    cols = list(rows[0])
    print("  ".join(f"{c:>18}" for c in cols))
    for r in rows:
        print("  ".join(f"{v:>18.4f}" if isinstance(v, float) else f"{v!s:>18}" for v in r.values()))

    expected = max(r["n_seeds"] for r in rows)
    incomplete = [r["arm"] for r in rows if r["n_seeds"] < expected]
    if incomplete:
        print(f"\nWARNING: fewer than {expected} finished seeds for {incomplete}; their std is less reliable.")

    best = max(rows, key=lambda r: r[f"{METRIC}_mean"])
    stable = rows[0]
    print(
        f"\nbest performance : {best['arm']}  ({METRIC} {best[f'{METRIC}_mean']:.4f} +/- {best[f'{METRIC}_std']:.4f})"
    )
    print(
        f"most stable      : {stable['arm']}  ({METRIC} {stable[f'{METRIC}_mean']:.4f} +/- "
        f"{stable[f'{METRIC}_std']:.4f}, mean - std = {stable['stability_score']:.4f})"
    )

    if args.csv:
        import csv

        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.csv}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("propose", propose), ("summarize", summarize)):
        p = sub.add_parser(name)
        p.set_defaults(func=func)
        p.add_argument("--dataset", required=True, help="e.g. chen22, damond19")
        p.add_argument("--sweep_id", required=True)
        # main_sweep.py's --sweep_project default; scripts/run.sh does not override it.
        p.add_argument("--project", default="InterScale_hyperparameter_sweep")
        p.add_argument("--entity", default=None, help="wandb entity (default: your default entity).")
    sub.choices["propose"].add_argument("--top_k", type=int, default=8)
    sub.choices["propose"].add_argument(
        "--out", default=None, help="default: config_files/sweeps/stability_<dataset>_candidates.yaml"
    )
    sub.choices["summarize"].add_argument("--csv", default=None)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
