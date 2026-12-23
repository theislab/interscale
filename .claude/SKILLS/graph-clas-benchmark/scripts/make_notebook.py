"""Write the per-condition test-F1 notebook for one dataset's graph-classification benchmark.

    python make_notebook.py --dataset vannan25 --project vannan25 \
        --gcn <stage-2 sweep> --pcatransformer <stage-2 sweep> --interscale <stage-2 sweep> \
        --out <InterScale_reproducibility>/notebooks/vannan_25/graph_class_performance.ipynb

The notebook imports InterScale_reproducibility/src/graph_clas_figure.py, so the analysis code
lives in one tested place and the notebook only holds parameters, tables and the figure. Run it
inside the Apptainer container (nbformat, wandb, scipy are there).
"""

import argparse
from pathlib import Path

import nbformat as nbf

REPRO = "/home/icb/francesca.drummer/1-Projects/A3_InterScale/InterScale_reproducibility"


def build(args) -> nbf.NotebookNode:
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md(
            f"# {args.title}: graph classification, test F1 per condition\n\n"
            f"Three arms, each the stage-2 (seed-stability) sweep of its best stage-1 configurations, "
            f"wandb project `{args.project}`:\n\n"
            f"| arm | model | stage-2 sweep |\n|---|---|---|\n"
            f"| GCN | LocalModel | `{args.gcn}` |\n"
            f"| PCATransformer | GlobalModel + PCA | `{args.pcatransformer}` |\n"
            f"| InterScale | CombinedModel | `{args.interscale}` |\n\n"
            f"**Selection:** one configuration per arm, chosen on validation macro-F1 (`{args.rule}` over "
            f"seeds); the test metrics are not used to choose.\n"
            f"**Bars:** mean ± SD of that configuration's per-class test F1 over its seeds.\n"
            f"**Brackets:** Welch's two-sided t-test, InterScale vs each baseline per condition, over seeds, "
            f"uncorrected (ns p ≥ 0.05, * < 0.05, ** < 0.01, *** < 0.001)."
        ),
        code(
            "import sys\n"
            "from pathlib import Path\n\n"
            f'REPO = Path("{REPRO}")\n'
            "sys.path.insert(0, str(REPO))\n\n"
            "import matplotlib.pyplot as plt\n"
            "import pandas as pd\n\n"
            "from src.graph_clas_figure import (load_palette, load_stage2_runs, per_condition_f1,\n"
            "                                   plot_condition_f1, select_arms, welch_tests)"
        ),
        code(
            f'DATA = "{args.dataset}"\n'
            f'TITLE = "{args.title}"\n'
            f'PROJECT = "{args.project}"\n'
            "SWEEPS = {\n"
            f'    "GCN": "{args.gcn}",\n'
            f'    "PCATransformer": "{args.pcatransformer}",\n'
            f'    "InterScale": "{args.interscale}",\n'
            "}\n"
            f'RULE = "{args.rule}"  # "mean" (best mean val F1) or "stable" (best mean - SD)\n'
            f'FIG_DIR = REPO / "figures" / DATA / "graph_class"'
        ),
        md("## Runs\nFinished stage-2 runs per arm and configuration (`arm`), one row per seed."),
        code(
            "runs = load_stage2_runs(SWEEPS, project=PROJECT)\n"
            'runs.groupby(["model", "arm"]).seed.count().unstack(fill_value=0)'
        ),
        md("## Selected configuration per arm (validation only)"),
        code("chosen = select_arms(runs, rule=RULE)\nchosen.round(3)"),
        md("## Per-condition test F1 of the selected configurations"),
        code(
            "long = per_condition_f1(runs, chosen)\n"
            'long.groupby(["condition", "model"]).f1.agg(["mean", "std", "count"]).round(3)'
        ),
        md("## Welch t-tests (InterScale vs each baseline, per condition)"),
        code('tests = welch_tests(long, reference="InterScale")\ntests.round(4)'),
        md("## Figure"),
        code(
            "fig, ax = plot_condition_f1(long, tests, palette=load_palette(REPO), title=TITLE)\n"
            "FIG_DIR.mkdir(parents=True, exist_ok=True)\n"
            "for ext in (\"pdf\", \"png\"):\n"
            '    fig.savefig(FIG_DIR / f"test_f1_per_condition.{ext}", dpi=300, bbox_inches="tight")\n'
            "plt.show()"
        ),
        md(
            "## Reading the result\n\n"
            "- Each bar is n = the number of seeds of ONE configuration, so the error bar and the test show "
            "training randomness on this split, not how the result varies across patients or slides.\n"
            "- A per-class F1 rests on the test patients of that class; check how many there are in the "
            "dataset config before interpreting a class with few patients.\n"
            "- With n = 5 per arm a Welch t-test has little power: `ns` means no detectable difference, "
            "not equivalence."
        ),
    ]
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--title", default=None, help="figure title, e.g. 'Vannan et al., 2025'")
    p.add_argument("--project", required=True)
    p.add_argument("--gcn", required=True, help="stage-2 sweep id of the LocalModel arm")
    p.add_argument("--pcatransformer", required=True, help="stage-2 sweep id of the GlobalModel arm")
    p.add_argument("--interscale", required=True, help="stage-2 sweep id of the CombinedModel arm")
    p.add_argument("--rule", choices=["mean", "stable"], default="mean")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    args.title = args.title or args.dataset
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build(args), out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
