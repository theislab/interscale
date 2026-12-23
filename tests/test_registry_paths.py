"""Results paths are derived from (dataset, task), not written out per pair.

The layout is ``<results_root>/<kind>/<dataset>/<task_dir>/``. These tests build their own
registry rather than reading ``config_files/registry.yaml``, which is gitignored and changes
with the experiments.
"""

import pytest
import yaml

from interscale.config.registry import load_registry, resolve_config_paths, results_dir

ROOT = "/results/revisions"

REGISTRY = {
    "base": "base.yaml",
    "results_root": f"{ROOT}/",
    "task_dirs": {"graph_clas": "graph_classification", "node_reg": "node_mask"},
    "datasets": {
        "melton25": {
            "config": "datasets/melton25.yaml",
            "tasks": {
                "graph_clas": {"task": "tasks/graph_clas.yaml", "overrides": {"dataset.prediction_obs": "condition"}},
                "node_reg": {"task": "tasks/node_reg.yaml"},
                # A task key with no entry in task_dirs falls back to the key itself.
                "node_odd": {"task": "tasks/node_reg.yaml"},
                # An explicit model.save must win over the derived one.
                "node_pinned": {"task": "tasks/node_reg.yaml", "overrides": {"model.save": "/elsewhere/"}},
            },
        }
    },
}


@pytest.fixture
def registry(tmp_path):
    path = tmp_path / "registry.yaml"
    path.write_text(yaml.safe_dump(REGISTRY))
    return load_registry(path)


def _model_save(registry, dataset, task):
    _, flat = resolve_config_paths(dataset, task, registry=registry)
    return dict(zip(flat[::2], flat[1::2], strict=False)).get("model.save")


def test_path_is_derived_from_the_pair(registry):
    assert _model_save(registry, "melton25", "graph_clas") == f"{ROOT}/models/melton25/graph_classification/"


def test_task_dirs_renames_the_reconstruction_arm(registry):
    # node_reg is masked reconstruction; the directory says what is masked, not "regression".
    assert _model_save(registry, "melton25", "node_reg") == f"{ROOT}/models/melton25/node_mask/"


def test_unmapped_task_key_falls_back_to_the_key(registry):
    assert _model_save(registry, "melton25", "node_odd") == f"{ROOT}/models/melton25/node_odd/"


def test_explicit_model_save_wins(registry):
    # This is how a sweep redirects its trials into _scratch/.
    assert _model_save(registry, "melton25", "node_pinned") == "/elsewhere/"


def test_trailing_slash_is_present(registry):
    # train/_training.py builds checkpoint paths by string concatenation:
    #   cfg.model.save + run_name + "model.ckpt"
    for task in ("graph_clas", "node_reg"):
        assert _model_save(registry, "melton25", task).endswith("/")


@pytest.mark.parametrize("kind", ["models", "figures", "_scratch"])
def test_every_tree_has_the_same_shape(registry, kind):
    assert results_dir(registry, "melton25", "node_reg", kind=kind) == f"{ROOT}/{kind}/melton25/node_mask/"


def test_no_results_root_leaves_model_save_to_the_config_files(tmp_path):
    bare = {k: v for k, v in REGISTRY.items() if k != "results_root"}
    path = tmp_path / "registry.yaml"
    path.write_text(yaml.safe_dump(bare))
    reg = load_registry(path)
    assert results_dir(reg, "melton25", "graph_clas") is None
    assert _model_save(reg, "melton25", "graph_clas") is None


def test_unknown_pair_is_rejected_before_a_path_is_built(registry):
    with pytest.raises(KeyError):
        results_dir(registry, "melton25", "no_such_task")
