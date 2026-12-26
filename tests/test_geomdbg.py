from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from geomdbg import __version__
from geomdbg.diff import GateThresholds, diff_runs, load_threshold_overrides
from geomdbg.diff_report import render_json_report, render_markdown_report, summarize_diffs
from geomdbg.probes.ablation import (
    AblationResult,
    serialize_ablation_result,
)
from geomdbg.probes.subspaces import IncrementalSubspaceSketch, subspace_drift
from geomdbg.provenance import build_run_manifest, compatibility_warnings, sha256_file
from geomdbg.store.reader import TraceReader
from geomdbg.store.writer import TraceWriter


def test_store_roundtrip_and_diff(tmp_path):
    rng = np.random.default_rng(7)
    ref_dir = tmp_path / "ref"
    cand_dir = tmp_path / "cand"

    v_ref = rng.standard_normal(64).astype(np.float32)
    v_cand = (v_ref + 0.02 * rng.standard_normal(64)).astype(np.float32)

    with TraceWriter(ref_dir, "run_ref", {"dtype": "float32"}) as w:
        w.write_record("baseline", "p1", "model.layers.0.mlp", "pooled_mean", {"l2_norm_ratio": 1.0}, v_ref)

    with TraceWriter(cand_dir, "run_cand", {"dtype": "float32"}) as w:
        w.write_record("baseline", "p1", "model.layers.0.mlp", "pooled_mean", {"l2_norm_ratio": 1.01}, v_cand)

    with TraceReader(ref_dir) as r_ref, TraceReader(cand_dir) as r_cand:
        diffs = diff_runs(r_ref, r_cand, thresholds=GateThresholds(max_cosine_drift=0.25))
        assert len(diffs) == 1
        assert diffs[0].flags == []
        assert diffs[0].tensor_cosine_distance is not None
        assert diffs[0].tensor_cosine_distance < 0.05


def test_streaming_subspace_and_drift():
    rng = np.random.default_rng(123)
    sketch_a = IncrementalSubspaceSketch("layer.0", rank=2, centered=True)
    sketch_b = IncrementalSubspaceSketch("layer.0", rank=2, centered=True)

    for _ in range(8):
        batch = rng.standard_normal((16, 32)).astype(np.float32)
        sketch_a.update(batch)
        sketch_b.update(batch + 0.01 * rng.standard_normal((16, 32)).astype(np.float32))

    basis_a = sketch_a.extract()
    basis_b = sketch_b.extract()
    drift = subspace_drift(basis_a.basis, basis_b.basis)
    assert drift["chordal_drift_norm"] < 0.5


def test_intervention_capture_records_modified_module_output():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from geomdbg.adapters.hf_torch import HuggingFaceTorchAdapter
    from geomdbg.types import Intervention

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Identity()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def forward(self, input_ids, attention_mask=None):
            hidden = self.layer(input_ids.float().unsqueeze(-1))
            logits = torch.cat((hidden, -hidden), dim=-1) * self.weight
            return SimpleNamespace(logits=logits)

    class TinyTokenizer:
        padding_side = "right"
        eos_token_id = None

        def __call__(self, texts, **kwargs):
            if isinstance(texts, str):
                input_ids = torch.tensor([[1] if texts == "prompt" else [1, 0]])
                return SimpleNamespace(input_ids=input_ids)
            input_ids = torch.tensor([[1, 2] for _ in texts])
            return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

    adapter = HuggingFaceTorchAdapter(TinyModel(), TinyTokenizer(), run_id="test")
    intervention = Intervention(kind="scale_layer", target="layer", params={"scale": 0.0})
    base_traces = adapter.capture_batch(
        prompts=[("p1", "test")],
        targets=["layer"],
        mode="last_token",
    )
    abl_traces = adapter.capture_batch(
        prompts=[("p1", "test")],
        targets=["layer"],
        mode="last_token",
        intervention=intervention,
    )

    assert not np.array_equal(
        base_traces[0].activations[intervention.target],
        abl_traces[0].activations[intervention.target],
    )
    np.testing.assert_array_equal(
        abl_traces[0].activations[intervention.target],
        np.array([0.0], dtype=np.float32),
    )

    pairs = [("item1", "prompt", " completion")]
    base_score = adapter.score_pairs(pairs)
    abl_score = adapter.score_pairs(pairs, intervention=intervention)
    assert abl_score["item1"] < base_score["item1"]


def test_rank_one_zero_projection_and_multi_target_layer_capture():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from geomdbg.adapters.hf_torch import HuggingFaceTorchAdapter
    from geomdbg.types import Intervention

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])
            self.weight = torch.nn.Parameter(torch.ones(()))

        def forward(self, input_ids, attention_mask=None):
            values = input_ids.float()
            hidden = torch.stack((values, 2 * values), dim=-1)
            for layer in self.model.layers:
                hidden = layer(hidden)
            logits = torch.cat((hidden[..., :1], -hidden[..., :1]), dim=-1) * self.weight
            return SimpleNamespace(logits=logits)

    class TinyTokenizer:
        padding_side = "right"
        eos_token_id = None

        def __call__(self, texts, **kwargs):
            input_ids = torch.tensor([[1, 2] for _ in texts])
            return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

    adapter = HuggingFaceTorchAdapter(TinyModel(), TinyTokenizer(), run_id="test")
    targets = ["model.layers.0", "model.layers.1", "model.layers.2"]
    basis = np.array([[1.0], [1.0]], dtype=np.float32) / np.sqrt(2.0)
    intervention = Intervention(
        kind="zero_proj",
        target="model.layers.1",
        params={"basis": basis},
    )
    base_trace = adapter.capture_batch(
        prompts=[("p1", "test")],
        targets=targets,
        mode="last_token",
    )[0]
    ablated_trace = adapter.capture_batch(
        prompts=[("p1", "test")],
        targets=targets,
        mode="last_token",
        intervention=intervention,
    )[0]

    np.testing.assert_array_equal(
        ablated_trace.activations["model.layers.0"],
        base_trace.activations["model.layers.0"],
    )
    assert not np.allclose(
        ablated_trace.activations["model.layers.2"],
        base_trace.activations["model.layers.2"],
    )
    assert abs(float(np.dot(ablated_trace.activations[intervention.target], basis[:, 0]))) < 1e-5


def test_provenance_manifest_fields_and_compatibility_warnings(tmp_path):
    prompts_path = tmp_path / "prompts.jsonl"
    prompts_path.write_text('{"prompt_id":"p1","prompt":"hello"}\n', encoding="utf-8")
    model = SimpleNamespace(config=SimpleNamespace(_commit_hash="resolved-revision"))
    tokenizer = SimpleNamespace(
        name_or_path="test-tokenizer",
        padding_side="left",
        init_kwargs={},
    )
    manifest = build_run_manifest(
        model_id="test-model",
        model=model,
        tokenizer=tokenizer,
        max_length=64,
        dtype="bfloat16",
        targets=["layer.0.mlp"],
        capture_mode="last_token",
        prompts_sha256=sha256_file(prompts_path),
        torch_version="2.1.0",
    )

    run_dir = tmp_path / "run"
    with TraceWriter(run_dir, "run-1", manifest):
        pass
    with TraceReader(run_dir) as reader:
        recorded = reader.read_manifest()

    assert recorded["model_id"] == "test-model"
    assert recorded["model_revision"] == "resolved-revision"
    assert recorded["tokenizer_name_or_path"] == "test-tokenizer"
    assert recorded["padding_side"] == "left"
    assert recorded["max_length"] == 64
    assert recorded["dtype"] == "bfloat16"
    assert recorded["targets"] == ["layer.0.mlp"]
    assert recorded["capture_mode"] == "last_token"
    assert recorded["prompts_sha256"] == sha256_file(prompts_path)
    assert recorded["geomdbg_version"] == __version__
    assert recorded["torch_version"] == "2.1.0"

    candidate = {
        **recorded,
        "capture_mode": "pooled_mean",
        "padding_side": "right",
        "max_length": 128,
        "prompts_sha256": "different-hash",
    }
    warnings = compatibility_warnings(recorded, candidate)
    assert len(warnings) == 4
    assert {warning.split(" ", 1)[0] for warning in warnings} == {
        "capture_mode",
        "padding_side",
        "max_length",
        "prompts_sha256",
    }


def test_diff_reports_missing_records_and_tensor_mismatches(tmp_path):
    ref_dir = tmp_path / "ref"
    cand_dir = tmp_path / "cand"

    with TraceWriter(ref_dir, "ref", {}) as writer:
        writer.write_record("baseline", "shape", "layer.shape", "pooled_mean", tensor=np.array([1, 0], dtype=np.float32))
        writer.write_record("baseline", "gone", "layer.missing", "pooled_mean", tensor=np.array([1, 0], dtype=np.float32))
        writer.write_record("baseline", "dtype", "layer.dtype", "pooled_mean", tensor=np.array([1, 0], dtype=np.float32))

    with TraceWriter(cand_dir, "cand", {}) as writer:
        writer.write_record("baseline", "shape", "layer.shape", "pooled_mean", tensor=np.array([1, 0, 1], dtype=np.float32))
        writer.write_record("baseline", "dtype", "layer.dtype", "pooled_mean", tensor=np.array([1, 0], dtype=np.float64))
        writer.write_record("baseline", "new", "layer.new", "pooled_mean", tensor=np.array([1, 0], dtype=np.float32))

    with TraceReader(ref_dir) as ref_reader, TraceReader(cand_dir) as cand_reader:
        diffs = diff_runs(ref_reader, cand_reader)

    by_prompt = {item.prompt_id: item for item in diffs}
    assert "shape_mismatch" in by_prompt["shape"].flags
    assert "missing_in_cand" in by_prompt["gone"].flags
    assert "dtype_mismatch" in by_prompt["dtype"].flags
    assert "missing_in_ref" in by_prompt["new"].flags

    summary = summarize_diffs(diffs)
    assert summary.missing_in_cand == 1
    assert summary.missing_in_ref == 1
    assert summary.shape_mismatch == 1
    assert summary.dtype_mismatch == 1

    report = json.loads(render_json_report(diffs, top_k=1, compatibility_warnings=["mode differs"]))
    assert report["summary"]["unmatched_records"] == 2
    assert report["summary"]["compatibility_warnings"] == ["mode differs"]
    assert len(report["top_diffs"]) == 1
    assert len(report["flagged_diffs"]) == 4
    markdown = render_markdown_report(
        diffs,
        ref_run="ref",
        cand_run="cand",
        compatibility_warnings=["mode differs"],
    )
    assert "Missing in candidate:** 1" in markdown
    assert "All flagged records" in markdown
    assert "mode differs" in markdown


def test_per_target_threshold_overrides_from_mapping_and_file(tmp_path):
    ref_dir = tmp_path / "ref"
    cand_dir = tmp_path / "cand"
    for run_dir, run_id, vectors in (
        (ref_dir, "ref", {"layer.override": [1.0, 0.0], "layer.default": [1.0, 0.0]}),
        (cand_dir, "cand", {"layer.override": [0.0, 1.0], "layer.default": [0.0, 1.0]}),
    ):
        with TraceWriter(run_dir, run_id, {}) as writer:
            for target, vector in vectors.items():
                writer.write_record(
                    "baseline",
                    "p1",
                    target,
                    "pooled_mean",
                    tensor=np.asarray(vector, dtype=np.float32),
                )

    thresholds_path = tmp_path / "thresholds.json"
    thresholds_path.write_text(
        json.dumps({"layer.override": {"max_cosine_drift": 1.1}}),
        encoding="utf-8",
    )
    overrides = load_threshold_overrides(thresholds_path)
    assert overrides == {"layer.override": {"max_cosine_drift": 1.1}}

    with TraceReader(ref_dir) as ref_reader, TraceReader(cand_dir) as cand_reader:
        diffs = diff_runs(
            ref_reader,
            cand_reader,
            thresholds=GateThresholds(max_cosine_drift=0.1),
            threshold_overrides=overrides,
        )
    by_target = {item.target: item for item in diffs}
    assert "drift_exceeded" not in by_target["layer.override"].flags
    assert "drift_exceeded" in by_target["layer.default"].flags

    pytest.importorskip("torch")
    from geomdbg.cli import build_parser

    args = build_parser().parse_args(
        ["diff", "--ref", "ref", "--cand", "cand", "--thresholds-file", str(thresholds_path)]
    )
    assert args.thresholds_file == str(thresholds_path)


def test_ablation_serialization_aggregates_optional_strata():
    result = AblationResult(
        intervention_id="zero_proj_layer_r1",
        target="layer",
        kind="zero_proj",
        mean_score_baseline=-0.5,
        mean_score_ablated=-0.75,
        mean_score_delta=-0.25,
        mean_activation_drift=0.2,
        attribution_ratio=1.25,
        per_item_deltas={"g1": -0.5, "g2": 0.25, "u1": -1.0},
        meta={"n_items": 3, "capture_mode": "pooled_mean"},
    )

    payload = serialize_ablation_result(
        result,
        {"g1": "geography", "g2": "geography"},
    )
    assert payload["stratum_summaries"]["geography"] == {
        "n_items": 2,
        "mean_score_delta": -0.125,
    }
    assert payload["stratum_summaries"]["unstratified"] == {
        "n_items": 1,
        "mean_score_delta": -1.0,
    }


def test_jsonl_loaders_accept_optional_strata(tmp_path):
    pytest.importorskip("torch")
    from geomdbg.cli import _load_pairs, _load_pairs_with_strata, _load_prompts

    prompts_path = tmp_path / "prompts.jsonl"
    prompts_path.write_text(
        '{"prompt_id":"p1","prompt":"one","stratum":"math"}\n'
        '{"prompt_id":"p2","prompt":"two"}\n',
        encoding="utf-8",
    )
    pairs_path = tmp_path / "pairs.jsonl"
    pairs_path.write_text(
        '{"item_id":"p1","prompt":"one","completion":"1","stratum":"math"}\n'
        '{"item_id":"p2","prompt":"two","completion":"2"}\n',
        encoding="utf-8",
    )

    assert _load_prompts(prompts_path) == [("p1", "one"), ("p2", "two")]
    assert _load_pairs(pairs_path) == [("p1", "one", "1"), ("p2", "two", "2")]
    pairs, strata = _load_pairs_with_strata(pairs_path)
    assert pairs == _load_pairs(pairs_path)
    assert strata == {"p1": "math"}


def test_strict_diff_fails_on_incompatibility_unless_allowed(tmp_path):
    pytest.importorskip("torch")
    from geomdbg.cli import build_parser

    ref_dir = tmp_path / "ref"
    cand_dir = tmp_path / "cand"
    compatible = {
        "capture_mode": "pooled_mean",
        "padding_side": "right",
        "max_length": 32,
        "prompts_sha256": "ref-hash",
    }
    with TraceWriter(ref_dir, "ref", compatible) as writer:
        writer.write_record("baseline", "p1", "layer.0.mlp", "pooled_mean", tensor=np.array([1.0, 0.0]))
    with TraceWriter(cand_dir, "cand", {**compatible, "prompts_sha256": "candidate-hash"}) as writer:
        writer.write_record("baseline", "p1", "layer.0.mlp", "pooled_mean", tensor=np.array([1.0, 0.0]))

    report_path = tmp_path / "diff.json"
    parser = build_parser()
    strict_args = parser.parse_args(
        [
            "diff",
            "--ref",
            str(ref_dir),
            "--cand",
            str(cand_dir),
            "--strict",
            "--format",
            "json",
            "--out",
            str(report_path),
        ]
    )
    assert strict_args.func(strict_args) == 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["summary"]["passed"] is False
    assert "prompts_sha256 differs" in report["summary"]["compatibility_warnings"][0]

    allowed_path = tmp_path / "allowed-diff.json"
    allow_args = parser.parse_args(
        [
            "diff",
            "--ref",
            str(ref_dir),
            "--cand",
            str(cand_dir),
            "--strict",
            "--allow-mismatch",
            "--format",
            "json",
            "--out",
            str(allowed_path),
        ]
    )
    assert allow_args.func(allow_args) == 0
    allowed_report = json.loads(allowed_path.read_text(encoding="utf-8"))
    assert allowed_report["summary"]["passed"] is True
    assert allowed_report["summary"]["compatibility_allowed"] is True
