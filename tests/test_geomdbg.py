from __future__ import annotations

import numpy as np
import pytest

from geomdbg.diff import GateThresholds, diff_runs
from geomdbg.probes.subspaces import IncrementalSubspaceSketch, subspace_drift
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
