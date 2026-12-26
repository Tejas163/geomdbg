# geomdbg

geomdbg captures model activations, measures changes between runs, and probes how
selected activation subspaces affect completion likelihood.

## Install

```powershell
python -m pip install -e ".[torch,ui]"
```

The `torch` extra installs the Hugging Face model adapter. The optional `ui`
extra installs Streamlit; install it separately if you only need the CLI.

## Quick start

Capture activations from a causal language model:

```powershell
geomdbg probe `
  --model Qwen/Qwen2.5-0.5B `
  --prompts examples\prompts.jsonl `
  --targets model.layers.0.mlp,model.layers.0.self_attn `
  --out runs\qwen-base
```

Run a subspace ablation sweep on paired prompts and completions:

```powershell
geomdbg ablate `
  --model Qwen/Qwen2.5-0.5B `
  --pairs examples\pairs.jsonl `
  --targets model.layers.0.mlp `
  --ranks 1,4,16 `
  --out runs\qwen-ablation.json
```

The included examples contain 40 matched prompts and pairs, balanced across
geography, math, science, code, and language (8 examples per stratum). IDs use
the stratum prefix, such as `math_01` or `code_04`. Ablation reports include
`per_item_deltas` and `stratum_summaries` so results can be interpreted by group
instead of relying only on the aggregate ranking. `pairs.jsonl` may provide an
explicit `stratum` for each item; omitted labels are grouped as `unstratified`.
Probe and ablation runs record provenance in `manifest.json` and an adjacent
`.manifest.json` sidecar, respectively.

Manifests capture the resolved model revision when available, tokenizer,
padding, length, dtype, targets, capture mode, input-file SHA-256, geomdbg
version, and PyTorch version. `diff` warns on incompatible capture mode,
padding side, maximum length, or input hash; `--allow-mismatch` explicitly
permits such comparisons while retaining the warning in the report.

For example, summarize mean score changes by the item ID prefix:

```python
import json
from collections import defaultdict
from pathlib import Path

for result in json.loads(Path("runs/qwen-ablation.json").read_text()):
    groups = defaultdict(list)
    for item_id, delta in result["per_item_deltas"].items():
        groups[item_id.split("_", 1)[0]].append(delta)
    print(result["intervention_id"])
    for stratum, deltas in sorted(groups.items()):
        print(stratum, sum(deltas) / len(deltas))
```

## Compare checkpoints

Capture the same prompts from each checkpoint, then diff the resulting runs:

```powershell
geomdbg probe --model Qwen/Qwen2.5-0.5B `
  --prompts examples\prompts.jsonl `
  --targets model.layers.0.mlp,model.layers.0.self_attn `
  --out runs\base

geomdbg probe --model Qwen/Qwen2.5-Coder-0.5B `
  --prompts examples\prompts.jsonl `
  --targets model.layers.0.mlp,model.layers.0.self_attn `
  --out runs\coder

geomdbg diff --ref runs\base --cand runs\coder `
  --format json --out runs\base-vs-coder-diff.json --strict
```

`--strict` exits with status 1 when a configured gate is exceeded; the JSON
report is still written and can be opened in the viewer. The default gates are
0.15 maximum cosine drift, 0.15 maximum norm-ratio deviation, and 0.05 maximum
task-score drop. Compare matched prompts, targets, capture modes, and compatible
module shapes. A base-versus-specialized checkpoint comparison measures
specialization drift, not quantization noise; use two precisions of the same
checkpoint to calibrate a precision-only baseline.

For a BF16-versus-FP16 control on the same prompts and targets:

```powershell
geomdbg probe --model Qwen/Qwen2.5-0.5B --dtype bfloat16 `
  --prompts examples\prompts.jsonl `
  --targets model.layers.0.mlp,model.layers.0.self_attn `
  --out runs\base-bf16

geomdbg probe --model Qwen/Qwen2.5-0.5B --dtype float16 `
  --prompts examples\prompts.jsonl `
  --targets model.layers.0.mlp,model.layers.0.self_attn `
  --out runs\base-fp16

geomdbg diff --ref runs\base-bf16 --cand runs\base-fp16 `
  --format json --out runs\precision-diff.json --strict
```

## Offline CI/CD Gate Workflow

Pre-cache the model and tokenizer in the CI image, then disable Hub network
access before running the gate:

```powershell
$env:HF_HUB_OFFLINE = "1"
```

Use the BF16-versus-FP16 report above to measure precision-only drift on the
same prompts and targets. Set per-target limits from that measured noise floor
with a documented safety margin; these example values are illustrative:

```json
{
  "model.layers.0.mlp": {"max_cosine_drift": 0.001},
  "model.layers.0.self_attn": {"max_cosine_drift": 0.001}
}
```

Save this as `thresholds.json`, capture the candidate with the same JSONL,
targets, capture mode, and max length as the reference, then run:

```powershell
geomdbg diff --ref runs\reference --cand runs\candidate `
  --strict --thresholds-file thresholds.json `
  --format json --out runs\candidate-diff.json
```

The gate checks compatibility metadata by default; `--allow-mismatch` is an
explicit override, and any compatibility warnings remain in the report.

The JSON and Markdown reports retain unmatched and mismatched records rather
than silently dropping them. Report counters include:

- `missing_in_cand` and `missing_in_ref`
- `shape_mismatch` and `dtype_mismatch`
- `flag_counts` and the complete `flagged_diffs` list
- compatibility warnings and unmatched-record counts

Use `--thresholds-file` for calibrated per-target values and keep that file
versioned alongside the precision baseline. In strict mode, mismatches and
cross-check incompatibilities fail the gate unless `--allow-mismatch` is passed.

## View runs and reports

```powershell
geomdbg ui --runs-dir runs
```

The Streamlit viewer has a **Trace runs** tab for manifests, metrics, and saved
activation tensors, plus a **Diff reports** tab for gate status and the largest
differences. JSON diff reports should have `diff` in their filename to appear in
that tab.

## Interpreting results

- **Cosine drift** measures activation direction change: 0 means aligned and
  larger values indicate more directional change.
- **Norm-ratio deviation** measures activation magnitude change relative to the
  reference.
- **Mean score delta** is ablated completion log-probability minus baseline;
  negative values mean the completion became less likely under the intervention.
- **Attribution ratio** ranks score impact relative to activation drift. It is
  a comparative heuristic, not a causal probability or a confidence score.
  Check per-item deltas by stratum and increase the sample size before drawing
  conclusions from close rankings.
- **Strict diff failure** means at least one record crossed a configured gate;
  inspect the flagged prompt IDs and targets rather than treating the exit code
  as a model-load or command error.
