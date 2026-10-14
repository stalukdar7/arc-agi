# ARC-AGI Solver

A Python/NumPy solver for ARC-AGI-style visual reasoning tasks. ARC-AGI problems provide a small set of input/output grid examples, then ask the agent to infer the underlying transformation and apply it to an unseen test grid. The challenge is not large-scale training, but program-like abstraction: color rules, object movement, symmetry, masking, tiling, cropping, and pattern completion all have to be inferred from only a few examples.

This project implements a rule-based reasoning agent around the KBAI ARC-AGI starter-code interface. The solver searches a library of reusable transformations, validates each candidate against every training pair, and returns up to three predictions for the test input.

## Repository layout

| File or folder | Purpose |
| --- | --- |
| `ArcAgent.py` | Main solver. Contains the transformation detectors, validation logic, and prediction pipeline. |
| `ArcDriver.py` | Loads milestone JSON tasks, runs the agent, and writes `Milestone_Results.csv`. |
| `ArcData.py`, `ArcSet.py`, `ArcProblem.py` | Lightweight data wrappers for ARC grids, training examples, and task metadata. |
| `ArcProblemPlot.py` | Generates visual PDF renderings of ARC tasks. |
| `Milestones/` | Local milestone task JSON files for B, C, and D. |
| `visuals/` | Pre-rendered task visualizations as PDFs. |
| `Milestone_Results.csv` | Current recorded results for the default Milestone D run. |

## Approach

The solver treats each task as a small program synthesis problem. For every training input/output pair, `ArcAgent` attempts to infer a transformation function. A candidate is accepted only if it exactly reproduces all known training outputs, including both grid shape and cell values. The accepted function is then applied to the test input.

The prediction flow in `make_predictions` is intentionally ordered from specific/high-confidence rules to more general fallbacks:

1. Load all training pairs from the `ArcProblem`.
2. Try specialized detectors for common ARC patterns such as object connection, mask extraction, diagonal drawing, component recoloring, separator-based overlays, and shape packing.
3. Try broader reusable transformations such as tiling, mirrored tiling, scaling, border add/remove, crop-to-object, rotations, flips, transposition, and global color maps.
4. Keep at most three predictions, matching the ARC-style evaluation interface.
5. If no rule validates, fall back to identity and majority-color grids.

## Key techniques and primitives

- **Exact candidate validation:** `validateCandidate` applies a proposed transformation to every training input and requires exact equality with the corresponding output.
- **Dihedral transforms:** rotations and flips are searched with both a simple pose detector and a broader dihedral transform set.
- **Color reasoning:** global color maps, component recoloring, two-color swaps, rare-color handling, and mask extraction.
- **Object and component logic:** connected-component outlining, cropping to non-background objects, packing objects above a base, seed-square expansion, and movement rules.
- **Spatial construction:** line drawing, diagonal rays, staircase construction, diamond/beam generation, fill-between endpoints, and border-aware sliding.
- **Composition and overlays:** top/bottom merges, side-by-side logical rules, separator-based folding, striped overlays, XOR-style folds, and tile reconstruction.
- **Scale and repetition:** pixel scaling, most-frequent-color downsampling, basic tiling, mirrored tiling, transpose-mirrored tiling, and dihedral base tiling.

## Results

These counts are from a read-only local run of the current `ArcAgent.py` against the included milestone JSON files. The milestone files include expected outputs, so these are local training/milestone evaluations rather than hidden leaderboard results.

| Milestone set | Correct | Missed |
| --- | ---: | --- |
| B | 16 / 16 | none |
| C | 15 / 16 | `7b6016b9` |
| D | 12 / 16 | `2546ccf6`, `4b6b68e5`, `d931c21c`, `e9b4f6fc` |
| **Total** | **43 / 48** | **5 missed** |

`Milestone_Results.csv` currently records the default Milestone D run and shows 12 of 16 tasks solved.

## Example solved tasks

The repository includes pre-rendered visualizations for the milestone tasks. A few solved Milestone D examples:

| Task | What the agent solves | Visual |
| --- | --- | --- |
| `c48954c1` | Expands a 3x3 input pattern into a 9x9 tiled output. | [`visuals/Milestone D Training/c48954c1.pdf`](visuals/Milestone%20D%20Training/c48954c1.pdf) |
| `bbb1b8b6` | Combines two 4x4 halves separated by a vertical marker column. | [`visuals/Milestone D Training/bbb1b8b6.pdf`](visuals/Milestone%20D%20Training/bbb1b8b6.pdf) |
| `31d5ba1a` | Produces a compact output mask from stacked color patterns. | [`visuals/Milestone D Training/31d5ba1a.pdf`](visuals/Milestone%20D%20Training/31d5ba1a.pdf) |
| `c8b7cc0f` | Compresses the relevant structure from a 9x9 grid into a 3x3 answer. | [`visuals/Milestone D Training/c8b7cc0f.pdf`](visuals/Milestone%20D%20Training/c8b7cc0f.pdf) |

Text examples from the same solved tasks:

```text
Task c48954c1
Test input:
[[8, 8, 6],
 [6, 3, 6],
 [6, 8, 8]]

Prediction 1:
[[8, 8, 6, 6, 8, 8, 8, 8, 6],
 [6, 3, 6, 6, 3, 6, 6, 3, 6],
 [6, 8, 8, 8, 8, 6, 6, 8, 8],
 [6, 8, 8, 8, 8, 6, 6, 8, 8],
 [6, 3, 6, 6, 3, 6, 6, 3, 6],
 [8, 8, 6, 6, 8, 8, 8, 8, 6],
 [8, 8, 6, 6, 8, 8, 8, 8, 6],
 [6, 3, 6, 6, 3, 6, 6, 3, 6],
 [6, 8, 8, 8, 8, 6, 6, 8, 8]]
```

```text
Task bbb1b8b6
Test input:
[[1, 1, 0, 0, 5, 0, 0, 3, 3],
 [1, 0, 0, 1, 5, 0, 3, 3, 0],
 [0, 0, 0, 1, 5, 3, 3, 3, 0],
 [0, 1, 1, 1, 5, 3, 0, 0, 0]]

Prediction 1:
[[1, 1, 3, 3],
 [1, 3, 3, 1],
 [3, 3, 3, 1],
 [3, 1, 1, 1]]
```

```text
Task c8b7cc0f
Prediction 1:
[[2, 2, 2],
 [2, 0, 0],
 [0, 0, 0]]
```

## Setup and usage

Create an environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the default milestone evaluation:

```bash
python ArcDriver.py
```

By default, `ArcDriver.py` evaluates `Milestones/D` and rewrites `Milestone_Results.csv`. To run a different milestone set, change the `milestone_path` value in `ArcDriver.py` from `D` to `B` or `C`.

For a read-only summary across all included milestones, run:

```bash
python3 - <<'PY'
import os
import numpy as np
from ArcAgent import ArcAgent
from ArcDriver import load_arc_problems

agent = ArcAgent()
for milestone in ["B", "C", "D"]:
    path = os.path.join("Milestones", milestone)
    names = sorted(n for n in os.listdir(path) if n.endswith(".json"))
    problems = load_arc_problems(path, names)
    correct = 0
    for problem in problems:
        answer = problem.test_set().get_output_data().data()
        predictions = agent.make_predictions(problem)
        if len(predictions) <= 3 and any(np.array_equal(answer, pred) for pred in predictions):
            correct += 1
    print(f"Milestone {milestone}: {correct}/{len(problems)} correct")
PY
```

## Limitations and future work

- The solver is rule-based and prioritizes known ARC patterns; it does not learn new abstractions from data.
- Candidate generation is hand-authored, so coverage depends on the breadth and ordering of detectors in `ArcAgent.py`.
- Several specialized detectors are tailored to the included milestone patterns and may not generalize to hidden ARC-AGI tasks.
- The current evaluation is local because the milestone JSON files include expected test outputs.
- Future improvements could add a more systematic search over composable primitives, stronger object segmentation, better ranking among multiple valid candidates, and automated visual regression tests for solved/failed examples.
