# Skill transfer on unseen list-transformation tasks

With the same 3,000-step limit, reusing learned operations raised the solve rate from **16.31% to 19.79%** in the independent replication. The gain was **107 additional tasks out of 3,072**, or 3.48 percentage points. Each solve required a program that matched all public and hidden examples. Inputs in the hidden examples were longer than inputs used during search.

| Experiment | Learned | Memory cleared | Difference per seed (24 tasks) | Paired 95% interval |
|---|---:|---:|---:|---:|
| Initial evaluation, 24 seeds | 113 / 576 | 98 / 576 | +0.625 | −0.083 to +1.417 |
| Independent replication, 128 new seeds | 608 / 3,072 | 501 / 3,072 | +0.836 | +0.570 to +1.117 |

The first experiment missed its positive-result criterion. Its result motivated a larger, separately specified replication. The solver and the per-task budget were identical in both experiments. The replication interval is a bootstrap over paired seeds. The trials all use the same underlying motif generator, which limits the inference to that generator. [Initial frozen protocol](../experiments/v4_transfer_protocol.json) · [Replication protocol](../experiments/v4_replication_protocol.json).

### What the solver learns

Within a seed, the solver gets 40 training tasks. It searches forward from a public input and backward from its target through invertible operations. Candidate programs must reproduce every public example. A separate set of labeled training-task examples checks the solution before any contiguous sequence of two to four operations can contribute to the library. The solver ranks sequences by the number of distinct verified training tasks supporting them. Newly discovered sequences can participate in later training searches.

Up to 12 sequences enter a comparison on 12 validation tasks. The gate requires a strict increase in solved tasks. It adopted the library in 55 of the 128 replication seeds. On the 24 final tasks per seed the learned arm beat the reset arm on 42 seeds, tied on 83 and lost on 3. The same trained library is available before the two arms diverge. The reset control discards it. Neither arm sees hidden outputs while fitting a final program.

### Compute and interpretation

Each forward or inverse primitive applied to one example costs one search unit. Searching stops at the cap or on an exact public solution. Training is shared in the paired experiment. The learned and reset arms spent 6,892,016 and 6,442,030 final-search units respectively, a 7.0% increase in actual search work under identical caps. Final answer checking is recorded separately. Python bookkeeping and wall time are outside this accounting.

The repository's base evolutionary search solved 489 of the 3,072 tasks. Its original meter charges for a whole program, so this is a descriptive reference only. The primary comparison isolates library reuse inside the new solver. V4 measures learning reusable operations within a seed. V3's existing experiment measures a different question about carrying improvement strategies across worlds. General intelligence and accelerating recursive improvement were outside this evaluation.

### Reproduce the results

From the repository root, set `PYTHONPATH=src` (PowerShell: `$env:PYTHONPATH = "src"`). Python's standard library is sufficient.

```shell
python -m rsi_v4 --start-seed 78400 --seeds 24 --budget 3000 > initial.jsonl
python experiments/v4_summary.py experiments/v4_transfer_protocol.json initial.jsonl
python -m rsi_v4 --start-seed 90000 --seeds 128 --budget 3000 > replication.jsonl
python experiments/v4_summary.py experiments/v4_replication_protocol.json replication.jsonl
python -m unittest discover -s tests -p test_v4_transfer.py
```

The [initial rows](v4_transfer.jsonl) and [compressed replication rows](v4_replication.jsonl.gz) include per-task flags, accepted programs in the library, validation outcomes and metered costs. The summary script accepts both formats. The frozen solver revision is `a3ede79f09a14674382759297bb234d9faa46529`.

### Solve your own task

Save this as `task.json` and run `python -m rsi_v4.solve_task task.json`:

```json
{"examples": [[[1, 2], [3, 2]], [[4, 8], [9, 5]]], "inputs": [[255, 0, 5]]}
```

The resulting program predicts `[6, 1, 0]` on the new input. Each example pairs an input byte list with its expected output. A list may have up to 24 elements. To fit a library, also supply `training` and `validation` arrays of tasks, each with `train` and `test` example pairs. An exhausted search returns a null program and null outputs. An empty program represents the identity transformation.
