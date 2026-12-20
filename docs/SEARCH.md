# Working with the search driver

## Offline replay

Use `python scripts/replay_search.py` for the original searches. The program regenerates each prompt, compares it to the recorded message, processes the stored reply and verifies the final choices. The historical model was `gpt-6.1-sol`. The fixed prefix is in `records/system.txt`. The model saw the prefix, two line breaks and the logged user message. JL1 and JL2 used distinct numerical bounds, rule descriptions and cost examples.

For one recorded step, choose a new output path. This example generates the second round for b1.

```bash
JL2=1 python scripts/jl/jl_agent.py b1 2 records/jloop/loop_b1/ledger_r1.json b1-round2.json
```

The stage argument is `1`, `2` or `final`. Supply the previous ledger, numbered 0, 1 or 2 respectively. A changed ledger can change the prompt. The replay path stops if the prompt differs.

## A new run on a GPU

Complete the [training preparation](TRAINING.md) through the flow-matching reference. Use a dedicated data root. A worker processes the job files sequentially on one reserved GPU. It can reuse existing outputs with matching task, configuration and seed. Keep each new experiment in its own root.

The four stages in the training guide default to the archived proposals and final choices. This mode holds the decisions fixed while adapters and rollouts are regenerated. New measurements are stored under `$DATA_ROOT/outputs/pilot`. Use the resulting ledgers to inspect differences from the archive.

For a new closed-loop search, use a separate clean data root and a configured Codex CLI. Choose an available model and pass the same model name to all stages. These commands send task descriptions and ledger summaries to the selected service and may incur charges.

```bash
export JL2=1
for stage in setup round1 round2 final; do
  bash scripts/jl/study.sh "$stage" --live-model "${MODEL:?set MODEL first}" || break
done
```

The client runs in a temporary directory with read-only access. Each new call is stored beside the corresponding proposals or choices. A fresh model or different training outcomes can give different selections. Search rounds read only development scores and probe losses. The training seed for probes is 1000. The final evaluation uses 2000 and 3000. The robustness check also uses 4000.

The server-side job builder includes the unscaled adapter underlying each scaled proposal. Deduplication preserves the first entry for each arm. Unscaled entries can be selected. JL2 first applies the ten-point tolerance rule to the fixed methods. Their selected configuration defines the learning floor for the full ledger. Ties in loss are resolved by arm identifier. The random searches use the same eligibility rule.

## Initial study

Use `JL2=0` for a1 through a3 and r1 through r3. Generate the initial held-out layouts with the following command in the training environment.

```bash
ITEST_GROUPS="itest0:1500 itest1:1550" bash scripts/cl/make_itest.sh
```

Repeat the four study stages with `JL2=0`. The initial study uses the agent's nomination and tests the rule separately. Its final root is `$DATA_ROOT/outputs/pilot/jloop_full`. The later study uses `jl2_full`. To reproduce the reuse pattern, complete the initial study first and keep its adapter and probe files for the second study in the same data root. The initial test groups and the subsequent test groups have different seeds. Analyze each study only after its evaluation is complete. Use the matching study flag and a cutoff after the latest completion marker. The analysis defaults to the historical cutoff.

## Tests

In the training environment, run `python -m pytest -m 'not gpu'`. For synthetic analysis and the recorded-search regression tests alone, install pytest in the review environment and run the following command. The full training suite has additional Torch, simulator and asset dependencies.

```bash
python -m pytest -q tests/test_jl*.py tests/test_analyze*.py tests/test_search_replay.py
```
