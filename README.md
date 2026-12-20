# CHEF

**No Single Recipe: Agentic Configuration Selection for Post-Training Vision-Language-Action Policies**

[Project website](https://lzrbit.github.io/chef/) · [Code](https://github.com/lzrbit/chef) · [Experiment records on Hugging Face](https://huggingface.co/datasets/lzrbit/chef) · arXiv (coming soon)

CHEF chooses a post-training configuration for each task. A language model proposes combinations of data, training and retention settings. The selector filters the recorded configurations by their development success and chooses the eligible configuration with the smallest increase in loss on prior-task demonstrations.

## Start with a CPU

Run from the extracted directory in a terminal. The short check uses only Python 3.12 and the standard library. It verifies file hashes, reconstructs prompts, parses recorded replies, redraws random candidates, checks the selections and reports GPU accounting.

```bash
python3.12 verify.py --quick
```

For the full check, install the two pinned numerical dependencies in a separate environment. This also reconstructs the comparisons in Table II, the task-level values in Table III and the additional evaluations from recorded outcomes. After installation the check runs offline.

```bash
python3.12 -m venv .review
source .review/bin/activate
python -m pip install -r requirements.txt
python verify.py
```

A successful run ends with `All requested checks passed.` The three S1 learning criteria are expected to remain unmet. A data or result mismatch raises an error. After editing the source, use `python verify.py --skip-hashes` to run the functional checks independently of the distribution manifest.

## Follow one decision

```bash
python records/verify.py --show b1 5
python scripts/replay_search.py
```

The first command prints the second-round input and response for Goal in search b1. The second reconstructs both studies. To track the Goal candidate, open [the proposals](records/jloop/loop_b1/proposals_r2.json), [the measured ledger](records/jloop/loop_b1/ledger_r2.json) and [the final choices](records/jloop/loop_b1/final_choices.json). Match the arm identifiers to [the settings](evaluation/data/configurations.json). The agent's nomination and the rule's choice are separate fields. The main study uses the rule.

## Find the implementation and data

| Task | Entry point |
| --- | --- |
| Inspect 54 completed-search calls and three calls from a discontinued run | [Search records](records/README.md) |
| Inspect the proposal schema, prompt and rule | [Schema](scripts/jl/jl_schema.py), [agent](scripts/jl/jl_agent.py), [selection routines](scripts/cl/agent_loop.py) |
| Recompute the comparisons from 109,808 rollout outcomes and 288,800 probe-loss rows | [Evaluation](evaluation/README.md) |
| Check per-search GPU charges and the effect of queue restarts | [Compute log](compute/README.md) |
| Generate repair data and train adapters | [Training guide](docs/TRAINING.md), [programs](src/aprpt/programs/retarget.py), [training loss](src/aprpt/learners/cl/combo.py) |
| Run new searches or repeat the recorded settings | [Search guide](docs/SEARCH.md) |
| Review the training-side analysis | [Main study](scripts/jl/analyze_jl.py), [transfer](scripts/supp/analyze_s1.py), [sequential learning](scripts/supp/analyze_s2.py) |

The evaluation files contain recorded measurements and identifiers. The raw images, actions, simulator assets, demonstrations, model weights and trained checkpoints are external. Fresh rollouts require Linux, CUDA, EGL and the assets in the training guide. Live model calls are optional. Recorded outputs let the checks run without a model account.

## Protocol records and credit

The [internal protocols](records/preregistrations/) include dated amendments in the original Chinese. They have no third-party timestamps. The [record guide](records/README.md) maps runs to protocols.

The manuscript authors are Zirui Li, Yujie Yan, Haoran Xu, Yangang Ren, Ziwei Liu and Chen Lv. See [CITATION.cff](CITATION.cff) for citation metadata. The contributors' code is available under the [MIT License](LICENSE). See [NOTICE.md](NOTICE.md) for the scope and external dependencies.
