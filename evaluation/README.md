# Offline evaluation

Run the following command from the package root in a Python environment with NumPy and SciPy.

```sh
python evaluation/reproduce.py
```

The command reads the included records, prints the results and exits with a nonzero status if a check fails. It runs on a CPU without network access, simulator assets, model weights or an API key. The tested environment used Python 3.12.2, NumPy 2.4.1 and SciPy 1.17.1.

## What the command checks

- All nine rows of the comparisons table, including 18 confidence intervals, the decision criteria, the H2 and H3 retention standard errors and their components.
- All 42 learning and retention values in the per-task table, the base rates, mean changes, absolute success rates and maximum seed deviation.
- The first study, same-scene retention, the replay control, component ablations, transfer to new tasks (S1), both sequential orders (S2), the Goal example and post hoc probe diagnostics.

The comparison labels follow the manuscript. H1, H2 and H3 correspond to H0, H1 and H2 in the main study protocol. A successful verification includes the three **unmet** S1 learning criteria. The extra takeover-data ablation is included for completeness.

The output gives percentage points (pp) with two decimals for most contrasts. Checks round the unrounded estimates and interval endpoints directly to the precision used in the tables. Decisions use unrounded lower bounds. For example, H1 gives +18.79 pp in learning and +48.48 pp in retention, displayed as +19 and +48 in the paper. The earlier study's learning lower bound is checked at one decimal place. The exploratory S1 contrasts use deterministic comparison names in this release and are checked at whole-pp precision.

These checks cover statistics computed from recorded evaluations. They do not rerun the search model, training, simulation or loss forward passes. The literature comparison, visual frames and hardware accounting are outside this analysis.

## Data

The two compressed CSVs are readable with Python's `gzip` and `csv` modules. The release keeps numeric measurements and experiment keys. Log messages, system metadata and free-text fields are omitted.

| Study key in `data/episodes.csv.gz` | Evaluation | Rows |
| --- | --- | ---: |
| `dev` | Shared development evaluations for the first and main searches | 14,640 |
| `first` | First study, test splits 0 and 1 plus original tasks | 25,517 |
| `main` | Main study, test splits 2 and 3 plus original tasks | 29,076 |
| `s1_dev` | Development evaluations for transfer baselines | 900 |
| `s1` | Transfer study, test splits 4 and 5 plus original tasks | 10,075 |
| `s2` | Sequential evaluation after each stage and the base policy | 29,600 |

Each of the 109,808 rows identifies the study, training context, arm, training seed, evaluation suite, task ID and evaluation seed. The last two columns give binary success and executed steps. An empty training seed denotes the frozen base policy `v044`. The context identifies the training task or the S2 sequence. S2 uses `seq` for the base and names trained arms by order, method and stage, for example `A_full_k2`. Order A is Spatial, Goal, Object. Order B is Object, Spatial, Goal. The methods `none`, `rep` and `full` denote naive training, replay and the most frequent CHEF selections.

- `plans.json` lists the expected suite, task ID and evaluation seeds. The loader rejects duplicates and mismatched layout sets. `tiers.json` assigns the original tasks to tiers. Learning uses the held-out swap layouts. Retention pools the 150 states of tiers (b) and (c). Tier (a) is separate. Tier (d) is retained for completeness and excluded from the reported metrics.
- `losses.csv.gz` contains 288,800 recorded scalar losses for the development probes, including the corresponding base losses. The key after context and arm consists of suite, task ID, demonstration episode and frame. Rows cover the monitored tiers (b) and (c) only. Each context carries its own base rows, so shared examples can occur across contexts.
- `candidates.csv` lists the unique ledger entries per run and task. The first study used agent runs `a1`–`a3` and random runs `r1`–`r3`. The main study used `b1`–`b3` and `q1`–`q3`. Source `seed` denotes a fixed baseline. Source `base` denotes an automatically included unscaled adapter, distinct from the frozen policy. Only `agent` and `random` count toward the explicit proposal budget. Adapter counts in the output measure distinct configurations requiring training within a search after excluding seeded adapters. They ignore cache reuse between searches.
- `configurations.json` maps candidate IDs to hyperparameters. The four seeded arms are `j_none` (naive SFT), `j_data` (tuned SFT), `j_kl` (KL anchor) and `j_retain` (RETAIN). Data choices `p`, `rep20` and `mixF` specify primary repair data, repair with self-replay and the two-program mixture. `choices.json` preserves the reported agent and rule choices. `comparators.json` identifies the ablations and replay control. Prefixes `u_` and `px_` mark the unmasked flow loss and extra takeover data. Some auxiliary arms only contribute to the pooled training-seed variance.

## Analysis details

**Development selection.** `probes.py` computes the success change on 60 layouts and the mean paired loss increase over monitored examples. It first minimizes loss increase among the four fixed remedies within 10 pp of the highest development gain. The main rule then minimizes loss increase among all ledger entries meeting or exceeding that fixed choice's gain. Ties use arm ID. The first study applied the 10 pp tolerance to the entire ledger and evaluated the recorded agent choice. The most frequent main selection breaks ties by earliest run. The script derives the S1 recipe from the nine main selections.

**Uncertainty.** `inference.py` pairs outcomes by suite, task and evaluation seed. It averages the training seeds within each layout before bootstrapping. It draws 10,000 samples of clusters keyed by suite, task and evaluation seed modulo 50. The training-seed variance estimate uses 2,000 draws per seed pair. For each pair it subtracts bootstrap layout variance from the squared success-rate difference and divides by two. The estimate uses the larger of the same-arm and all-arm pooled averages, bounded below by zero. The base has zero training-seed variance. The primary analysis uses seeds 2000 and 3000. Only the robustness check adds 4000 and re-estimates the variance pool.

Each bootstrap uses NumPy's default generator with the first 48 bits of the SHA-256 digest of the comparison name as seed. For the two replay-control contrasts, `replay_seeds.json` preserves the original numeric seeds under English labels. The post hoc rank analysis uses 4,000 within-task resamples and generator seed 0. It pools centered, normalized within-task midranks for the 25 configurations with both development and main outcomes.

**Searches and contrasts.** The CHEF search variance uses three run means. Random search estimates variation separately by task. If a task's distinct choices have multiplicities `m` across `N` runs, the shared evaluation variance is the mean arm variance times `(sum(m²) - N) / (N (N - 1))`. Comparisons between policies add the two variances. Welch–Satterthwaite degrees of freedom use the search components. Direct paired controls, S1 and S2 use normal quantiles. Equal-weight averages divide summed variances by the square of the number of units. S2 conditions on the two orders and omits covariance across tasks and orders.

**Sequential metrics.** Each stage's learning change averages the tasks already trained, while retention always averages all three retention sets. Final ACC averages success changes over all three tasks. Backward transfer compares the final stage with the stage at which each of the first two tasks was learned.
