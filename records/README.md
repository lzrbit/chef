# CHEF search records

Run these commands from the package root with Python 3. The first checks the archive offline. The second also prints the full input and recorded answer for Goal in round 2 of search b1.

```sh
python3 records/verify.py
python3 records/verify.py --show b1 5
```

## Study map

| Study | Internal record and amendments | Completed LLM runs | Completed random runs |
| --- | --- | --- | --- |
| JL1, initial study | [19 Nov 2026](preregistrations/jl_prereg.md) | a1–a3 | r1–r3 |
| JL2, main study | [27 Nov 2026](preregistrations/jl2_prereg.md) | b1–b3 | q1–q3 |
| S1 transfer and S2 sequential learning | [Drafted 28 Nov and finalized 30 Nov 2026](preregistrations/supp_prereg.md) | No new search | No new search |

The original Chinese records include dated amendments under 修改记录. The dates are internal, without third-party timestamps. The JL2 labels H0, H1 and H2 correspond to H1, H2 and H3 in the paper. JL2 amendment 4 reduced both arms to three runs. The partial records for b4 and q4 sit in [discontinued](discontinued/) outside the analysis. [Ablation choices](jl2_full/ablation.json) include the per-task configurations used for S2. [S1 fixed remedies](s1_full/best_fixed.json) give the per-task comparator.

## Inspect a search

[Calls](calls.csv) lists 54 exchanges in completed searches and three in b4. Each row points to a one-based line in a run's `state_backup/calls.jsonl`. The driver sent `SYSTEM + "\n\n" + user` to the Codex CLI. [system.txt](system.txt) contains the exact fixed prefix from `scripts/cl/agent_loop.py`, without a trailing newline. The `user` field contains the remaining prompt. The `reply` field preserves the last model message before parsing. The two hashes cover the reconstructed input and recorded reply encoded as UTF-8. The recorded model was `gpt-6.1-sol`. Temperature and reasoning effort were not logged.

Within `jloop/loop_<run>/`, follow a candidate from `proposals_r1.json` or `proposals_r2.json` to `round1.json` or `round2.json`. Numeric settings use two significant digits after parsing. For instance, b2 line 5 proposed a step multiplier of 1.25, stored as 1.2. The round files also include unscaled adapters (`by=base`). Cumulative `ledger_r0.json` through `ledger_r2.json` retain the first entry for each arm per task. Use `config` for exact settings. The displayed `text` rounds learning rates.

[Selections](selections.csv) indexes all 36 task–run choices in `final_choices.json`. Learning and the floor are proportions. JL1 used the best learning estimate minus 0.10 as its floor. JL2 first applied that rule to the four fixed remedies, then used the winning remedy's learning estimate as its floor. Both rules minimize `dL` among eligible entries and break ties by arm name. JL1 evaluated the LLM's own choice for agent runs. JL2 used the rule. In random runs the legacy `agent` field duplicates the rule's choice.

## Provenance

Contributor initials in the preregistrations were replaced consistently by 〔甲〕, 〔乙〕 and 〔丙〕. Historical references to working files remain for context. The search JSON and JSONL are unchanged. Duplicate backups and operational logs are omitted. The full prompts were recorded at runtime. JL2 also added estimates for the cost of tripling the step count.

[SHA256SUMS](SHA256SUMS) covers the released records, prefix and derived CSV indexes. The verifier checks these hashes, matches prompt tables to ledgers and replies to proposals or choices, checks ledger updates and recomputes the rule selections.
