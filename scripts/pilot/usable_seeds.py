"""Usable seeds of a wide layout suite, from make_wide_states.py's record, space-separated (the first N, if given).
Refuses (exit 1) unless the group is ready: usable rule version 2 and a passing --verify of its current usable list.
With --exists, prints nothing and exits 0 if the record exists, 1 if not; with --check, exits 0 if the group is
ready, 1 if not (saying why on stderr).

    python scripts/pilot/usable_seeds.py libero_spatial_swap_wide_train0 0 [N]
    python scripts/pilot/usable_seeds.py --exists libero_spatial_swap_wide_train0 0
    python scripts/pilot/usable_seeds.py --check libero_spatial_swap_wide_train0 0
"""

import contextlib
import io
import json
import sys

args = sys.argv[1:]
mode = args[0] if args[:1] in (["--exists"], ["--check"]) else None
args = args[1:] if mode else args
suite, task = args[0], int(args[1])
n = int(args[2]) if len(args) > 2 else None
with contextlib.redirect_stdout(io.StringIO()):  # LIBERO prints "[info] using task orders ..." on import
    from aprpt.envs.libero import PRO_FARM, get_suite
    from make_wide_states import not_ready

    try:
        init = PRO_FARM / suite / get_suite(suite).get_task(task).init_states_file
    except ValueError:  # no such suite yet
        init = None
record = init.with_suffix(".json") if init is not None else None
if mode == "--exists":
    sys.exit(0 if record is not None and record.exists() else 1)
why = "no record" if record is None or not record.exists() else not_ready(json.loads(record.read_text()), init)
if why:
    print(f"{suite}:{task}: layouts not ready: {why}", file=sys.stderr)
    sys.exit(1)
if mode == "--check":
    sys.exit(0)
print(" ".join(map(str, json.loads(record.read_text())["usable_seeds"][:n])))
