# hubshelf

Keep your artifacts (checkpoints, CSVs, logs) on the Hugging Face Hub and work with them from more
than one machine, for example a laptop for daily work and a GPU box that is only there sometimes.
The Hub holds the verified copy; each machine's disk is a cache you can free. A `hubshelf` command,
driven by one `hubshelf.toml`, shows what needs pushing the way `git status` does, and a small
library does the same work inside your scripts.

> **Warning:** Experimental. hubshelf is a small personal tool, shared as it is. Expect rough edges
> and changes that break things between versions.

## Install

You need Python 3.13 or newer:

```bash
pip install hubshelf
```

`uv add hubshelf` works the same way. This registers the `hubshelf` command
(`python -m hubshelf` always works). Add the `weights` extra (`pip install "hubshelf[weights]"`) for
the safetensors helpers.

Put your Hugging Face tokens in a `.env` next to your `hubshelf.toml`, one per repo, and run
`chmod 600 .env`. The variable name comes from the repo name:

```bash
HF_TOKEN_YOUR_MODELS=
HF_TOKEN_YOUR_RESULTS=
```

`HF_TOKEN` is the fallback for every repo; [`.env.example`][env-example] explains the rest. hubshelf
refuses to read a `.env` that other users can read, and says why.

## The commands

Describe your project once, in a `hubshelf.toml` at its top:

```toml
root = "artifacts"

[keys]
"model.best" = { path = "models/{run}/best.safetensors", sidecars = [".json"] }
"results.eval" = "results/{run}/eval.csv"

[repos.models]
repo_id = "your-user/your-models"
strip_prefix = true

[repos.results]
repo_id = "your-user/your-results"
type = "dataset"
```

A key is a named path template. A file is tracked when its path matches a key; anything else is
reported but never uploaded. Then:

| Command                   | What it does                                                      |
| ------------------------- | ----------------------------------------------------------------- |
| `hubshelf doctor`         | Checks Python, the config, the `.env`, a token per repo and disk  |
| `hubshelf status`         | What to push, what changed on the Hub, strays and stale pointers  |
| `hubshelf push`           | Uploads the tracked files new or changed here, then verifies them |
| `hubshelf fetch PATH`     | Downloads a file, or brings back one that only has a pointer      |
| `hubshelf verify`         | Compares the tracked files with their Hub copy (size and sha256)  |
| `hubshelf cleanup`        | Frees disk: removes files verified on the Hub, leaving a pointer  |
| `hubshelf prune-pointers` | Lists pointers whose file left the Hub (`--yes` removes them)     |

Start with `hubshelf doctor`. It prints `[✓]`, `[!]` or `[✗]` per check with a fix for each problem,
so you learn that your setup is wrong before a push fails.

```text
$ hubshelf status
To push (new or changed here):
  (use "hubshelf push")
    results/r2/eval.csv  new here

Changed on the Hub, not here:
  (use "hubshelf fetch --update" to take them)
    results/r1/eval.csv

Untracked (match no key, never uploaded):
  (add a key to hubshelf.toml to track one)
    results/notes.txt

1 file(s) in sync.
```

**Two machines.** Each machine remembers the version of each file it last fetched or pushed. If the
GPU box pushed a newer `eval.csv` than the one on your laptop, `status` says so and `push` refuses
to overwrite it: take the Hub's version with `hubshelf fetch --update`, or, if you edited it too,
keep yours with `hubshelf push --force`. Forcing never pushes back a file you did not change. On a
fresh machine, `hubshelf status --remote` lists what is on the Hub.

**Freeing disk.** `hubshelf cleanup` deletes a local file only after confirming the Hub has the
same bytes, and leaves `<file>.hfref` recording the exact version. `hubshelf fetch` on that path
brings back that version, even if a newer one was pushed since.

See [the command line guide][cli] for every option.

## In your scripts

The library does the same work inside a script. A typical evaluation step: fetch a model, evaluate
it, write the results atomically, push them, then free the disk the model took:

```python
import csv

from hubshelf import HubStore

store = HubStore.from_config()  # reads hubshelf.toml
reg = store.registry

# The model, as the version its pointer records if this machine cleaned it up before.
model = store.fetch("model.best", enable=True, run="r1").raise_for_error().path

# A crash while writing leaves the old file, never a half-written one.
with reg.atomic("results.eval", run="r1") as tmp:
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerows(evaluate(model))
reg.mark_complete("results.eval", run="r1")  # results/r1/eval.csv.done, with size and sha256

store.push("results.eval", run="r1").raise_for_error()  # stop here if the push failed

verified = store.verify("model.best", run="r1").raise_for_error()
store.cleanup("model.best", verified, run="r1")  # delete locally, keep the .hfref pointer
```

Network calls never raise on their own: a failure comes back as a result with `ok=False` and the
reason, and `raise_for_error()` turns it into an exception where your script should stop. Fetching
is off unless you pass `enable=True` (or `enable_fetch=True` on the store). In a clone of the
repository, run `python examples/offline_demo.py` to watch the whole cycle against a fake Hub, with
no network.

## What this is not

Not DVC (data versioning integrated with git, with pipelines) and not MLflow or W&B (experiment
tracking with a server and a UI). No server, no git integration, no pipelines. hubshelf maps your
own keys onto your own folder layout, keeps every machine from clobbering another's newer push, and
frees disk only after the Hub copy is verified.

## Documentation

| Doc                    | What it covers                                               |
| ---------------------- | ------------------------------------------------------------ |
| [Command line][cli]    | Config, commands, tracked files, two machines and the doctor |
| [Library guide][guide] | Keys, markers, repos and tokens, operations, two machines    |
| [Design notes][design] | What was kept, changed and left out, and why                 |

## Develop

To work on hubshelf itself, clone the repository, run `conda create -n hubshelf python=3.13`, then
`pip install -e .[dev]`. Run `ruff check .`, `ruff format --check .`, `pyright` and `pytest` from
the repository folder. The tests use a fake Hub and never touch the network.

[cli]: https://github.com/theMuslimDev/hubshelf/blob/main/docs/cli.md
[design]: https://github.com/theMuslimDev/hubshelf/blob/main/DESIGN.md
[env-example]: https://github.com/theMuslimDev/hubshelf/blob/main/.env.example
[guide]: https://github.com/theMuslimDev/hubshelf/blob/main/docs/guide.md
