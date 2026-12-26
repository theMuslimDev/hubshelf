# Command line and configuration

The `hubshelf` command does the day-to-day work from the terminal: check your setup, see what needs
pushing, push, fetch and tidy pointers. It uses the same library code as a script, and both read one
file, `hubshelf.toml`, so the setup is written down once.

## hubshelf.toml

Put it at the top of your project:

```toml
root = "artifacts"                  # relative to this file; default: the file's folder

[keys]
"results.sweep" = "results/sweep_seed{seed}.csv"
"model.best" = { path = "models/{run}/best.safetensors", sidecars = [".json"] }

[repos.models]                      # the label is the route unless `route` is given
repo_id = "your-user/your-models"
type = "model"                      # model (default), dataset or space
strip_prefix = true                 # models/a/b.safetensors is stored as a/b.safetensors

[repos.results]
repo_id = "your-user/your-results"
type = "dataset"

[settings]
allow_public = false
max_push_files = 100
```

| Entry             | Meaning                                                                    |
| ----------------- | -------------------------------------------------------------------------- |
| `root`            | The folder the keys live under. Relative paths start at the file.          |
| `[keys]`          | Key to a path template, or a table: `path`, `sidecars`, `fields`, `marker` |
| `[repos.<label>]` | A Hub repo. `route` (default: the label) is the folder prefix it serves.   |
| `token_variable`  | Optional, per repo: the environment variable that holds its token.         |
| `[settings]`      | `allow_public` (default false), `max_push_files` (default 100, per repo)   |

The file is found in the current folder or the nearest parent, like git finds a repository. Set
`HUBSHELF_CONFIG` or pass `--config PATH` to use another. A mistake in the file stops with a message
that names the file and the entry. Unknown entries are rejected, so a typo cannot go unnoticed.

In code the same file gives you the store, with no setup written twice:

```python
from hubshelf import HubStore

store = HubStore.from_config()  # finds hubshelf.toml
store.registry  # the keys under the root
```

## Commands

```text
hubshelf [--config PATH] [-v] <command>
```

| Command                    | What it does                                                        |
| -------------------------- | ------------------------------------------------------------------- |
| `doctor [--online]`        | Checks this machine and your project                                |
| `status [PATH...]`         | What to push, what changed on the Hub, strays and stale pointers    |
| `push [PATH...]`           | Uploads the tracked files new or changed here, then verifies them   |
| `fetch PATH...`            | Downloads tracked files, or brings back one that has only a pointer |
| `fetch --update [PATH...]` | Also replaces files that changed on the Hub but not here            |
| `verify [PATH...]`         | Compares the tracked files with their Hub copy (size and sha256)    |
| `cleanup [PATH...]`        | Frees disk: removes files verified on the Hub, leaving a pointer    |
| `prune-pointers [--yes]`   | Lists pointers whose file left the Hub; `--yes` removes them        |

The options:

- `status --remote` also lists the tracked files on the Hub that are not here.
- `push -m MESSAGE` sets the commit message, `--cleanup` removes the verified files afterwards
  (leaving pointers), and `--force` also keeps your version of files changed here and on the Hub.
- `fetch` takes files or folders (a folder means its tracked files, here and on the Hub) and
  refuses an untracked path. A file with a pointer comes back as the version the pointer records;
  `--latest` takes the Hub's current one instead.
- `fetch --update` with no path covers every tracked file. A file under a folder no repo serves is
  skipped and named, and the command exits 1.
- `cleanup` keeps the files it could not verify and lists them.

`doctor` works offline unless you pass `--online`. The other commands talk to the Hub; `status`,
`verify`, `cleanup` and `prune-pointers` only read from it.

Paths are relative to your current folder and must be under the root. With no path, `status`,
`push`, `verify` and `cleanup` cover everything tracked. `-v` also shows the library's info
messages, and warnings always go to stderr.

Exit codes: `0` success, `1` the operation failed (a failed push, an unreachable Hub, a FAIL in the
doctor, a `status` with any `unknown` row, a push refused because the Hub changed), `2` a wrong
command line or configuration. Ctrl+C ends with one line and status `130`.

### status

```text
$ hubshelf status
To push (new or changed here):
  (use "hubshelf push")
    results/a_seed2.csv  new here
    results/a_seed3.csv  differs

Changed on the Hub, not here:
  (use "hubshelf fetch --update" to take them)
    results/a_seed6.csv

Changed here and on the Hub (push refuses these):
  ("hubshelf push --force" overwrites the Hub copy)
    results/a_seed7.csv  changed here and on the Hub since this machine's last fetch or push

Deleted on the Hub (push refuses these):
  ("hubshelf push --force" uploads them again)
    results/a_seed8.csv

On the Hub only:
  (use "hubshelf fetch PATH" to bring one here)
    results/a_seed4.csv

Untracked (match no key, never uploaded):
  (add a key to hubshelf.toml to track one)
    results/notes.txt

Stale pointers (the file is gone from the Hub):
  (use "hubshelf prune-pointers" to list and remove them)
    results/a_seed5.csv.hfref

1 file(s) in sync.
```

`push` uploads exactly what the first section lists, and nothing else: untracked files are reported,
never uploaded. If a file's state cannot be determined (no repo is configured for its path, or the
Hub is unreachable) `push` stops and says which files and why.

### Two machines

Each machine remembers the version of each file it last fetched, pushed or found equal on the Hub
(its base, in `.hubshelf/state.json` under the root; the folder ignores itself in git). That is how
`status` tells "changed here" (`To push`) from "changed on the Hub" (another machine pushed a newer
version) and "changed in both places". `push` refuses while any file changed on the Hub, so a
machine with an old copy can never silently overwrite a newer push: take the Hub's version with
`fetch --update`, or keep yours with `push --force`. `--force` only overrides files you changed
here: a file that changed only on the Hub is never pushed back. A file that differs from the Hub and
was never fetched or pushed from this machine counts as changed in both places. A file this machine
saw on the Hub that someone deleted there is listed as deleted on the Hub, not as new here:
`push` leaves it out until you bring it back with `push --force` or delete it here. Each commit also
names the commit it was compared with, so the Hub itself refuses a push that raced another one; run
it again.

On a fresh machine nothing is local yet, so `status` alone shows nothing. `hubshelf status --remote`
also lists the tracked files on the Hub that this machine has neither as a file nor as a pointer,
and `hubshelf fetch PATH` brings any of them here. Committing the small `.hfref` pointers to git is
the other way to carry that list between machines.

### doctor

```text
$ hubshelf doctor
hubshelf doctor (read-only)

[✓] python           3.13.18 (need >= 3.13)
[✓] huggingface_hub  2.4.0
[✓] safetensors      0.8.0
[✓] config           ~/project/hubshelf.toml
[i] .env             no file at ~/project/.env
[!] token you/data   none of HF_TOKEN_DATA, HF_TOKEN, HUGGING_FACE_HUB_TOKEN is set
                     fix: add HF_TOKEN_DATA=... to .env
[✓] disk             46.6 GB free at ~/project/artifacts

5 PASS, 1 WARN, 0 FAIL, 1 INFO
1 issue(s) found.
```

`[✓]` is fine, `[!]` is a warning, `[✗]` is a failure and `[i]` is information. Warnings never fail
the doctor; only a `[✗]` gives a non-zero exit code. On a terminal that cannot show ticks the marks
are `+`, `!`, `x` and `i`. `--online` also checks that each configured repo is reachable and
private. The doctor is read-only and prints no token values. When something in your setup is wrong,
error messages tell you to run it.

## Which files are tracked

A file is **tracked** when its path under the root matches a key: the key's file, one of its
sidecars, or its `.done` marker. Everything else under a folder that a repo serves is **untracked**:
`status` lists it and nothing uploads it. To track a file, add a key for it.

- **Placeholders match a safe pattern** by default: letters, digits, `.`, `_` and `-`, never a
  slash and never a leading `.` (hidden files are never listed). So `best_s42 (copy).safetensors`
  is not tracked, and a template may not name a hidden file or folder. Give a key stricter
  patterns with `fields = { seed = "[0-9]+" }`. A placeholder used twice must match the same text
  both times.
- **Sidecars** (`sidecars = [".json"]`) travel with their file and are verified with it.
- **Markers** (`.done`) are pushed with their file by default and fetched back with it, so a fetched
  artifact arrives already complete. A marker on the Hub that describes another version of the file
  (a rerun pushed new data without marking it) is not kept, so the file does not count as complete.
  Write `marker = false` on a key to keep its marker local.
- **Never listed:** symlinks, hidden files and folders, `.tmp` files and `.hfref` pointers. Pointers
  are local state; they are shown through the files they stand for.

One rule decides this for `status`, `push` and `cleanup` (`Registry.is_tracked`), so they cannot
disagree about a file, and `resolve` refuses a field value its pattern does not match, so a script
cannot write a file that the command line would then call untracked.

## Making the command available

`pip install hubshelf` registers the `hubshelf` command in the active environment. Without it,
`python -m hubshelf` does the same thing wherever the package is importable.
