# Library guide

Use the library inside your scripts; the [command line guide](cli.md) covers `hubshelf.toml` and
the `hubshelf` command. Import from `hubshelf`: importing loads only the standard library, and
`huggingface_hub`, `safetensors`, torch and numpy are imported inside the functions that need them.

## Keys, templates and the root

A `Registry` maps keys to path templates under a root folder:

```python
from hubshelf import Entry, Registry

reg = Registry(
    {
        "model.best": Entry("models/{run}/best.safetensors", sidecars=(".json",)),
        "results.sweep": "results/sweep_seed{seed}.csv",
    },
    root="artifacts",
)
reg.resolve("results.sweep", seed=2)  # artifacts/results/sweep_seed2.csv
```

Usually you write the same thing in `hubshelf.toml` and build everything with
`HubStore.from_config()`; `store.registry` is the registry.

- The root is the `root` argument, else `$HUBSHELF_ROOT`, else the current folder. In
  `hubshelf.toml` it is relative to the file.
- You pass exactly the fields a key uses. A value must match the field's pattern (by default
  letters, digits, `.`, `_` and `-`, not starting with `.`) and can never be a slash, `..` or empty,
  so a key never points outside the root or at a hidden file. A field may not be named like a
  method parameter (`key`, `target`, `info`, `enable`, `latest`, `update`, `force`, `message`,
  `cleanup`, `check_hash`, `verified`).
- A key names one main file. An `Entry` adds sidecars that travel with it: each suffix replaces the
  main file's (`best.safetensors` plus `best.json`). `files(key, ...)` lists the main file first,
  and `exists` is true only when all are present.
- `locate(target)` treats a `str` as a key and a `Path` as a path, so a typo in a key raises
  `KeyError` instead of becoming a stray relative path.

A file is **tracked** when its path matches a key, one of its sidecars or its `.done` marker; only
tracked files are ever pushed. [The command line guide](cli.md#which-files-are-tracked) has the
details.

## Atomic writes and completion markers

`reg.atomic(key, ...)` (or `atomic_path(path)`) yields a temp file of its own beside the target
(`.<name>.<random>.tmp`, so two writers never share one), flushes it to the disk and renames it over
the target when the block ends. If the block raises, or you press Ctrl+C, the temp file is
removed and the old file stays, so a reader never sees a half-written file. It also removes the
key's marker first, so a rerun that crashes leaves no marker behind, and once the new file is in
place it removes the key's old `.hfref` pointer.

`reg.mark_complete(key, info=None, ...)` writes `<main file>.done` after the last write of a step:
JSON with a timestamp, the file's size and sha256 and any fields you add.
`reg.is_complete(key, ...)` is true while the marker still describes the file: the size by default,
the sha256 too with `check_hash=True`. After cleanup removed the file it stays true when the pointer
has the marker's sha256, so "skip finished steps" logic works without the data on disk. A marker
from an older version (no size or sha256) counts by existence. The marker is pushed and fetched with
its file unless the key says `marker=False`; a fetched marker whose sha256 is not the fetched file's
(a rerun pushed new data without marking it) is dropped with a warning, so the file is not complete.

## Repos and tokens

`HubStore` connects the registry to Hub repos:

```python
from hubshelf import HubStore, Repo

store = HubStore(
    reg,
    {
        "models": Repo("your-user/your-models", "model", strip_prefix=True),
        "results": Repo("your-user/your-results", "dataset"),
    },
)
```

Routes are root-relative folder prefixes; the longest match wins, and with `strip_prefix` the prefix
is left out inside the repo (`models/a/b.safetensors` becomes `a/b.safetensors`). A single `Repo`
sends every file to that repo. Creating a store contacts nothing.

Use private repos and one fine-grained token per repo with write access to that repo only, in the
`.env` next to `hubshelf.toml`:

```text
HF_TOKEN_YOUR_MODELS=...
HF_TOKEN_YOUR_RESULTS=...
```

For each repo hubshelf looks for `HF_TOKEN_<NAME>` (the repo name upper-cased, other characters
replaced by `_`, or `Repo(token_variable=...)`), then `HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN`. The
process environment beats the file. With no token, `huggingface_hub` falls back to its own stored
login. A `.env` that others can read is refused (`InsecureEnvFileError`). Token values are never
printed or logged: messages name variables only, and any token value the store used, or anything
shaped like `hf_...`, is masked in errors.

## Operations

- `fetch(key, enable=True, latest=False, update=False, ...)` downloads missing files and the
  marker, verified; a pointer pins its version.
- `push(key, message=None, cleanup=False, force=False, ...)` uploads new or changed files and the
  marker, then verifies them.
- `verify(key, ...)` compares the local files with the Hub.
- `cleanup(key, verified, ...)` deletes the files `verified` confirmed, leaving `.hfref` pointers.
- `status(key, ...)` gives one `FileStatus` row per file.
- `status_report(only=None, remote=False)` is like `git status` for the whole root.
- `push_tracked`, `verify_tracked`, `cleanup_tracked`, `fetch_tracked` and `fetch_paths` do the
  same for paths, as the command line uses them.
- `prune_pointers(dry_run=True)` lists, or removes, pointers whose file left the Hub.
- `probe()` says whether each repo is reachable and private.

Fetching is off unless you pass `enable=True` or create the store with `enable_fetch=True`, and a
file that is already here is never fetched again unless you ask for `update=True`. A status row has
one of these states: `in_sync`, `local_newer` (changed here), `remote_changed` (changed on the
Hub), `diverged` (changed in both places, or differing and never seen here), `remote_deleted`
(here, and deleted on the Hub since this machine saw it there), `remote_only`, `local_only`,
`missing` or `unknown`.

## Two machines

Each machine keeps the version of each file it last fetched, pushed or found equal on the Hub (its
base) in `.hubshelf/state.json` under the root; the folder ignores itself in git. Against that base,
`status` tells "changed here" from "changed on the Hub". `push` refuses `remote_changed`,
`diverged` and `remote_deleted` files and uploads nothing; `force=True` keeps this machine's
version of the `diverged` ones and uploads the `remote_deleted` ones again, and a `remote_changed`
file is never uploaded, forced or not. `fetch(..., update=True)` takes
the Hub's version of the files that changed only there and never replaces a diverged one. Each
commit also names the commit it was compared with (`parent_commit`), so the Hub refuses a push that
raced another one.

A typical split: the GPU box writes with `reg.atomic`, marks the step complete and pushes; the
laptop fetches and finds `reg.is_complete(...)` true. `result.input_record()` gives
`{path: {"sha256", "revision"}}` for every downloaded file, which you can store in the next step's
marker as its input. On a fresh machine, `status_report(remote=True)` lists the tracked files on
the Hub.

## Pointers and cleanup

Cleanup deletes a local file only when the push or verify result you pass reported `ok`, lists the
file as verified, and the file still has that sha256 now. It leaves `<file>.hfref`: JSON with the
path, sha256, size and the commit the copy was verified at. `reg.state(key)` is then `pointer`. A
later fetch restores exactly that version (downloaded at that commit, checked against the sha256)
even if a newer one was pushed since; `latest=True` takes the current one. A pointer next to a file
that is present (left over, or brought in by a `git pull`) is out of date and pins nothing. Markers
and pointers are never deleted by cleanup. Pointers are small enough to commit to git.

A pointer goes stale when its file is gone from the Hub: missing from the commit the pointer
names and from the latest commit. A file deleted only from the latest commit can still be fetched
at the pointer's commit, and a pointer whose commit no longer exists (after the Hub history was
squashed) still has its file at the latest commit; both pointers stay. Only pointers of tracked
files are considered, the same ones `status` shows.
`status_report()` lists stale pointers, and `prune_pointers(dry_run=False)` removes them; nothing is
removed when any pointer cannot be checked.

## Failures are results

Network, authentication and Hub errors never raise: the call returns a result with `ok=False` (or
`unknown` rows) and the reason in `error` or `errors`, and logs a warning on the `hubshelf` logger
(see it with `logging.basicConfig(level=logging.INFO)`). Unknown keys and wrong fields still raise,
because those are bugs in your code, and Ctrl+C is never swallowed.

Where a script must stop on a failure, chain `raise_for_error()`: it raises `HubError` with the
reasons and otherwise returns the result.

```python
store.push("results.eval", run="r1").raise_for_error()
```

## Safety checks

- A download lands in a scratch folder next to its destination and is moved into place only when
  its size and hash match the Hub's (LFS sha256, or the git blob id for small files).
- `push` refuses a repo that is not private unless the store has `allow_public=True`, and more than
  `max_push_files` new or changed files for one repo in one call (each repo is counted on its own).
- Uploads go in batched commits, so an interrupted push is finished by running it again. A failed
  commit is retried on network errors, 429 and 5xx (`push_attempts`, default 3), never on a bad
  token or a missing repo; if it still fails, `errors` says how many files reached the Hub.
- `push_tracked` uploads only tracked files and nothing at all when a file's state is unknown.
- Each local file is hashed once per call, however many steps look at it, except that cleanup
  hashes a file again right before deleting it, on purpose.

## Clean Ctrl+C

`interrupt.cleanup_scope(fn)` runs `fn` when a block ends, however it ends; atomic writes and
downloads use it. Wrap your entry point with `sys.exit(interrupt.run_main(main))`: Ctrl+C prints one
line to stderr and exits with status 130, without a traceback.

## Weights (extra `weights`)

`hubshelf.weights.save_weights(path, tensors, config, meta=None, framework="pt")` writes
`x.safetensors` plus an `x.json` sidecar holding `schema_version`, your `config` (a dict or a
dataclass) and free-form `meta`. The old marker and sidecar go first and the new sidecar last, so a
crash leaves weights without a sidecar, which `load_weights` refuses, never weights with the wrong
config or an old marker calling them complete.
`load_weights(path, expected=None, ignore=(), framework="pt", device="cpu")` returns
`(tensors, config)` and raises `ConfigMismatchError` naming the first differing field before it
returns any tensor; configs are compared as JSON stores them (tuples as lists, `Path` as text).
`framework` is `"pt"` (torch) or `"np"` (numpy).

## Reference

| Module               | Main names                                                              |
| -------------------- | ----------------------------------------------------------------------- |
| `hubshelf`           | `Registry`, `Entry`, `HubStore`, `Repo`, `HubError`, `RepoProbe`        |
| `hubshelf` (results) | `FetchResult`, `PushResult`, `FileStatus`, `PointerPruneResult`         |
| `hubshelf.config`    | `load_config`, `find_config`, `Config`, `ConfigError`                   |
| `hubshelf.atomic`    | `atomic_path`, `write_text_atomic`, `write_bytes_atomic`                |
| `hubshelf.markers`   | `mark_complete`, `is_complete`, `read_marker`, `clear_marker`           |
| `hubshelf.pointers`  | `Pointer`, `pointer_path`, `read_pointer`, `write_pointer`              |
| `hubshelf.state`     | `load_bases`, `record_bases`: this machine's base version of each file  |
| `hubshelf.sync`      | `status_row`, `sync_state`: a file's state from its two copies and base |
| `hubshelf.env`       | `token_for`, `token_variable`, `token_names`, `load_env`                |
| `hubshelf.interrupt` | `run_main`, `cleanup_scope`                                             |
| `hubshelf.weights`   | `save_weights`, `load_weights`, `read_sidecar`, `ConfigMismatchError`   |
| `hubshelf.doctor`    | `run_checks`, `render`, `exit_code` and the `check_*` functions         |
| `hubshelf.cli`       | `main` and the `render_*` functions                                     |

The docstrings hold the details. Environment variables:

| Variable                 | Meaning                                                           |
| ------------------------ | ----------------------------------------------------------------- |
| `HUBSHELF_CONFIG`        | The `hubshelf.toml` to use (default: the nearest one)             |
| `HUBSHELF_ENV`           | The `.env` file (default: next to `hubshelf.toml`, else `./.env`) |
| `HUBSHELF_ROOT`          | Default root of a `Registry` built in code                        |
| `HF_TOKEN_<NAME>`        | A repo's own token, looked up first                               |
| `HF_TOKEN`               | The token for every repo, looked up next                          |
| `HUGGING_FACE_HUB_TOKEN` | The older name for `HF_TOKEN`, looked up last                     |

## Testing without a network

`HubStore(reg, repos, api=fake, download=fake_download)` accepts stand-ins. The fake needs
`repo_info`, `get_paths_info`, `create_commit` and, for `status_report(remote=True)`,
`list_repo_files`; the download function takes `(repo_id, repo_type, path_in_repo, revision,
local_dir)` and returns the path. See `tests/helpers.py` and `examples/offline_demo.py`. The test
suite uses such a fake and never reaches the Hub.
