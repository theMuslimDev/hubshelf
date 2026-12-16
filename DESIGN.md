# Design notes

## Why I built this

I train models on one machine and analyse the results on another. I kept solving the same small
problems by hand: where does this file live, did that step actually finish, is the copy on the Hub
the one I have, did the other machine push something newer, and can I free the disk now. hubshelf
is that glue: a command first, with the library underneath for work inside a script. It is not
trying to replace DVC or MLflow.

## Decisions that are not obvious

- **A `str` is always a key and a `Path` is always a path.** Guessing from the shape of the string
  means a typo quietly becomes a stray relative path. A `KeyError` is cheaper.
- **The network is off until I ask.** Creating a store calls nothing, and a fetch with everything
  present contacts nothing.
- **Hub errors become result objects, not exceptions, but stopping is one call away.** A long
  training run should not die because the network blipped, so a failed push or fetch returns
  `ok=False` with the reason. A script that must not carry on (before it cleans up, say) chains
  `raise_for_error()`, and the command exits 1. Mistakes in my own code (unknown key, wrong fields)
  still raise.
- **Each machine remembers what it last saw.** Without a base version, "my file differs from the
  Hub" cannot tell "I changed it" from "the other machine pushed something newer", and pushing the
  stale copy silently overwrites the new one. The base sha of every file lives in a gitignored
  `.hubshelf/state.json`; a file that differs and has no base counts as changed in both places, and
  push refuses those unless forced. The Hub's `parent_commit` check backs this up for two pushes
  that race.
- **A pointer pins a version.** Fetching a cleaned-up file brings back the version its pointer
  records, not whatever is newest, so results written next to it still match it.
- **Verify, then delete.** Cleanup only touches files the same push or verify call proved equal,
  re-hashes each one first, and leaves a `.hfref` pointer.
- **A marker is tied to its file's bytes.** It records size and sha256, so a rerun that rewrites the
  file is not "complete" by accident, and it stays answerable after the data moved to the Hub,
  through the pointer's sha256.
- **Windows is a constraint, but untested.** No `os.kill` probes and no `fcntl`, and the `.env`
  permission check is skipped there. It has never run on Windows: `Path.replace` fails when the
  target file is open in another program, so an atomic write over an open file will fail there.
- **One `hubshelf.toml` holds the setup.** The keys, the root and the repos are written once and
  read by both the library and the command, so there is nothing to keep in sync. It is plain TOML,
  read with the standard library, so reading it never runs code.
- **Tracked means "matches a key".** What `status` reports and `push` uploads is decided by one rule
  (`Registry.is_tracked`). A stray file under a routed folder is reported as untracked and never
  published, because "everything under a folder" is how a half-written file or a copy of a `.env`
  gets uploaded. Placeholders match a safe pattern, not "any text".
- **Markers travel with their file.** Otherwise a fetched artifact is not complete on the second
  machine and "skip finished steps" logic redoes the work. A key can opt out.
- **The doctor advises; it does not gate.** Warnings never fail it, and the library does not run it
  before each call. The real hard stops (a group-readable `.env`, a failed auth) fail loudly on
  their own and point at it.
- **A readable `.env` is refused, not warned about.** The library logs nothing by default, so a
  warning would never be seen.

## Left out

Multi-user locking (an earlier run-lock module only recorded that a run was active and was removed),
regenerable-data pruning (a module that deleted files it could not prove were rebuildable was
removed), version history beyond Hub commits, resumable or parallel transfers, and deleting anything
on the Hub.
