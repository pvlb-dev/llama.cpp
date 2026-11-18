# Upstream - what we forked, how we sync, what we touch

The map is [`../AGENTS.md`](../AGENTS.md); remotes/identity: [`git.md`](git.md); live pinned
commit: [`state.md`](state.md).

## What we forked

| | |
|---|---|
| Upstream source | `mirrors/llama.cpp` - Forgejo mirror of `ggml-org/llama.cpp` (Master keeps the mirror synced; we never push to it) |
| Fork point | `956591f4570aa6636895d90439892fef7c075b17`, 2026-11-11 (`ci : remove dead snakes (#32084)`) |
| ggml | vendored **in-tree** under `ggml/` (no submodule - `.gitmodules` is empty), refreshed by `scripts/sync-ggml.sh` from a sibling ggml checkout. The in-tree copy is **newer** than `mirrors/ggml` (a shallow sync would regress it), so the tree is the source of truth for kernels |
| Local repo | `origin` = `ssh://git@git-dsh/ml-lab/llama.cpp.git`, `upstream` = `ssh://git@git-dsh/mirrors/llama.cpp.git` |
| History | full (410 MiB pack, ~109k objects) - needed for merges and `git blame` |
| Branch model | `master` is our fork main branch (upstream commit + our commits); feature branches for C++ changes |

## Sync policy

Sync **deliberately**, not automatically: on a schedule or before starting code work.

```bash
GIT_SSH_COMMAND='ssh -F ~/.ssh/dsh.config' git fetch upstream master
git log --oneline master..upstream/master | head        # what is coming
git switch -c sync/upstream-2026-12 && git merge upstream/master
# resolve, rebuild, test, then merge the branch into master
```

- `master` gets merges, **never rebases** and never force-pushes (see [`git.md`](git.md)).
- Keep the tree green between syncs: a sync branch must pass the build + `ctest` before merge.
- After a merge: update the pinned commit in [`state.md`](state.md) and the LOG entry with
  `git diff upstream/master --stat`.
- If the mirror lags GitHub, ask Master rather than adding a second remote.

## Conflict policy (expected collisions)

| Path | Rule |
|---|---|
| `AGENTS.md` (root) | **Ours wins.** Upstream's contributor guide is vendored at [`reference/upstream-AGENTS.md`](reference/upstream-AGENTS.md); refresh it with `git show upstream/master:AGENTS.md > devops/reference/upstream-AGENTS.md` and keep our root map. |
| `devops/**`, `TARDITS.md`, `LOG.md` | Ours (new files) - no conflicts expected |
| `convert_tardits_to_gguf.py` | Ours (new file); upstream's `convert_hf_to_gguf.py` untouched |
| `src/llama-arch.{h,cpp}`, `src/models/models.h`, `src/llama-model.cpp`, `src/llama-model-saver.cpp` | Small registration hunks; on conflict re-apply our enum/map/switch entries, then run `test-llama-archs` |
| `src/models/tardits.cpp` | New file - no conflict |
| `tests/CMakeLists.txt` | One `llama_test(...)` line; re-add if upstream rewrites the block |
| `.gitignore` | our block is appended at the end; re-append if upstream rewrote the tail |
| `ggml/**` (M3+) | `cd_mul` op hunks; keep them minimal and last |

Rules of thumb: prefer new files over edits; after every merge run
`git diff upstream/master --stat` and keep our delta reviewable (Master reviews it).

## Patch surface (update when it changes)

New files (ours): `AGENTS.md`, `TARDITS.md`, `LOG.md`, `devops/**`,
`convert_tardits_to_gguf.py`, `src/models/tardits.cpp`, `tests/test-tardits-parity.cpp`.

Modified upstream files (keep this list short): `src/llama-arch.h`, `src/llama-arch.cpp`
(two arch enums: `tardits`, `tardits-hyper`),
`src/models/models.h`, `src/llama-model.cpp`, `tests/test-llama-archs.cpp` (exclude the arch
from the synthetic fixture), `tests/CMakeLists.txt`, `.gitignore`, and (M2b, done)
`ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cpu/{ops.h,ops.cpp,ggml-cpu.c}` for
the fused `ggml_tardits_scan` (level 1 RAT), `ggml_tardits_scan_cd` (levels 2-4 RAT) and
`ggml_cd_mul` ops. `tesseract` added `LLM_ARCH_TESSERACT`, two bridge tensor enums and explicit
string-key `get_key` template instantiations in `src/llama-model-loader.cpp`.
Not touched: `src/llama-model-saver.cpp` (save is disabled for `tardits` instead) and
`src/llama-hparams.*` (state size is derived from the existing ssm fields).

## Upstream contribution policy (read before touching upstream code)

The vendored guide says, and we follow for code that lives in their files:

- **No autonomous-agent upstream PRs.** This is a private fork; if Master ever wants the arch
  upstreamed, a human drives that discussion - check issues/PRs first, expect pushback on a
  niche research arch. Do not open PRs or comment on behalf of the operator.
- **ASCII only** in code and comments, sparse comments, no unicode arrows/dashes, simple wording.
- **Do not submit code you do not understand** - our version: do not commit a line you cannot
  explain to Master.
- Feature requests need an issue first (upstream norm); for us, our own issue in `ml-lab/llama.cpp`.

## What we never do

- push to `upstream`/`mirrors`; rewrite upstream history; add submodules; vendor model files;
  bulk-reformat upstream sources; "fix" their style in passing.
