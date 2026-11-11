# LOG - change history (newest last)

Format: date/title, **Changed**, **Verified**, **Rollback**. Detail lives in
[`devops/state.md`](devops/state.md); git history has the diffs.

## 2026-11-11T18:00Z - Project kickoff: fork bootstrap, map, devops files

- **Changed:**
  - `ml-lab/llama.cpp` turned into a real fork: fetched
    `ssh://git@git-dsh/mirrors/llama.cpp.git` (master `956591f`), reset the local `master`
    to it, replaced Master's placeholder commit `7e72663` on `origin` with
    `git push --force-with-lease=master:7e72663… origin master`.
  - repo-local identity `dsh <dsh@pvlb.dev>`, GPG signing (`gpg.format=openpgp`,
    `commit.gpgsign=true`, key `7639CA2B…B3D4733B`); `origin` ->
    `ssh://git@git-dsh/ml-lab/llama.cpp.git`, `upstream` ->
    `ssh://git@git-dsh/mirrors/llama.cpp.git`.
  - added `AGENTS.md` (map + trigger table), `TARDITS.md` (human pitch), `devops/`
    (`state.md`, `upstream.md`, `gguf-bridge.md`, `tardits.md`, `runtime.md`, `build.md`,
    `android.md`, `cxx.md`, `workflow.md`, `git.md`, `research/`, `reference/`,
    `input/README.md`), `input -> devops/input` symlink, `.gitignore` additions.
  - vendored upstream `AGENTS.md` to `devops/reference/upstream-AGENTS.md` (our root map
    replaces it in-tree).
- **Verified:** `git ls-remote origin` -> `956591f4570aa6636895d90439892fef7c075b17`;
  `ssh -F ~/.ssh/dsh.config -T git@git-dsh` -> "Hi there, dsh!"; GPG secret key present;
  stock CPU build recipe verified (see `devops/build.md`); `git status` clean before this
  commit.
- **Rollback:** `git push --force-with-lease=master:956591f… origin 7e72663` restores the
  placeholder; this commit is reverted with `git revert <sha>` (docs only, no system change).
- **Note:** the one-time placeholder replacement is the only force-push on `master`; from
  here on, `master` moves forward only (see `devops/git.md`).
