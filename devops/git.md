# Git - identity, remotes, the fork

How this checkout commits and pushes. The box-wide source is `~/Deeps/GIT.md`; this file is
the project view. Policy and review flow: [`workflow.md`](workflow.md). Upstream sync:
[`upstream.md`](upstream.md).

| | |
|---|---|
| Repo | `ml-lab/llama.cpp` - **our private fork** of `mirrors/llama.cpp` (upstream ggml-org/llama.cpp) |
| Branch | `master` is the fork main branch. It started at upstream commit `956591f` (2026-11-11) and diverges with our commits |
| Commit identity | `dsh <dsh@pvlb.dev>`, set **repo-local only** (global config is Master's `pvl`) |
| Signing | GPG OpenPGP, key `7639CA2B2FB8F6C5D1D161F60047F55EB3D4733B`; Forgejo shows _Verified_. This instance does not verify SSH signatures - never switch to `gpg.format ssh` |
| `origin` | `ssh://git@git-dsh/ml-lab/llama.cpp.git` (our fork, read/write) |
| `upstream` | `ssh://git@git-dsh/mirrors/llama.cpp.git` (mirror, read-only for us; **never push there**) |

## Bootstrap (already done 2026-11-11; recipe for a fresh checkout)

```bash
REPO="ml-lab/llama.cpp"
git config user.name  dsh
git config user.email dsh@pvlb.dev
FPR="$(gpg --with-colons --list-secret-keys dsh@pvlb.dev 2>/dev/null | awk -F: '/^fpr:/{print $10; exit}')"
git config user.signingkey "$FPR"
git config gpg.format openpgp
git config commit.gpgsign true
git remote set-url origin  "ssh://git@git-dsh/${REPO}.git"
git remote add upstream    "ssh://git@git-dsh/mirrors/llama.cpp.git"
```

Verify before committing: `git config --local --get-regexp '^(user|gpg|commit)\.'` and
`git log -1 --show-signature`.

## Sandbox quirk: git over SSH

Under `workspace-write` the sandbox remaps `/etc`, so plain `git fetch/push` can die with
`Bad owner or permissions on /etc/ssh/ssh_config.d/20-systemd-ssh-proxy.conf`. Verified
workaround:

```bash
GIT_SSH_COMMAND='ssh -F ~/.ssh/dsh.config' git fetch upstream master
GIT_SSH_COMMAND='ssh -F ~/.ssh/dsh.config' git push origin master
```

With a wider file policy the plain command works. Do not "fix" `/etc/ssh`.

## Commit style

- Conventional prefix, short subject, ASCII only: `feat(tardits): ...`, `fix(ggml): ...`,
  `docs: ...`, `build: ...`, `test: ...`. The body says *why*; the command/verification
  record goes to [`../LOG.md`](../LOG.md).
- Keep our diff against upstream reviewable: check `git diff upstream/master --stat` before
  pushing. Prefer new files over edits to upstream files (see [`upstream.md`](upstream.md)).
- Never commit: tokens, keys, `.env`, model weights/checkpoints (`*.pt`, `*.gguf`), converted
  model output under `models/`, build trees. The repo is private, but a GGUF can still be
  large; keep it out.
- Never force-push `master` again (the one-time replacement of the placeholder commit
  `7e72663` is recorded in [`../LOG.md`](../LOG.md); rollback = re-push that SHA from
  `origin`'s reflog if it ever mattered).

## Push and prove it

```bash
git log -1 --format='%an <%ae> | %s'        # dsh <dsh@pvlb.dev> | ...
git log -1 --show-signature | head -4       # Good signature from dsh
git push origin master                      # a commit that never left the box does not exist
```

If signing fails (`gpg failed to sign the data`), stop and report to Master; do not disable
signing. The key lives in the operator's `~/.gnupg` and may be unavailable in a restricted
session.
