# Terminal-Bench runner

The runner packs official Harbor tasks into squashfs images, then solves and
grades them in separate Linux sandboxes. The six CLI agents are `claude`,
`codex`, `agy`, `dsh`, `kimi`, and `kiro`. Each trial installs its CLI inside
its agent image.

## Before running

- Use Linux with unprivileged user namespaces, `/dev/fuse`, and subordinate
  UID and GID ranges for your user. Put `newuidmap`, `newgidmap`, `unshare`,
  `nsenter`, `ip`, `pasta` (from `passt`), `squashfuse`, and `mksquashfs` on
  `PATH`. `mksquashfs` must support `-tar`. Docker access is required for
  `build`, not for `run`.
- Use a Python environment with this version of `sagent` installed, and put
  `uvx` on `PATH` to download tasks with Harbor.
- Sign Claude and Codex into their own CLIs using file-backed logins. Kimi
  needs its Console key in `KIMI_MODEL_API_KEY` or the `kimi-model` entry under
  `config_dir()/rekursiv-ai/secrets/`. It does not use `KIMI_CODE_API_KEY`.
  Credentials reach the agent sandbox. Run only tasks you trust with access
  to those credentials, and keep the output directory private.

## Download, build, and run one task

Use a new data directory for a clean task cache. Harbor's `--cache` is
required: it puts the task in the suite/name/digest layout the runner expects.
Set `root` and `out` to writable paths on the host.

Select the launcher for your Python environment. For an installed package:

```bash
runner=(python -m sagent.scripts.terminalbench)
```

```bash
umask 077
root=/opt/scratch/datasets/terminalbench-mendota-replication
out=/opt/scratch/artifacts/sagent/terminalbench-mendota-replication
suite=terminal-bench-science
task=mendota-ice-phenology
mkdir -p "$root/harbor/tasks" "$out"
uvx harbor@0.30.0 tasks download "$suite/$task" \
  --cache --output-dir "$root/harbor/tasks"
"${runner[@]}" build \
  --suite "$suite" --task "$task" --packages "$root/harbor/tasks" \
  --images "$root/images"
```

Use `run` to solve and grade. The runner caps each agent at 100 minutes by
default, or the task's time limit if that is shorter. Reuse the same images
for all three agents:

```bash
for agent in claude codex kimi; do
  flags=()
  if [[ "$agent" == kimi ]]; then
    flags=(--model k3.1-pro --effort high)
  fi
  "${runner[@]}" run \
    --suite "$suite" --task "$task" --images "$root/images" \
    --out "$out" --agent "$agent" --trials 1 --jobs 1 \
    --per-trial "${flags[@]}" || break
done
```

- Inspect `solve.json` and `grade.json` under
  `--out/<suite>/<agent setup>/<task>/0/`. The solver's exit code and the
  verifier's reward are separate; a runner process can exit successfully
  even when the trial failed.
- Read `logs/agent/setup.txt` or `logs/agent/stdout.txt` locally to diagnose
  a solve; do not publish those logs without checking for credentials.
