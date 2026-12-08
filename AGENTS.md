# Project working directory

The user has designated `D:\files\github\Generalist-Gaming-Agent` as the canonical working directory for all future work on this project.

- Run shell commands with an explicit `workdir` of `D:\files\github\Generalist-Gaming-Agent` (or a necessary subdirectory).
- Read, edit, generate, and save this project's files under this root.
- Do not resume project work in `D:\files\github\gaimu_agento`, even if a chat's initial cwd still points there.
- Read `HANDOFF.md` for collector operations and preserved collection state.
- The user explicitly requested removal of the old local `data` contents and replacement with the portable collection/audit/curation toolkit. `data/collector` and launchers are tracked; generated data and state remain ignored.
- The final recursive deletion was rejected by execution policy on 2026-12-08. Old local datasets still remain; do not claim deletion completed or bypass the policy using another mechanism. The user may manually remove the old generated directories while retaining the toolkit.
- Use `data/Start.cmd` for the new resumable pipeline. Do not restart the obsolete collector/watchers or restore their removed login shortcuts. Do not automatically start a fresh 490GB download after this cleanup.
- The reproducibility manifest is `config/collection.lock.json`. Build tools and temporary tests live in `.tools`, not the published data directory.
- Historical logs and reports may mention the previous root. Resolve their project-relative paths against the canonical root.

This applies to this project, not unrelated projects.
