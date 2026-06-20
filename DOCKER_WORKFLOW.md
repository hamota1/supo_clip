# SupoClip Docker workflow

Use `run.ps1` for normal local work:

```powershell
.\run.ps1 up
```

Source code is mounted into the containers, so normal edits do not require a
rebuild. `up` retires BuildKit cache older than seven days and targets an 8 GB
ceiling; around 4 GB is shared with the active images and cannot be removed
without removing those images. Rebuild only when a dependency manifest or
Dockerfile changes:

```powershell
.\run.ps1 build-backend
.\run.ps1 build-frontend
.\run.ps1 build
```

Useful maintenance commands:

```powershell
.\run.ps1 status
.\run.ps1 doctor
.\run.ps1 test
.\run.ps1 clean
```

`clean` retires week-old build cache and never removes volumes. `clean-deep`
removes all build cache and unused images, so the next dependency rebuild may
need downloads; it still preserves volumes and running services. Never use
`docker compose down -v` unless all database and runtime data should be deleted
intentionally.
