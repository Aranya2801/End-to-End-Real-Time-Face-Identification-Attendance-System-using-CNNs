# Contributing

Thanks for considering a contribution — this project spans CV/ML, backend,
frontend, and infra, so contributions of any size in any of those areas are
welcome.

## Getting Started

1. Fork the repo and clone your fork
2. Follow `docs/deployment-guide.md` → "Local Development" to get all three
   services running
3. Create a branch: `git checkout -b feat/short-description` (or `fix/`,
   `docs/`, `chore/`)
4. Make your changes, with tests
5. Open a PR against `develop` (not `main` — `main` tracks releases)

## Code Style

| Area | Tooling | Run with |
|---|---|---|
| Backend (Python) | `ruff` + `black` | `ruff check app tests && black app tests` |
| AI Engine (Python) | `ruff` | `ruff check src tests` |
| Frontend (TypeScript) | `eslint` + `tsc` | `npm run lint && npm run type-check` |

CI runs all of the above on every PR — please run them locally first so
review cycles aren't spent on formatting nits.

## Commit Messages

We loosely follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(backend): add manual attendance override endpoint
fix(ai-engine): correct EAR calculation for closed-eye edge case
docs(readme): clarify GPU requirement for ai-engine
```

## Testing Expectations

- **Backend**: new endpoints need at least one happy-path and one
  failure-path test in `backend/tests/`. Business logic in
  `app/services/` should be unit-tested independent of the API layer
  (see `test_attendance.py` for the pattern).
- **AI Engine**: pure-logic changes (matcher, liveness state machine,
  alignment math) need CPU-only tests. Changes touching ONNX
  inference paths should be marked `@pytest.mark.gpu` and noted in the PR
  description, since CI doesn't run them (see `.github/workflows/ci.yml`).
- **Frontend**: component changes should at minimum not break
  `npm run build`; Playwright E2E coverage for new pages is encouraged
  but not yet required project-wide (see ROADMAP.md).

## Database Changes

Any change to `backend/app/models/*.py` needs a matching Alembic migration:

```bash
cd backend
alembic revision --autogenerate -m "describe the change"
# review the generated migration before committing — autogenerate is a
# starting point, not a guarantee of correctness
alembic upgrade head  # verify it applies cleanly
```

Also update `database/schema.sql` to match, since that file is the
canonical human-readable schema reference.

## Adding a New Recognition/Liveness Backend

The pluggable-backend pattern (`src/recognition/arcface_model.py`,
`facenet_model.py`) is intentional — if you're adding a new backend:

1. Implement the same `load()` / `embed()` interface
2. Wire it into `src/benchmarking/benchmark.py`'s backend dispatch
3. Add a row to the comparison table in `docs/model-guide.md`
4. Don't change the default (`RECOGNITION_BACKEND=arcface`) without
   discussion in an issue first — that's a behavior change for every
   existing deployment.

## Reporting Bugs / Requesting Features

Use the issue templates — they ask for exactly the context maintainers
need to triage quickly. For security vulnerabilities, see `SECURITY.md`
instead of opening a public issue.

## Code of Conduct

This project follows the `CODE_OF_CONDUCT.md`. Please read it before
participating.
