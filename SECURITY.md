# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability, **please do not open a public
GitHub issue.** Instead, use GitHub's private vulnerability reporting:

> Repository → Security tab → "Report a vulnerability"

Or email the maintainers directly (replace with your real security contact
before publishing this repo): **security@your-domain.com**

Please include:

- A description of the vulnerability and its potential impact
- Steps to reproduce (proof-of-concept code is appreciated)
- Affected component(s): backend / ai-engine / frontend / deployment configs

We aim to acknowledge reports within 72 hours and provide a remediation
timeline within 7 days of confirmation.

## Supported Versions

| Version | Supported |
|---|---|
| `main` (latest) | ✅ |
| Tagged releases < 6 months old | ✅ |
| Older releases | ❌ |

## Specific Considerations for This Project

This system processes **biometric data** (face embeddings) and controls
**physical access logging** for real people. Beyond general application
security, please pay particular attention to:

### Biometric data handling

- Face embeddings in `face_embeddings.embedding` are derived, irreversible-
  by-design feature vectors, not raw images — but they are still considered
  biometric identifiers under most regulatory frameworks (GDPR Art. 9,
  Illinois BIPA, etc.). Treat the database backup/restore pipeline, not just
  the live API, as in-scope for access control.
- `source_image_path` retains raw enrollment photos for retraining purposes
  (see `docs/dataset-guide.md`). If your jurisdiction or org policy
  requires data minimization, consider disabling raw-image retention and
  storing only the embedding.
- Implement a data retention/deletion policy for departed
  employees/students beyond just `is_active = false` — the
  `DELETE /api/v1/faces/{user_id}` endpoint exists specifically for this.

### Anti-spoofing is a security control, not just a UX feature

If you disable `LIVENESS_ENABLED` or lower `MATCH_THRESHOLD` /
`ANTISPOOF_THRESHOLD` for convenience during a demo, **do not deploy that
configuration to control physical access** without understanding the
trade-off. Document any threshold changes and their rationale in your
deployment's change log.

### Internal-only endpoints

`POST /api/v1/attendance/log` and `GET /api/v1/cameras` are intentionally
not JWT-protected (see `docs/api-guide.md`) — they're designed to be
reachable only on the private Docker/Kubernetes network shared with the
`ai-engine` service. **Never expose these directly through a public
ingress or load balancer.** Audit your reverse-proxy/ingress rules to
confirm this.

### Secrets

- Rotate `SECRET_KEY` and all default seed-data passwords (see
  `database/seed.sql`) before any non-local deployment.
- `.env` is gitignored — verify it stays that way before pushing; consider
  adding a pre-commit hook (`gitleaks` is already wired into
  `.github/workflows/security-scan.yml` for CI-side coverage).

## Disclosure Policy

We follow coordinated disclosure: once a fix is available, we'll publish a
GitHub Security Advisory crediting the reporter (unless anonymity is
requested) and request a CVE if applicable.
