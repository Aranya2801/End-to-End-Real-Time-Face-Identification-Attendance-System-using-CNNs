# Roadmap

This roadmap reflects realistic, sequenced priorities — not an aspirational
wishlist. Items move from "Planned" to "In Progress" to `CHANGELOG.md` as
they land.

## Now (v1.x)

- [ ] Cursor-based pagination on list endpoints (currently offset-based,
      which doesn't scale past ~100K records)
- [ ] Playwright E2E suite covering the core dashboard flows
      (login → view attendance → enroll a face)
- [ ] `/healthz` HTTP endpoint for the AI engine worker (currently a queue
      consumer with no HTTP surface — fine for Docker healthchecks, not
      sufficient for a Kubernetes liveness probe behind a load balancer)
- [ ] Postgres/Redis Prometheus exporters wired into the default compose
      stack (currently documented but commented out — see
      `monitoring/prometheus.yml`)
- [ ] Configurable multi-shift re-entry policy (currently a single
      check-in/check-out pair per day; some orgs need lunch-break
      re-entry tracking)

## Next (v1.x – v2.0)

- [ ] pgvector or dedicated vector-DB migration path for galleries beyond
      ~100K identities (see `docs/architecture.md` → "Scaling the
      Recognition Gallery")
- [ ] Mobile companion app (kiosk mode) for tablet-based entry points
      that don't have a dedicated IP camera
- [ ] Face mask detection auxiliary model (RMFD-trained) for sites with
      mask-wearing policies, feeding a relaxed-threshold recognition path
- [ ] Per-department configurable attendance rules (currently shift +
      holiday rules are global/per-user, not composable per department)
- [ ] Self-service employee portal (view own attendance history, flag a
      missed check-out for review) — currently admin-only via overrides

## Later / Exploratory

- [ ] On-device edge inference option (NVIDIA Jetson) for sites without
      reliable connectivity to a central GPU server
- [ ] Federated enrollment across multiple sites with a shared identity
      gallery but site-local attendance rules
- [ ] Active learning loop: low-confidence accepted matches flagged for
      human review, feeding back into periodic re-training
- [ ] SSO / SAML integration for enterprise identity provider login
      (currently email+password JWT only)

## Explicitly Out of Scope (for now)

- Payroll system integration — attendance data export (CSV/API) is
  supported; direct integrations with specific payroll vendors are not,
  since that surface area is unbounded without a specific target vendor.
- On-prem Terraform for AWS/Azure/GCP — see `docs/deployment-guide.md` for
  the service-mapping table instead; maintaining tested IaC for three
  clouds without real cloud accounts to validate against isn't honest
  to commit to.

---

Have a priority you'd like to see moved up? Open a
[Feature Request](.github/ISSUE_TEMPLATE/feature_request.md) — roadmap
ordering is genuinely influenced by what people actually ask for.
