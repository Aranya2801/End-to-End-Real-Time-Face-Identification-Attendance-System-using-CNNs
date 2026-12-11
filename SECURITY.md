# Security and privacy

## Reporting a problem

Please report security issues privately through GitHub (Security tab,
"Report a vulnerability") rather than in a public issue.

## Running this with real people

This system stores biometric data. Face embeddings cannot be turned back
into a photo directly, but they identify a person and are treated as
sensitive personal data under India's DPDP Act 2023, the EU GDPR (Art. 9)
and laws like Illinois BIPA.

- Get informed consent before enrolling anyone, and offer an alternative
  (manual attendance) to people who do not consent.
- `data/` holds the attendance database, the gallery file with all
  embeddings and the face snapshots of every sighting. Restrict access to
  it and include it in your retention policy. It is in `.gitignore`.
- When someone leaves, `DELETE /api/people/{id}` removes their templates.
  Their old snapshots stay in `data/snapshots/` until you delete them.
- Set `api.api_key` (or `FA_API__API_KEY`) before the API is reachable
  from any other machine. Without it the API has no authentication. Put it
  behind HTTPS (e.g. a reverse proxy) if it leaves the local network.
- Liveness checks are off by default. Without a trained anti-spoof model,
  a printed photo of an enrolled person can be enough to mark them present.
  Do not use the default configuration for access control.
- Pick the recognition threshold from your own validation data
  (docs/experiments.md, E4) and write down the FPIR it corresponds to.
