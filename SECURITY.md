# Security Policy

## Supported versions

This is a pre-1.0 portfolio/reference project, not a maintained
production package with a support matrix. Security fixes, if any, land
on the `main` branch only.

| Version | Supported |
| ------- | --------- |
| 0.x (main) | yes |

## Reporting a vulnerability

If you find a security issue (dependency vulnerability, credential
handling problem, injection risk in the API, etc.), please report it
privately rather than opening a public issue:

- Open a [GitHub Security Advisory](../../security/advisories/new) on
  this repository, or
- Email the maintainer directly (see the profile on the commit
  history / repository owner) with a description and reproduction
  steps.

Please allow a reasonable window to investigate and patch before any
public disclosure.

## Known, deliberate non-hardening in this repo

Worth stating plainly rather than discovering by surprise: this is a
portfolio project, and some things a production deployment would
require are intentionally out of scope here — see `docs/deployment.md`'s
"What's genuinely not done here" section (no TLS/reverse-proxy config,
`/train` and `/retrain` unauthenticated and unwired, default
`postgres`/`postgres` credentials in `docker-compose.yml`). None of
this should be carried into a real deployment without hardening it
first.
