# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

## Threat Model & Local-First Defaults

- **Offline by default:** Core DSP analysis ("The Ear"), Formal Music Kernel checking, and SFZ rendering perform no outbound network requests and collect zero telemetry.
- **Loopback-only local UI:** The optional recording studio web UI (`bandleader.vocalist.studio_app`) binds strictly to `127.0.0.1` and is not intended to be exposed on public networks.
- **Untrusted model outputs:** Decisions returned by optional local LLMs or ONNX routers are validated fail-closed against strict schemas, musical ranges, and physical constraints before synthesis.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.
Instead, use GitHub Private Vulnerability Reporting on this repository (Security tab -> Report a vulnerability) or contact the maintainer directly.

Please include:
- A clear description of the issue and affected module.
- Minimal reproduction steps (without copyrighted audio attachments).
- Expected vs. actual behavior.
