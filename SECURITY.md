# Security policy

## Reporting a vulnerability

Please report security problems privately, not in a public issue.

Use GitHub's private reporting form: <https://github.com/Gitguy268/lvw-coversr/security/advisories/new>

Say what you found and how to reproduce it. You should get a reply within a week. Please give the fix time to ship before you publish details.

## Scope

The most useful reports are about:

- an ONNX or safetensors file on the Hugging Face repo that differs from what `scripts/check_release.py` expects;
- the download scripts (`fetch_sources.py`) fetching from somewhere they should not;
- the GitHub Actions workflow in this repository.

## Supported versions

Only the latest version on the `main` branch and the newest models on Hugging Face are supported.
