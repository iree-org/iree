# GitHub Actions Based CI

## Pull request greeter image

The [greeter image](../../dockerfiles/github_automation.Dockerfile) packages
`github_automation.py` and its Python dependencies so the job can post a
greeting without checking out code or installing packages.

To publish the version on `main`, run

```bash
gh workflow run publish_github_automation.yml --repo iree-org/iree --ref main
```

Use the digest from the build summary to pin
`ghcr.io/iree-org/github_automation@sha256:<digest>` in
[`pull_request_greeter.yml`](../../.github/workflows/pull_request_greeter.yml).
