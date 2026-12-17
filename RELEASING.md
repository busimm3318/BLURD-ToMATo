# Releasing

Releases go to PyPI through GitHub Actions with
[trusted publishing](https://docs.pypi.org/trusted-publishers/), so no PyPI token is stored anywhere.

## One-time setup

1. On pypi.org, open *Your account → Publishing → Add a new pending publisher* and fill in:
   - PyPI project name: `blurd-tomato`
   - Owner: `busimm3318`
   - Repository name: `BLURD-ToMATo`
   - Workflow name: `publish.yml`
   - Environment name: `pypi`
2. On GitHub, open *Settings → Environments → New environment* and create `pypi`. Adding yourself as a required
   reviewer makes every upload wait for your approval.

## Each release

1. Set `__version__` in `blurd_tomato/__init__.py` and move the `CHANGELOG.md` entry out of "unreleased".
2. Check locally:
   ```bash
   python -m pip install ".[test]" build twine
   python -m pytest -q
   python -m build && python -m twine check --strict dist/*
   ```
3. Commit, push, and wait for CI to pass on `main`.
4. On GitHub, open *Releases → Draft a new release*, create the tag `v<version>`, and publish the release. The
   `Publish to PyPI` workflow builds the sdist and wheel and uploads them.

To try the upload first, add a TestPyPI publisher the same way and point the upload step at
`repository-url: https://test.pypi.org/legacy/`.
