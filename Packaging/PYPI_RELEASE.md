# PyPI Release Guide for tldw_chatbook

Use GitHub Actions trusted publishing for normal releases. Do not upload with a
long-lived PyPI token unless the trusted-publishing path is unavailable.

## Package Identity

- Source distribution name: `tldw_chatbook`
- Normalized PyPI name: `tldw-chatbook`
- Install command: `pip install tldw_chatbook`
- Console scripts: `tldw-cli`, `tldw-serve`
- Version source of truth: `pyproject.toml`
- Package runtime version: `tldw_chatbook/__init__.py`
- Native packaging version helper: `Packaging/common/version.py`, derived from
  `pyproject.toml`

## One-Time PyPI Setup

Create trusted publishers on TestPyPI and PyPI before the first workflow upload.

For TestPyPI:

- Owner: `rmusser01`
- Repository: `tldw_chatbook`
- Workflow: `publish-pypi.yml`
- Environment: `testpypi`

For PyPI:

- Owner: `rmusser01`
- Repository: `tldw_chatbook`
- Workflow: `publish-pypi.yml`
- Environment: `pypi`

If the project does not exist yet, create a pending trusted publisher for the
same owner, repository, workflow, and environment.

Protect the `dev` and `main` branches and the `testpypi` and `pypi` GitHub
environments before allowing publishing. The TestPyPI job only runs for manual
dispatch from protected `dev`; the PyPI job only runs for protected `main`
branch pushes, and it skips the upload when the built version already exists on
PyPI or is older than the latest published version. Publish jobs only download
built artifacts and request the PyPI OIDC token.

## App-only 0.2.3 scope

This release continues the approved app-only scope and omits the unavailable
`tldw-voice-aec` dependency. Ordinary recording
support remains available; experimental duplex voice keeps its unqualified runtime
gate. Run `python Packaging/check_voice_aec_version_sync.py --app-only` before
building. See `Docs/Development/TTS/voice-aec-release.md` and ADR-338 for the
approved app-only exception and the separate companion publication requirements.

## CI release qualification

PRs into `main` must pass the stable Derived Artifacts context, including broad
regression and the reusable comprehensive-test/package qualification workflows.
Protect `main` with that required context and strict latest-base enforcement.
`publish-pypi.yml` separately requires comprehensive tests and the validated
package build on the exact protected main commit before uploading to PyPI;
manual TestPyPI publication has the same test prerequisite. An earlier nightly
result does not qualify another commit. See [CI rollout](../scripts/ci/README.md)
for the staged activation and nightly coverage boundaries.

## Local Release Gates

1. Update `pyproject.toml`, `tldw_chatbook/__init__.py`, and `CHANGELOG.md`.
2. Install release tools in the active environment:

   ```bash
   python -m pip install "setuptools>=77.0" build twine wheel
   ```

3. Build fresh artifacts. The build prints the wheel and source archive it verified. Existing files for other versions stay in the output directory. Use the two printed paths when several versions are present.

   ```bash
   Packaging/build_dist.sh
   ```

4. Run the focused metadata and installed-distribution gates:

   ```bash
   python -m pytest Tests/Packaging/test_release_metadata.py -q
   python -m pytest Tests/Packaging/test_installed_distribution.py -m integration -q -p no:cacheprovider
   ```

5. Smoke-test the wheel in a disposable environment:

   ```bash
   python -m venv test_env
   source test_env/bin/activate
   pip install dist/tldw_chatbook-*.whl
   tldw-cli --help
   tldw-serve --help
   deactivate
   ```

Run the full suite only when the release manager explicitly wants a full sweep.

## Publish to TestPyPI

1. Open the `Publish Python package` workflow in GitHub Actions.
2. Run it manually from the protected `dev` branch.
3. The workflow builds, checks, uploads artifacts, and publishes to TestPyPI
   through the `testpypi` environment.
4. Test installation from TestPyPI:

   ```bash
   python -m venv testpypi_env
   source testpypi_env/bin/activate
   pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ "tldw_chatbook==<version>"
   tldw-cli --help
   tldw-serve --help
   deactivate
   ```

## Publish to PyPI

1. Confirm the same commit passed the local gates and TestPyPI smoke test.
2. Merge the approved release commit to the protected `main` branch. Do not
   publish by pushing a tag; tag pushes are intentionally ignored by the PyPI
   workflow.
3. The `Publish Python package` workflow builds and checks the artifacts from
   `main`, verifies whether the version is publishable on PyPI, and publishes
   through the protected `pypi` environment only when the version is absent and
   newer than the latest published version.
4. After PyPI is verified, create and push the annotated source tag at the
   `main` release commit for provenance:

   ```bash
   git tag -a v<version> -m "Release v<version>"
   git push origin v<version>
   ```

5. Verify:

   ```bash
   python -m venv pypi_env
   source pypi_env/bin/activate
   pip install "tldw_chatbook==<version>"
   tldw-cli --help
   tldw-serve --help
   deactivate
   ```

## Emergency Manual Upload

Use this only if trusted publishing is unavailable and the same `dist/` artifacts
passed the local gates:

```bash
python -m twine upload --repository testpypi dist/*
python -m twine upload dist/*
```

Manual uploads require an account or project-scoped PyPI token. Never commit
tokens, `.pypirc`, or upload logs containing credentials.
