# Contributing

Contributions are welcome, and they are greatly appreciated! Every little bit
helps, and credit will always be given.

## Types of Contributions

### Report Bugs

If you are reporting a bug, please include:

- Your operating system name and version.
- Any details about your local setup that might be helpful in troubleshooting.
- Detailed steps to reproduce the bug.

### Fix Bugs

Look through the GitHub issues for bugs. Anything tagged with "bug" and "help
wanted" is open to whoever wants to implement it.

### Implement Features

Look through the GitHub issues for features. Anything tagged with "enhancement"
and "help wanted" is open to whoever wants to implement it.

### Write Documentation

You can never have enough documentation! Please feel free to contribute to any
part of the documentation, such as the official docs, docstrings, or even on the
web in blog posts, articles, and such.

### Submit Feedback

If you are proposing a feature:

- Explain in detail how it would work.
- Keep the scope as narrow as possible, to make it easier to implement.
- Remember that this is a volunteer-driven project, and that contributions are
  welcome :)

## Get Started!

Ready to contribute? Here's how to set up `pywaterflood` for local development.

1. Download a copy of `pywaterflood` locally with [git](https://git-scm.com/book/en/v2/Getting-Started-Installing-Git).

   ```console
   git clone https://github.com/frank1010111/pywaterflood.git
   ```

2. Install python3 and Rust if you haven't already.

   [Python install guide](https://docs.python-guide.org/starting/installation/)

   [Rust install guide](https://www.rust-lang.org/tools/install)

3. Install `pywaterflood` in a virtual environment using `maturin`:

   ```console
   python3 -m venv venv
   source venv/bin/activate  # assuming linux, MacOS, or git-bash
   pip install maturin
   maturin develop
   ```

4. Use `git` to create a branch for local development and make your
   changes:

   ```console
   git checkout -b name-of-your-bugfix-or-feature
   ```

5. When you're done making changes, check that your changes conform to any code
   formatting requirements and pass any tests.

   You can run the linting and tests with nox:

   ```console
   pip install nox
   nox
   ```

   To make sure linting runs with every commit, use pre-commit hooks:

   ```console
   pip install pre-commit
   pre-commit install --install-hooks
   ```

6. If you've updated the documentation, check that sphinx still builds.

   Run `nox -s notebooks` to check that the tutorials run.

   You need to make sure you've installed [pandoc](https://pandoc.org/installing.html), then use nox to build and serve them.

   ```console
   nox -s docs -- --serve
   ```

   Point your browser to <localhost:8000> to see if they look how you expect.

7. Commit your changes and open a pull request.

## Pull Request Guidelines

Before you submit a pull request, check that it meets these guidelines:

1. The pull request should include additional tests if appropriate.
2. If the pull request adds functionality, the docs should be updated.
3. The pull request should work for all currently supported operating systems
   and versions of Python.

## Releasing a new version

### Prepare a release pull request

1. Wait for the changes planned for the release to merge into `master`.
   Create a release branch from the latest `origin/master`.
2. Set `version` in `pyproject.toml` to the new version without the `v` prefix.
   Run `uv lock` and review the changes to `uv.lock`. Python reads
   `__version__` from the installed package metadata.
3. In `CHANGELOG.md`, replace `## Unreleased` with `## vX.Y.Z (MM/DD/YYYY)`.
   Check the entries against changes since the last tag. Include migration
   instructions for breaking changes.
4. Run `nox -s lint tests notebooks build` and check the documentation with
   `nox -s docs -- --serve`. Commit the version, lockfile, and changelog together.
5. Open a pull request against `master`. Check CI and the Linux, macOS, Windows,
   and source builds before merging. The [publishing workflow](.github/workflows/publish-to-pypi.yml)
   also uploads to TestPyPI and skips files that already exist.

### Tag and publish

After the release pull request merges, verify that the release commit passed CI
and is still the tip of `origin/master`. Substitute the release version below.
If other commits have landed, use the release merge commit SHA in place of
`origin/master`.

```bash
git fetch origin master --tags
version=X.Y.Z
git tag -a "v$version" origin/master -m "Release v$version"
git push origin "v$version"
gh release create "v$version" --verify-tag --draft --title "v$version" --generate-notes
```

Review the draft on GitHub and add the highlights and migration instructions
from the changelog. **Publishing the GitHub release triggers the PyPI upload.**
Pushing the tag alone does not publish the package.

### Verify the release

1. Follow the publishing workflow in GitHub Actions. Check that the source
   archive and wheels for all three platforms appear on PyPI and on the GitHub release.
2. In a fresh virtual environment on a supported platform, run
   `python -m pip install --only-binary=pywaterflood "pywaterflood==$version"`
   and confirm that `python -c "import pywaterflood; print(pywaterflood.__version__)"`
   reports the released version.
3. Check that Read the Docs built the release and the tutorials render correctly.

## Code of Conduct

Please note that the `pywaterflood` project is released with a
[Code of Conduct](https://github.com/frank1010111/pywaterflood/blob/master/CONDUCT.md).
By contributing to this project you agree to abide by its terms.
