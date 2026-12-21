# Developer guide

See the [contributor guide](https://github.com/parthenon-hpc-lab/athenapk/blob/main/CONTRIBUTING.md)
for the development workflow. The [development notes](../development.md) cover
formatting and the dev container. The [custom problem generator guide](../user_pgen.md)
walks through registering a generator and choosing callbacks.

## Build the documentation locally

From the repository root, use Python 3.12 to build the same HTML as the GitHub Actions
documentation job. Open `docs/_build/html/index.html` to browse the result.

```bash
python3.12 -m venv docs/_build/venv
source docs/_build/venv/bin/activate
python -m pip install -r docs/requirements.txt
sphinx-build -n -W --keep-going docs docs/_build/html
```

## Published documentation and pull request previews

The **Publish documentation** workflow builds the main site on pushes to `main`,
[AthenaPK’s documentation](https://parthenon-hpc-lab.github.io/athenapk/).
To deploy manually, choose **Run workflow** on `main`.

The **Documentation** check uploads `documentation-html` for every pull request.
For PRs from an AthenaPK repository branch targeting `main`, a successful check also
publishes a preview at `https://parthenon-hpc-lab.github.io/athenapk/pr-<number>/`.
The check summary links to that URL. Each deployment includes the main site and the
available previews for open PRs. Closing the PR removes its preview. Re-run the
Documentation check to regenerate an expired preview artifact. For fork PRs, use the
downloadable artifact from the check’s **Summary** page.

```{toctree}
:hidden:

../development
../user_pgen
```
