<!-- This file was made in part with generative AI. -->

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

The pull request job uploads the HTML for review. The workflow deploys a successful
build from `main` to [AthenaPK’s GitHub Pages site](https://parthenon-hpc-lab.github.io/athenapk/)
once the repository’s **Settings → Pages → Source** is set to **GitHub Actions**.

```{toctree}
:hidden:

../development
../user_pgen
```
