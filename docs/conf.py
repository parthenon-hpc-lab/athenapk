# This file was made in part with generative AI.

project = "AthenaPK"
author = "The Athena Parthenon Collaboration"

extensions = ["myst_parser", "sphinx.ext.githubpages", "sphinx.ext.mathjax"]
exclude_patterns = [
    "README.md",
    "_build",
    "plan_histories/documentation_reorganization.md",
]
myst_enable_extensions = ["amsmath", "dollarmath"]
myst_heading_anchors = 6

html_theme = "sphinx_rtd_theme"
html_title = "AthenaPK documentation"
html_baseurl = "https://parthenon-hpc-lab.github.io/athenapk/"
