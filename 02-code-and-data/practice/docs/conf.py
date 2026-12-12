"""Sphinx configuration; the package must be installed in the active env."""

project = "Taxi duration API"
language = "ru"
html_theme = "alabaster"
exclude_patterns = ["_build"]

extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon"]
