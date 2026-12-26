"""Build the manual against the installed FloodWarp package."""

import importlib.metadata

project = "FloodWarp"
author = "Patrick Durney"
copyright = "Lincoln Agritech Ltd"
release = importlib.metadata.version("floodwarp")
extensions = ["myst_parser", "sphinx.ext.autodoc"]
include_patterns = [
    "index.rst", "quickstart.md", "tutorial.rst", "api.rst",
    "INPUTS.md", "UI.md", "UI_SPATIAL.md", "FV1_STRUCTURES.md",
    "HANCOCK_STRUCTURES.md", "RUN_METRICS.md", "RELEASE_NOTES_v0.3.0.md",
]
myst_heading_anchors = 3
autodoc_typehints = "none"
python_maximum_signature_line_length = 76
html_theme = "furo"
html_title = f"{project} {release}"
html_theme_options = {
    "source_repository": "https://github.com/Lincoln-Environmental/floodwarp/",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {"color-brand-primary": "#075865", "color-brand-content": "#006978"},
    "dark_css_variables": {"color-brand-primary": "#8cddd9", "color-brand-content": "#8cddd9"},
}
