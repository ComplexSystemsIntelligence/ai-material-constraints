"""Sphinx configuration of the documentation."""
import os
import sys
from datetime import date

ROOT = os.path.abspath("..")
sys.path.insert(0, ROOT)
os.environ["PYTHONPATH"] = ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")

project = "AI material constraints"
author = "János Abonyi, András Gelencsér"
copyright = f"{date.today().year}, {author}"
release = version = "1.0.0"

extensions = ["sphinx.ext.autodoc", "sphinx.ext.autosummary", "sphinx.ext.mathjax", "sphinx.ext.viewcode",
              "sphinx_gallery.gen_gallery", "sphinx_copybutton", "sphinx_design"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
autosummary_generate = True
autodoc_typehints = "none"

sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"/plot_",
    "within_subsection_order": "FileNameSortKey",
    "download_all_examples": False,
    "remove_config_comments": True,
    "image_scrapers": ("matplotlib",),
    "capture_repr": ("_repr_html_", "__repr__"),
    "default_thumb_file": os.path.join(os.path.dirname(os.path.abspath(__file__)), "_static", "logo.png"),
    "matplotlib_animations": False,
}

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_js_files = ["new-tab.js",
                 ("https://gc.zgo.at/count.js", {"async": "async", "data-goatcounter": "https://complexsystemsintelligence.goatcounter.com/count"})]
html_logo = "_static/logo.png"
html_favicon = "_static/favicon.png"
html_title = "AI material constraints"
html_theme_options = {
    "github_url": "https://github.com/ComplexSystemsIntelligence/ai-material-constraints",
    "logo": {"text": "AI material constraints"},
    "external_links": [{"name": "Complex Systems Intelligence", "url": "https://complexsystemsintelligence.github.io/"}],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "secondary_sidebar_items": ["page-toc", "sourcelink"],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version"],
}


def _literal_parameters(app, what, name, obj, options, lines):
    """Show the aligned parameter lists of the package docstrings as they stand."""
    if name.startswith("aimat.") and len(lines) > 4:
        k = next((i for i, x in enumerate(lines) if not x.strip()), 1)
        lines[:] = lines[:k] + ["", "::", ""] + ["    " + x for x in lines[k:]] + [""]


def setup(app):
    app.connect("autodoc-process-docstring", _literal_parameters, priority=900)
