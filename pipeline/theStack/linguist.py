"""GitHub Linguist's language list, pinned, and the languages it counts as programming.

The Stack v3 labels each file's language with go-enry, a port of Linguist, so the names
match. "Code" means a language whose Linguist type is `programming`. That leaves out
data (JSON, YAML, CSV), markup (HTML, Markdown, Jupyter Notebook) and prose.

The commit is pinned so the filter, and every size computed with it, stays the same.
It is the latest commit on 2026-10-29, not the go-enry version The Stack used, which
its card does not name. Types rarely change between versions.
"""

from pathlib import Path

import requests
import yaml

LINGUIST_COMMIT = "73ee9a3b277f398c37ca4ab0dea0193849de6460"
LINGUIST_URL = (
    f"https://raw.githubusercontent.com/github-linguist/linguist/{LINGUIST_COMMIT}/lib/linguist/languages.yml"
)
LINGUIST_FILE = Path("data/theStack/reference/linguist_languages.yml")


def load_languages():
    """Return Linguist's languages as a dict of name -> properties, downloading the file once."""
    if not LINGUIST_FILE.exists():
        response = requests.get(LINGUIST_URL, timeout=60)
        response.raise_for_status()
        LINGUIST_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = LINGUIST_FILE.with_name(LINGUIST_FILE.name + ".tmp")
        tmp_file.write_bytes(response.content)
        tmp_file.replace(LINGUIST_FILE)
    with open(LINGUIST_FILE) as handle:
        return yaml.safe_load(handle)


def programming_languages():
    """Return the sorted names of the languages whose Linguist type is `programming`."""
    names = []
    for name, properties in load_languages().items():
        if properties.get("type") == "programming":
            names.append(name)
    return sorted(names)
