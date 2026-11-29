"""The one place that reads and writes reports/findings.yaml.

Every pipeline stage (train, drift, retrain) records its results in the
evaluation form through update_findings(), so the file's location, encoding
and key order are decided here and nowhere else.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

from .config import ROOT

FINDINGS_PATH = ROOT / "reports" / "findings.yaml"


def read_findings(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Return the evaluation form as a dictionary."""
    with open(path or FINDINGS_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def update_findings(
    sections: Dict[str, Dict[str, Any]],
    path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Merge `sections` into the evaluation form and write it back.

    `sections` maps a top-level section name (for example "tracking" or
    "monitoring") to the keys to set inside it. Keys named in `sections`
    replace the old value; every other key in the file is left untouched.
    A section that does not exist yet is created. Returns the updated form.
    """
    path = path or FINDINGS_PATH
    findings = read_findings(path)

    for name, values in sections.items():
        merged = findings.get(name) or {}
        merged.update(values)
        findings[name] = merged

    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(findings, fh, sort_keys=False)
    return findings
