from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import yaml
from jsonschema import validate


class SpecificationManager:
    """Manages loading and validation of specifications from specs/ directory."""

    def __init__(self, specs_dir: Path | str = Path("specs")) -> None:
        self.specs_dir = Path(specs_dir)
        self.schemas_dir = self.specs_dir / "schemas"

    def load_spec(self, category: str, spec_name: str) -> Dict[str, Any]:
        """
        Load specification from specs/{category}/{spec_name}.yaml and validate against
        specs/schemas/{category}_schema.json when schema exists.
        """
        spec_path = self.specs_dir / category / f"{spec_name}.yaml"
        schema_path = self.schemas_dir / f"{category}_schema.json"

        if not spec_path.exists():
            raise FileNotFoundError(f"Specification not found: {spec_path}")

        with open(spec_path, "r", encoding="utf-8") as f:
            spec = yaml.safe_load(f)

        if schema_path.exists():
            with open(schema_path, "r", encoding="utf-8") as f:
                schema = json.load(f)
            validate(spec, schema)

        return spec


