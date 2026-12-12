from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]

def load_config(path=None):
    p = Path(path) if path else ROOT / "configs" / "paths.yaml"
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
