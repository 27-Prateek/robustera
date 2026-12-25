"""docs/configuration.md must mention every accepted YAML key."""

from pathlib import Path

from robustera.cli.config import (
    DataConfig,
    ModelConfig,
    RunConfig,
    SourceConfig,
    SplitConfig,
)

DOC = (Path(__file__).resolve().parents[2] / "docs" / "configuration.md").read_text(
    encoding="utf-8"
)


def test_every_config_key_is_documented():
    missing = [
        f"{m.__name__}.{f.alias or n}"
        for m in (RunConfig, DataConfig, SourceConfig, SplitConfig, ModelConfig)
        for n, f in m.model_fields.items()
        if f"{f.alias or n}:" not in DOC and f"{f.alias or n}" not in DOC
    ]
    assert not missing, missing
