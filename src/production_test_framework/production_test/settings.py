# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""The production test's run configuration: a YAML file, then flags, then ``--set`` overrides, each winning."""

import ipaddress
from pathlib import Path
from typing import Annotated, Any, Literal

import pydantic
import yaml
from pydantic.alias_generators import to_camel

from ..cluster_config import validation_messages

__all__ = [
    "DEFAULT_OUTPUT_DIR",
    "DiscoverySettings",
    "LoggingSettings",
    "OutputSettings",
    "RunSettings",
    "SettingsError",
    "SshSettings",
    "SeedSettings",
    "apply_override",
    "load_settings",
    "parse_override",
]

DEFAULT_OUTPUT_DIR = Path("results/production-test")


class SettingsError(Exception):
    """The run configuration is missing, malformed or invalid."""


def _valid_network(value: str) -> str:
    ipaddress.IPv4Network(value, strict=False)
    return value


#: An IPv4 network, host bits allowed; unlike ``cluster_config.Network``, since discovery only reads IPv4 addresses.
Network = Annotated[str, pydantic.AfterValidator(_valid_network)]


class _Settings(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(alias_generator=to_camel, extra="forbid")


class SeedSettings(_Settings):
    """Where discovery starts: addresses to reach over SSH, and networks to sweep for SSH."""

    hosts: list[str] = []
    cidrs: list[Network] = []


class SshSettings(_Settings):
    user: str | None = None
    options: list[str] = []
    concurrency: pydantic.PositiveInt = 16
    timeout: pydantic.PositiveInt = 120
    ask_password: bool = False


class DiscoverySettings(_Settings):
    frontend_cidrs: list[Network] = []
    backend_cidrs: list[Network] = []
    query_switches: bool = False
    scan_timeout: float = pydantic.Field(default=1.0, gt=0)


class OutputSettings(_Settings):
    dir: Path = DEFAULT_OUTPUT_DIR


class LoggingSettings(_Settings):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    file: Path | None = None


class RunSettings(_Settings):
    """A whole run configuration file."""

    inventory: Path | None = None
    stages: list[str] = ["discover"]
    seeds: SeedSettings = SeedSettings()
    ssh: SshSettings = SshSettings()
    discovery: DiscoverySettings = DiscoverySettings()
    output: OutputSettings = OutputSettings()
    logging: LoggingSettings = LoggingSettings()

    @property
    def log_file(self) -> Path:
        return self.logging.file or self.output.dir / "production-test.log"


def parse_override(text: str) -> tuple[str, Any]:
    """``key.path=value`` as a key path and a YAML value, so ``[a, b]`` is a list and ``8`` a number."""
    key, sep, value = text.partition("=")
    if not sep or not key.strip():
        raise SettingsError(f"--set {text!r}: expected key.path=value")
    try:
        return key.strip(), yaml.safe_load(value) if value.strip() else ""
    except yaml.YAMLError as exc:
        raise SettingsError(f"--set {text!r}: {exc}") from exc


def apply_override(data: dict[str, Any], key: str, value: Any) -> None:
    """Set *value* at dotted *key* in *data*, creating the sections on the way."""
    *sections, leaf = key.split(".")
    node = data
    for section in sections:
        child = node.setdefault(section, {})
        if not isinstance(child, dict):
            raise SettingsError(f"{key}: {section} is not a section")
        node = child
    node[leaf] = value


def load_settings(path: Path | None = None, overrides: list[tuple[str, Any]] = ()) -> RunSettings:
    """The run configuration in *path* (defaults when None) with *overrides* applied in order."""
    data: dict[str, Any] = {}
    if path is not None:
        path = Path(path)
        if not path.is_file():
            raise SettingsError(f"run configuration not found: {path}")
        try:
            data = yaml.safe_load(path.read_text()) or {}
        except yaml.YAMLError as exc:
            raise SettingsError(f"invalid YAML in {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise SettingsError(f"{path}: expected a mapping at the top level")
    for key, value in overrides:
        apply_override(data, key, value)
    try:
        return RunSettings.model_validate(data)
    except pydantic.ValidationError as exc:
        raise SettingsError("; ".join(validation_messages(exc))) from exc
