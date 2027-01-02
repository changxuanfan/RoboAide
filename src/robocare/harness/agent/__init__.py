"""Lightweight constants shared by the agent clients and configuration reader."""

from pathlib import Path

# The isolated agent cannot import the simulator's path helpers.
SOURCE_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = SOURCE_ROOT.parent if SOURCE_ROOT.name == "src" else SOURCE_ROOT

PAIRED_CONTEXT = "paired_244800"
