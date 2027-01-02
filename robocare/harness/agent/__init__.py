"""Lightweight constants shared by the agent clients and configuration reader."""

from pathlib import Path

# The isolated agent cannot import the simulator's path helpers.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

PAIRED_CONTEXT = "paired_244800"
