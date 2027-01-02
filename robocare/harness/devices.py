"""Resolve launch-time GPU allocations to the NVIDIA indices used by the renderer."""

import re
import subprocess


def _uuid_index(token):
    # A full UUID can be queried directly. A CUDA UUID prefix must name exactly
    # one adapter in the local inventory.
    command = ["nvidia-smi"]
    if len(token) == 40:
        command.extend(["-i", token])
    try:
        data = subprocess.run(
            [*command, "--query-gpu=index,uuid", "--format=csv,noheader"],
            check=True,
            text=True,
            capture_output=True,
            timeout=15,
        )
        rows = (line.split(",") for line in data.stdout.splitlines())
        (index,) = [int(i) for i, uuid in rows if uuid.strip().lower().startswith(token.lower())]
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        raise ValueError("CUDA_VISIBLE_DEVICES must identify a unique NVIDIA adapter for each GPU UUID") from exc
    return index


def visible_ids(mask):
    """None means unrestricted. An empty mask or -1 means no GPU."""
    if mask is None:
        return None
    if mask.strip() in ("", "-1"):
        return []
    devices = []
    for item in mask.split(","):
        item = item.strip()
        if re.fullmatch("[0-9]+", item):
            index = int(item)
        elif re.fullmatch("GPU-[0-9a-fA-F-]{1,36}", item):
            index = _uuid_index(item)
        else:
            raise ValueError("Use numeric NVIDIA indices or GPU UUIDs for CUDA_VISIBLE_DEVICES")
        if index in devices:
            raise ValueError("Duplicate adapter in CUDA_VISIBLE_DEVICES")
        devices.append(index)
    return devices


def check_assignment(allowed, requested):
    """The scheduler's mask is an outer limit, including on resumed launches."""
    if allowed is not None and any(i not in allowed for i in requested):
        raise ValueError("Requested GPU outside CUDA_VISIBLE_DEVICES. Choose a visible physical GPU index.")


def simulator_mask(mask, selection=None):
    """Give a single simulator and its children one physical card, or no GPU."""
    allowed = visible_ids(mask)
    chosen = allowed if selection is None else visible_ids(selection)
    if chosen is None:
        return None
    check_assignment(allowed, chosen)
    return str(chosen[0]) if chosen else ""
