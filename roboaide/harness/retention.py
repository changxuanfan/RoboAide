"""End-of-run projection. Keep recovery data intact until the episode finishes."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

from . import records
from .agent_python import Sources


def _event(event):
    # The matching call already contains its arguments.
    if event.get('src') == 'robot' and event.get('type') == 'tool_call':
        event.pop('args', None)
    return event


def project(row, sources):
    kind = row['k']
    if kind == 'call':
        if row['tool'] == 'run_code':
            sources.call(row)
        if 'response' in row:
            result = row['response']
            if isinstance(result, dict):
                result = result.get('result', result)
            if isinstance(result, dict) and isinstance(result.get('ok'), bool):
                row['ok'] = result['ok']
                if not result['ok'] and row['tool'] != 'run_code':
                    error = result.get('error')
                    if isinstance(error, str) and not records.SECRET_TEXT.search(error.encode()):
                        row['error'] = records.without_machine_names(error).encode()[:512].decode('utf-8', 'ignore')
            raw = json.dumps(row.pop('response'), sort_keys=True, separators=(',', ':'), allow_nan=False)
            row['response_sha256'] = hashlib.sha256(raw.encode()).hexdigest()
        for key in ('wall_s', 'motion_bytes', 'key', 'depth_sha256'):
            row.pop(key, None)
        if row['tool'] == '<external>':
            row['args'] = {'detail': ''}
    elif kind == 'event':
        _event(row)
    elif kind == 'note':
        what = row['what']
        if what not in ('start', 'timeline'):
            # Retain audit exclusions, never process output, credentials,
            # private model session IDs, prompts or tool transcripts.
            keys = ('k', 'what', 'resume', 'resumes', 'continuing', 'state_hash_mismatches')
            row = {k: row[k] for k in keys if k in row}
            if len(row) == 2 and what not in ('resume', 'gave_up', 'crash', 'model_paused'):
                return None
    elif kind == 'image':
        return None  # camera requests and timing are in the calls
    elif kind != 'visual':
        raise records.SealError(f'Unrecognized log kind {kind}')
    return row


def check_motion(folder):
    """A finished writer has one header and at least the opening key frame."""
    with (Path(folder) / records.MOTION).open('rb') as f:
        end = count = 0
        for kind, _, end in records._frames(f):
            if (count < 2 and kind != count) or (count >= 2 and kind not in (1, 2)):
                raise records.SealError('Unexpected motion frame')
            count += 1
        if count < 2 or end != os.fstat(f.fileno()).st_size:
            raise records.SealError('Incomplete motion, keeping recovery files')


def compact(folder, *, result=None):
    """Atomically replace the live log. Reject damaged input instead of truncating it."""
    if result is None:
        check_motion(folder)
    path = Path(folder) / records.LOG
    if not path.is_file() or path.is_symlink():
        raise records.SealError('Missing or linked live log')
    fd, temp = tempfile.mkstemp(dir=folder, prefix='.compact-')
    os.close(fd)
    try:
        dest = records.Log(temp)
        sources, previous = Sources(), None
        try:
            with path.open('rb') as src:
                for line in src:
                    row = records._parse_line(line[:-1]) if line.endswith(b'\n') else None
                    if row is None:
                        raise records.SealError('Incomplete log, keeping recovery files')
                    if row['k'] == 'note' and row['what'] == 'agent_python':
                        if previous is not None:
                            raise records.SealError('Duplicate Python source table')
                        previous = row
                        continue
                    kept = project(row, sources)
                    if kept is not None:
                        dest.append(kept)
            note = sources.finish(path.parent / 'workspace', previous)
            if note:
                dest.append(note)
        finally:
            dest.close()
        if not dest.count or os.path.getsize(temp) != dest.size:
            raise records.SealError('Incomplete compact log')
        if result is None:
            if records._valid_prefix(temp) != (dest.count, dest.size):
                raise records.SealError('Incomplete compact log')
        else:
            # Replace the old CRC-only passes. A complete prefix can still lack
            # the terminal call or pose. Preserve the full log on any error.
            from . import review
            size = os.path.getsize(path.parent / records.MOTION)
            review.check_timeline(folder, result, records.online_manifest(folder), size, log_name=os.path.basename(temp))
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
