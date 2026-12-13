"""The asset pack as the engine expects it. Needs the pack (assets/); builds nothing.

    PYTHONPATH=. .venv/bin/python tests/system/test_assets.py

1. Every object folder's object.json has its catalogue entry ("about"), and the generated index assets/objects_index.json matches
   the folders exactly (roboaide/physics/asset_index.py: path, category, licence, folder digest of every object, nothing more).
2. A name is put together from its entry: kind, then feature, then number; a name carries no code of where the object came from.
3. Every entry names a licence (SPDX id) and whom to credit.
4. Every object folder holds what the loader reads: object.json, collision.npz with exactly the pieces the description names,
   and a look for every visible part.
5. A description holds no record of how the object was made: no path of a builder's machine, no name of a file outside the pack.
6. Every object is used: the room's code and data name it, or another object's description does.
7. The tables of collisions between the parts of one object (benchmark/<room>/data/selfcollide.json, S01's and each room's) fit the objects: a row was made
   for the structure the object has now, and an object of three or more parts has a row. Without one the room excludes every
   collision inside the object and only warns, so a change to a description could switch an object's rules off unnoticed.
8. No file of the pack carries a builder's machine: its bytes (a .blend also unpacked from zstd, a .npz from its zip) hold no home,
   scratch or mount path, not even the fragment a .blend's saved user interface keeps (home/<user> without its leading slash).
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from roboaide import paths
from tests.helpers import Check

LICENCES = {"CC-BY-4.0", "CC0-1.0", "Apache-2.0", "CC-BY-NC-4.0"}
# CC-BY-NC-4.0 is only for content generated with Qwen models (Qwen Research Licence): its credit must say "Built with Qwen"
NC_CREDIT = "Built with Qwen"
CODES = re.compile(r"(^|_)(it|gn|gen|gso|oo|ph|abo|fx|tr|cn|v\d+|s\d\d)(_|$)")          # prefixes and suffixes of sources, batches and versions
STRAY = re.compile(r"/home/|/datadisk|assets_cache|meta\.json|\.venv")
# the machine-path pattern of test_public_tree, in bytes, also without the leading slash (a .blend's file-browser record keeps "home/<user>")
MACHINE_BYTES = re.compile(rb"(?<![A-Za-z0-9._])/?(?:home|Users)/[a-z][a-z0-9._-]{0,31}(?=[/\x00])|(?<![A-Za-z0-9._])/(?:datadisk|scratch|mnt)/|/var/tmp/pyenv-[0-9a-f]{6}")


def compose(row):
    return "_".join(str(x) for x in (row["kind"], row.get("feature"), row.get("number")) if x not in (None, ""))


def credited(row):
    lic, credit = row.get("licence"), row.get("attribution") or ""
    return lic in LICENCES and bool(credit) and (lic != "CC-BY-NC-4.0" or NC_CREDIT in credit)


def strings(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)
    elif isinstance(value, str):
        yield value


def png_texts(b):
    """The text of a PNG's tEXt, zTXt and iTXt chunks (keyword and text, decompressed)."""
    import struct
    import zlib
    out, i = [], 8
    while i + 8 <= len(b):
        n = struct.unpack(">I", b[i:i + 4])[0]
        t, data = b[i + 4:i + 8], b[i + 8:i + 8 + n]
        if t == b"tEXt":
            out.append(data)
        elif t == b"zTXt":
            k, rest = data.split(b"\x00", 1)
            out.append(k + b"\x00" + zlib.decompress(rest[1:]))
        elif t == b"iTXt":
            k, rest = data.split(b"\x00", 1)
            flag, lang_tr_text = rest[0], rest[2:]
            lang, tr, text = lang_tr_text.split(b"\x00", 2)
            out.append(k + b"\x00" + lang + b"\x00" + tr + b"\x00" + (zlib.decompress(text) if flag == 1 else text))
        i += 12 + n
    return out


def machine_bytes(path):
    """The machine paths in one pack file's bytes (a zstd stream unpacked, a zip's members read, a PNG's text chunks read: its
    compressed pixel data is not text and can hold any byte sequence, e.g. b"/mnt/" by chance)."""
    import io
    import zipfile
    b = open(path, "rb").read()
    bufs = [b]
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        bufs = png_texts(b)
    elif b[:4] == b"\x28\xb5\x2f\xfd":
        import zstandard
        bufs.append(zstandard.ZstdDecompressor().stream_reader(io.BytesIO(b), read_across_frames=True).read())
    elif b[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            bufs += [z.read(n) for n in z.namelist()]
    return [m.group()[:40] for x in bufs for m in MACHINE_BYTES.finditer(x)]


def main():
    c = Check("asset pack")
    from roboaide.physics import asset_index, collision_pack
    if not os.path.isfile(os.path.join(paths.ASSETS, asset_index.INDEX)):
        c.ok(f"the asset pack is here (assets/{asset_index.INDEX}; see docs/assets.md)", False)
        c.done()
    folders = set(os.listdir(paths.OBJECTS))
    catalogue = {n: json.load(open(os.path.join(paths.object_dir(n), "object.json"), encoding="utf-8")).get("about") for n in sorted(folders)}
    c.ok("every object's object.json has its catalogue entry (about)", all(catalogue.values()), [n for n, r in catalogue.items() if not r][:5])
    catalogue = {n: r for n, r in catalogue.items() if r}
    bad = asset_index.check(paths.ASSETS)
    c.ok("the generated index (objects_index.json) matches the object folders", not bad, bad[:5])
    wrong = [n for n, r in catalogue.items() if n != compose(r)]
    coded = [n for n in catalogue if CODES.search(n) or not re.fullmatch(r"[a-z][a-z0-9]*(_[a-z0-9]+)*", n)]
    c.ok("every name is kind, feature, number of its row and carries no source, batch or version code", not wrong and not coded, dict(not_composed=wrong[:5], coded=coded[:5]))
    c.ok("every row names a licence and whom to credit", all(credited(r) for r in catalogue.values()),
         [n for n, r in catalogue.items() if not credited(r)][:5])
    incomplete, stray, referenced = [], [], set()
    for name in sorted(folders):
        d = paths.object_dir(name)
        desc = json.load(open(os.path.join(d, "object.json"), encoding="utf-8"))
        pieces = {p + ".obj" for b in desc["bodies"].values() for p in b["collision"]}
        packed = {n for n, _, _ in collision_pack.listing(os.path.join(d, "collision.npz"))}
        visible = [k for k, b in desc["bodies"].items() if b["visual"]]
        looks = ["look.blend"] if os.path.isfile(os.path.join(d, "look.blend")) else ["look.glb"] if len(visible) == 1 else [f"look.{k}.glb" for k in visible]
        expected = {"object.json", "collision.npz", *looks}
        if packed != pieces or set(os.listdir(d)) != expected:
            incomplete.append((name, sorted(set(os.listdir(d)) ^ expected)[:3], len(packed ^ pieces)))
        text = [s for s in strings({k: v for k, v in desc.items() if k != "about"}) if STRAY.search(s)]
        if text:
            stray.append((name, text[0][:80]))
        for group, key in (("dispenser", "sheet_asset"), ("blister", "pill")):
            if isinstance(desc.get(group), dict) and desc[group].get(key):
                referenced.add(desc[group][key])
    c.ok("every object folder holds its description, exactly its collision pieces and a look for every visible part", not incomplete, incomplete[:5])
    c.ok("no description names a file outside the pack or a builder's machine", not stray, stray[:5])
    listed = [os.path.join(dp, f) for top in ("benchmark", "roboaide") for dp, _, fn in os.walk(os.path.join(ROOT, top)) for f in fn if f.endswith((".py", ".json", ".yaml"))]
    text = "\n".join(open(f, encoding="utf-8", errors="replace").read() for f in listed)
    c.ok("the room's code and data are there to be searched", len(listed) > 100, len(listed))
    words = set(re.findall(r"[a-z][a-z0-9_]*", text))
    numbered = {m.group(1) for m in re.finditer(r"([a-z][a-z_]*)\{", text)}          # names made in a loop: f"book{i}"
    unused = [n for n in sorted(catalogue) if n not in words and n not in referenced and not any(n.startswith(p) and n[len(p):].isdigit() for p in numbered)]
    c.ok("every object of the pack is used by the room", not unused, unused[:10])
    from roboaide.physics import selfcollide
    from roboaide.physics.asset import Asset
    rows = selfcollide.table()["assets"]            # every room's table (benchmark/<room>/data/selfcollide.json)
    stale, missing = set(), set()
    for name in sorted(folders):
        meta = Asset(name).meta
        row = rows.get(name)
        if row is not None and row.get("signature") != selfcollide.signature(meta):
            stale.add(name)
        if row is None and 2 < len(meta.get("bodies", ())) <= 40 and not meta.get("self_collide"):
            missing.add(name)
    c.ok("every row of the self-collision table was made for the structure its object has now", not stale, sorted(stale))
    c.ok("every object of three or more parts has a row in the self-collision table", not missing, sorted(missing))
    c.ok("no row of the self-collision table is for an object that is not in the pack", not set(rows) - folders, sorted(set(rows) - folders)[:5])
    leaks = []
    for dp, _, fn in os.walk(paths.ASSETS):
        for f in fn:
            hit = machine_bytes(os.path.join(dp, f))
            if hit:
                leaks.append((os.path.relpath(os.path.join(dp, f), paths.ASSETS), hit[0]))
    c.ok("no file of the pack carries a builder's machine path or user name (bytes, .blend and .npz unpacked)", not leaks, leaks[:5])
    c.done()


if __name__ == "__main__":
    main()
