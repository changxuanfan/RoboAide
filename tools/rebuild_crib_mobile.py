"""Recover and verify the nine Woodland objects from the data82 archive.

The former repair operation on an older mobile is retired. This command restores
exact bytes, not an approximation derived from unrelated old figures. It produces
a detached review folder, not an installer. Use the full asset installer for play.
"""

import argparse
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

ARCHIVE = "502d6244716ee875e3be7753a5ee2dc1aec9d858be28f3274d2e15242c613d28"
OBJECTS = {
    "art_print_fox/art.png": "7abc8ec9249961a5ff5a028ea7498b7082bd2add5ad94351b78668c5b3a02a55",
    "art_print_fox/collision.npz": "0f30efeed987ee24a0c0b358ddc1183a9514beb14f8bf8d6194570b9be5e4c13",
    "art_print_fox/look.blend": "79cd366d7d2c968aaab538c4b434704c8b55efd64462622e674040479340494a",
    "art_print_fox/object.json": "929c1970f0d3edc9019ee09edbdae059982606acf7df403937a9cf5c61ba9fd6",
    "art_print_hare/art.png": "bb7b50b5ef3e10d3b0dc8b7a8a34bf808e2c86711798ddef8d67a3f6af03ede5",
    "art_print_hare/collision.npz": "0f30efeed987ee24a0c0b358ddc1183a9514beb14f8bf8d6194570b9be5e4c13",
    "art_print_hare/look.blend": "8777412b36c942c71fe1058151487a1fff6d2798e00b92280e7db4d14418b0f8",
    "art_print_hare/object.json": "2c7991cbc117edf699869daa4b77aaadf9e7965700954fc340d93fd8d90ed124",
    "art_print_seeds/art.png": "87096d30d3a34f83ab06bc74c95d0ed610bf6746c5369dae7d2a4b27cad1debe",
    "art_print_seeds/collision.npz": "0f30efeed987ee24a0c0b358ddc1183a9514beb14f8bf8d6194570b9be5e4c13",
    "art_print_seeds/look.blend": "b89635a99185c883a5f8d7d4b8523458b776397bfc63c166f05691e8083cd7ca",
    "art_print_seeds/object.json": "6c737cbae8e934730b7194ca764bbcad4e188c91180f652b25c2eee42de8a8c3",
    "crib_mobile/collision.npz": "8c18484321515011d5a284a6e11ff72bbca0fd5c0a2a60a11611e583d5a78b4e",
    "crib_mobile/look.blend": "993c763a9fe4be3fb96e42b541b90947dbbc30c9efc6db9ebd3856002877fc56",
    "crib_mobile/object.json": "6e5ef3b31ef240259c87e51cf207fc1109eb4a34c08cf945f77ac8b3418bb263",
    "felt_bear/collision.npz": "3ddcf33485dd74309be121c6bee247dc6ca3c224e2faecf64d6ffcb1e575fb51",
    "felt_bear/look.blend": "43edd883ccf8fdcf8bda249fe87485e7b9dfd2bc62aa433cd986f9de9ce9e6ba",
    "felt_bear/object.json": "478c2947b694a3d7751db67936b7573905348b2804e9d9ce8005c81fbc8f8ace",
    "felt_bird/collision.npz": "1f1e1bac50bc18c347e61489c5131876ef16471164b7d5c148d0d96a21f76e09",
    "felt_bird/look.blend": "b6bb84e6e61c2329fb4afa69a9356ec91632ae1b39116f00244a9cd984038c5d",
    "felt_bird/object.json": "89446fe8e1251ce59d41171fcd9fff7fe3ca6848245146c0bb77e260faeb6a96",
    "felt_fox/collision.npz": "fe957dd6555d6feedc6be7d7d712b5d21bc3856d11d167e95807f8371f582920",
    "felt_fox/look.blend": "1b71bae70f1fda07b23bb3ec4d5c818bcf74fbd6dc8669f6b5951105cde194d7",
    "felt_fox/object.json": "9109c19872d0aabadd7a403ee55e9c2933e8e29e85c5252a6d2c6a7e8aa3ac2c",
    "felt_sheep/collision.npz": "96963bd43335a61f10c74477a75e549b55ae69f66b649242e6ded4eb9ea75588",
    "felt_sheep/look.blend": "f1539ed457997dd6ffcf44d9e2a3fa6f73c31322c09d2fcfc3fe42fa0e27e793",
    "felt_sheep/object.json": "150a761aa25e9ffef075e0ad632a235b6a2c6ff44e27660a0df96e7344ca3f45",
    "felt_whale/collision.npz": "8af6f849ac75f6c9fb641bb2e9e2be6fbb251cf64260b3dd440cd5edcc31ca43",
    "felt_whale/look.blend": "dce8d99587d9dea0c8d009c610cbcdac806709b6b166d5420cb4e8cc111cddc8",
    "felt_whale/object.json": "b7104e12e185873a0b98e663997b5e5f8f21b7e3276e72ee4738e683a101e229",
}
SOURCE = {
    "benchmark/s06/data/selfcollide.json": "4e6f3e50045a959fc69b6c6af94cced2b2323dbaa7980ee177c3e99372f972c7",
    "benchmark/objects/nursery/mobile.py": "bfddedeedb8b04693c13e7a30ac0d4ec12f768239812f2b225c01c6a8a9df27c",
}


def checked(value, message):
    if not value:
        raise ValueError(message)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read(p, h):
    checked(
        p.is_file() and not p.is_symlink() and p.stat().st_size < 4 << 20,
        f"Invalid file: {p.name}",
    )
    b = p.read_bytes()
    checked(digest(b) == h, f"Unmatched file: {p.name}")
    return b


def verify(out):
    expected = {f"assets/objects/{k}": v for k, v in OBJECTS.items()} | SOURCE
    checked(out.is_dir() and not out.is_symlink(), "Expected a separate directory")
    valid_dirs = {d for n in expected for d in Path(n).parents}
    for f in out.rglob("*"):
        k = f.relative_to(out)
        checked(
            not f.is_symlink()
            and (k in valid_dirs if f.is_dir() else k.as_posix() in expected),
            "Unexpected entry",
        )
    for k, h in expected.items():
        read(out / k, h)
    return expected


def recover(archive, source, out):
    checked(not os.path.lexists(out) and out.parent.is_dir(), "Choose a new directory")
    checked(
        not out.resolve().is_relative_to(source.resolve()),
        "Output must be outside the source",
    )
    files = {k: read(source / k, h) for k, h in SOURCE.items()}
    with zipfile.ZipFile(io.BytesIO(read(archive, ARCHIVE))) as z:
        checked(
            len(z.namelist()) == len(set(OBJECTS.values()))
            and set(z.namelist()) == set(OBJECTS.values()),
            "Wrong archive members",
        )
        for k, h in OBJECTS.items():
            b = z.read(h)
            checked(digest(b) == h, "Incorrect object: " + k)
            files["assets/objects/" + k] = b
    out.mkdir(mode=0o700)
    for name, data in files.items():
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(data)
    return verify(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, help="Matching source checkout")
    p.add_argument("--archive", type=Path, help="delta/woodland.zip from data82")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        if a.archive or a.source:
            p.error("Use --verify --out DIR alone")
        result = verify(a.out)
    else:
        if not a.archive or not a.source:
            p.error(
                "Use --archive and --source. Legacy stock inputs are not compatible."
            )
        result = recover(a.archive, a.source, a.out)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        sys.exit(str(exc))
