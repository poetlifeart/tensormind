#!/usr/bin/env python3
"""CelebA-HQ 256x256 resolution, with optional automatic download.

Every entry point in this package (the trainers, the benchmark, the FID script)
takes an optional data path.  If one is given it is used and nothing is
downloaded.  If none is given, this module resolves a path in the following
order, downloading only as a last resort:

    1. the explicit argument (--data, or --val-dir for the eval scripts)
    2. $TENSORMIND_CELEBAHQ
    3. ~/.cache/tensormind/celebahq256-v2, if already materialised
    4. download to (3)


THE DOWNLOAD IS THE PAPER'S OWN COPY, BYTE FOR BYTE
---------------------------------------------------
The paper's data was made on 2026-04-13 from the Hugging Face dataset
`mattymchen/celeba-hq` (1024x1024 JPEGs, a 28,000 / 2,000 train/validation
split): every image resized to 256x256 with Pillow's BICUBIC filter and saved as
JPEG at quality 95, in the dataset's own row order, as train/000000.jpg ... and
validation/000000.jpg ...  This module repeats exactly that, from the same
dataset at the same commit, so the files it writes are the paper's files.

`celebahq256_sha256_v1.txt` holds the sha256 of each of the paper's 30,000 files
(the format `sha256sum -c` reads).  The download checks every file it writes
against it and records the result in SOURCE.json.  Verified 2026-11-02 with
Pillow 12.1.0: all 2,000 validation files byte-identical from a fresh download.

JPEG encoders differ slightly between Pillow / libjpeg versions.  If a file does
not match, the download still completes -- the images are the paper's, in the
paper's order -- but it says how many differ, and scores computed on them will
differ slightly from the published ones.  Rebuild with Pillow 12.1.0 for an
exact copy.

The dataset's own validation split, in its own order, IS the paper's validation
set: `val_test_split_v1.json` indexes positionally into
`sorted(glob('validation/*.jpg'))`.  `celebahq_val_manifest_v1.npz`, a
re-encode-tolerant fingerprint of each of the paper's 2,000 validation images,
is kept as an independent check of that order; a slot that does not match is an
error and nothing is written.

Until 2026-11-02 this module downloaded a different mirror,
`korexyz/celeba-hq-256x256`, and rebuilt the validation order from the
fingerprints.  That gave the paper's images in the paper's order, but as the
mirror's own JPEG encodes (about 3/255 per pixel from the paper's), so scores on
it did not reproduce the published ones.  Its cache lived at
~/.cache/tensormind/celebahq256; the new cache path means an old copy is never
picked up by mistake.


FINGERPRINT STABILITY
---------------------
The fingerprint's resample filter is pinned to BILINEAR.  Pillow changed its
default filter, and the same image fingerprinted under the two filters gives
distances of ~72 rather than ~9.  Do not "simplify" the resize call.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys

__all__ = ["resolve", "resolve_val_dir", "is_materialised", "DEFAULT_CACHE"]

# The paper's source: 1024x1024 JPEGs, train 28,000 + validation 2,000.
REPO = "mattymchen/celeba-hq"
REVISION = "1bc5dfbeb766d03abeddf5a48b9871479a4395bb"
TRAIN_PARQUETS = [
    "data/train-00000-of-00006-bae07ad6d4d89a77.parquet",
    "data/train-00001-of-00006-77346f9096557aa8.parquet",
    "data/train-00002-of-00006-e8a1953384ecd6a7.parquet",
    "data/train-00003-of-00006-fced104e22ee3f82.parquet",
    "data/train-00004-of-00006-80e5c44b7b2119cf.parquet",
    "data/train-00005-of-00006-2ad819c3650dbd46.parquet",
]
VAL_PARQUETS = ["data/validation-00000-of-00001-a47eeed86041f01b.parquet"]

SIZE = 256           # output resolution
JPEG_QUALITY = 95    # as the paper's copy was saved

N_TRAIN = 28000
N_VAL = 2000

# Reject a validation slot whose fingerprint is further than this from the
# manifest.  The paper's own files sit at 0; an unrelated face is ~486 away.
MATCH_MAX = 40.0

DEFAULT_CACHE = os.path.join(
    os.environ.get("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache")),
    "tensormind", "celebahq256-v2")

_HERE = os.path.dirname(os.path.abspath(__file__))
_MANIFEST = os.path.join(_HERE, "celebahq_val_manifest_v1.npz")
_CHECKSUMS = os.path.join(_HERE, "celebahq256_sha256_v1.txt")


# ---------------------------------------------------------------------------
# fingerprint
# ---------------------------------------------------------------------------

def fingerprint(img):
    """16x16 greyscale, BILINEAR, as uint8 -- see FINGERPRINT STABILITY above."""
    import numpy as np
    from PIL import Image
    return np.asarray(img.convert("L").resize((16, 16), Image.BILINEAR),
                      dtype=np.uint8).ravel()


# ---------------------------------------------------------------------------
# resolution
# ---------------------------------------------------------------------------

def _n_images(d):
    if not os.path.isdir(d):
        return 0
    return sum(1 for f in os.listdir(d) if f.lower().endswith((".jpg", ".png")))


def is_materialised(root):
    """True when `root` holds train/ and validation/ at the expected counts."""
    if not root or not os.path.isdir(root):
        return False
    return (_n_images(os.path.join(root, "train")) == N_TRAIN
            and _n_images(os.path.join(root, "validation")) == N_VAL)


def _describe(root):
    return (f"{root}\n"
            f"      train/      {_n_images(os.path.join(root, 'train')):,} images "
            f"(expected {N_TRAIN:,})\n"
            f"      validation/ {_n_images(os.path.join(root, 'validation')):,} images "
            f"(expected {N_VAL:,})")


def _warn_if_not_exact(root, quiet):
    """Repeat, on every use of the cache, a download's checksum shortfall."""
    try:
        src = json.load(open(os.path.join(root, "SOURCE.json")))
    except (OSError, ValueError):
        return
    if not quiet and src.get("files_differing", 0):
        print(f"CelebA-HQ: WARNING {src['files_differing']:,} files in {root} differ "
              f"from the paper's copy byte for byte; scores will differ slightly from "
              f"the published ones (see SOURCE.json)")


def resolve(root=None, download=True, quiet=False):
    """Return a directory holding train/ and validation/, downloading if needed.

    `root` is whatever the caller's --data was, or None.  An explicit root that
    does not check out is an error, never a silent fallback: if you pointed the
    script at a directory, you meant that directory.
    """
    if root:
        root = os.path.expanduser(root)
        if is_materialised(root):
            return root
        raise SystemExit(
            f"--data does not look like CelebA-HQ 256:\n      {_describe(root)}\n\n"
            f"    Expected {root}/train/ and {root}/validation/.\n"
            f"    Omit --data to download the paper's copy to {DEFAULT_CACHE}.")

    env = os.environ.get("TENSORMIND_CELEBAHQ")
    if env:
        env = os.path.expanduser(env)
        if is_materialised(env):
            if not quiet:
                print(f"CelebA-HQ: $TENSORMIND_CELEBAHQ -> {env}")
            return env
        raise SystemExit(
            f"$TENSORMIND_CELEBAHQ is set but does not look like CelebA-HQ 256:\n"
            f"      {_describe(env)}")

    if is_materialised(DEFAULT_CACHE):
        if not quiet:
            print(f"CelebA-HQ: cached at {DEFAULT_CACHE}")
        _warn_if_not_exact(DEFAULT_CACHE, quiet)
        return DEFAULT_CACHE

    if not download:
        raise SystemExit(
            f"No CelebA-HQ found and --no-download was given.\n"
            f"    Pass --data /path/to/celebahq256, or drop --no-download to rebuild\n"
            f"    the paper's copy (~2.8 GB download) in {DEFAULT_CACHE}.")

    return _download(DEFAULT_CACHE, quiet=quiet)


def resolve_val_dir(val_dir=None, root=None, download=True, quiet=False):
    """As `resolve`, for the eval scripts, which want the validation directory.

    An explicit --val-dir wins; otherwise validation/ under the resolved root.
    """
    if val_dir:
        val_dir = os.path.expanduser(val_dir)
        if not os.path.isdir(val_dir):
            raise SystemExit(f"--val-dir not found: {val_dir}")
        return val_dir
    return os.path.join(resolve(root, download=download, quiet=quiet), "validation")


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------

def _rows(path):
    """Yield the encoded image bytes of a parquet shard, in row order."""
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    col = "image" if "image" in table.column_names else table.column_names[0]
    for rec in table.column(col).to_pylist():
        yield rec["bytes"] if isinstance(rec, dict) else rec


def _convert(raw):
    """One source JPEG -> the paper's 256x256 JPEG bytes, as made on 2026-04-13."""
    from PIL import Image
    img = Image.open(io.BytesIO(raw))
    if img.size != (SIZE, SIZE):
        img = img.resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def _download(dest, quiet=False):
    try:
        import numpy as np
        import PIL
        from PIL import Image
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet  # noqa: F401  (imported for the clear error below)
    except ImportError as e:
        raise SystemExit(
            f"Automatic download needs numpy, huggingface_hub, pyarrow and Pillow ({e}).\n"
            f"    pip install numpy huggingface_hub pyarrow Pillow\n"
            f"    ...or pass --data /path/to/celebahq256 and skip the download.")

    for need in (_MANIFEST, _CHECKSUMS):
        if not os.path.exists(need):
            raise SystemExit(f"{need} is missing; it ships with this package.\n"
                             f"    Pass --data /path/to/celebahq256 instead.")
    man = np.load(_MANIFEST)["fingerprints"].astype(np.float32)   # (2000, 256)
    if man.shape[0] != N_VAL:
        raise SystemExit(f"manifest holds {man.shape[0]} entries, expected {N_VAL}")
    want = {}
    for line in open(_CHECKSUMS):
        h, rel = line.split()
        want[rel] = h

    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    say(f"CelebA-HQ 256: rebuilding the paper's copy in {dest}")
    say(f"  source {REPO}  revision {REVISION[:12]}  (~2.8 GB, one-off)")
    say(f"  resize to {SIZE}x{SIZE} (BICUBIC), JPEG quality {JPEG_QUALITY}, "
        f"Pillow {PIL.__version__}")

    tmp = dest + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    counts, differing, worst = {}, {}, 0.0
    for sub, parquets, n_expected in (("validation", VAL_PARQUETS, N_VAL),
                                      ("train", TRAIN_PARQUETS, N_TRAIN)):
        os.makedirs(os.path.join(tmp, sub), exist_ok=True)
        n = bad = 0
        for f in parquets:
            path = hf_hub_download(REPO, f, repo_type="dataset", revision=REVISION)
            for raw in _rows(path):
                rel = f"{sub}/{n:06d}.jpg"
                data = _convert(raw)
                if hashlib.sha256(data).hexdigest() != want.get(rel):
                    bad += 1
                if sub == "validation" and n < N_VAL:
                    d = float(np.sqrt(((fingerprint(Image.open(io.BytesIO(data)))
                                        .astype(np.float32) - man[n]) ** 2).sum()))
                    worst = max(worst, d)
                    if d >= MATCH_MAX:
                        raise SystemExit(
                            f"{rel} does not match the paper's validation image at that\n"
                            f"    position (distance {d:.1f}, limit {MATCH_MAX}); the source\n"
                            f"    is not what the paper used. Nothing was written.")
                with open(os.path.join(tmp, rel), "wb") as fh:
                    fh.write(data)
                n += 1
            say(f"  {f}: {sub} {n:,}/{n_expected:,}")
        if n != n_expected:
            raise SystemExit(f"{sub}: source yielded {n:,} images, expected "
                             f"{n_expected:,}; nothing written")
        counts[sub], differing[sub] = n, bad

    n_diff = sum(differing.values())
    json.dump({"repo": REPO, "revision": REVISION, "size": SIZE,
               "jpeg_quality": JPEG_QUALITY, "pillow": PIL.__version__,
               "checksums": os.path.basename(_CHECKSUMS),
               "files_differing": n_diff,
               "files_differing_by_split": differing,
               "validation_order_worst_fingerprint_distance": round(worst, 3),
               "n_train": counts["train"], "n_validation": counts["validation"]},
              open(os.path.join(tmp, "SOURCE.json"), "w"), indent=1)

    if not is_materialised(tmp):
        raise SystemExit(f"assembled copy does not check out:\n      {_describe(tmp)}")
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    os.replace(tmp, dest)
    if n_diff:
        say(f"CelebA-HQ ready: {dest}\n  WARNING {n_diff:,} of {N_TRAIN + N_VAL:,} files "
            f"differ from the paper's copy byte for byte ({differing}); the images and "
            f"their order are the paper's, but scores will differ slightly from the "
            f"published ones. Pillow 12.1.0 reproduces the copy exactly.")
    else:
        say(f"CelebA-HQ ready: {dest}  (all {N_TRAIN + N_VAL:,} files byte-identical "
            f"to the paper's copy)")
    return dest


if __name__ == "__main__":
    # `python3 celebahq.py [path]` -- resolve (downloading if needed) and print.
    print(resolve(sys.argv[1] if len(sys.argv) > 1 else None))
