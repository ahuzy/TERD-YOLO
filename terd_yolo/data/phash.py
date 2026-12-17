"""64-bit perceptual hash (pHash) and near-duplicate screening between test and training images."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy.fft import dct


def phash(img: Union[str, Path, np.ndarray], hash_size: int = 8, highfreq_factor: int = 4) -> int:
    """pHash: grayscale -> 32x32 -> 2-D DCT -> top-left 8x8 block -> bits above the median (DC term excluded)."""
    if not isinstance(img, np.ndarray):
        img = cv2.imread(str(img))
        if img is None:
            raise FileNotFoundError("Cannot read image for hashing")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    n = hash_size * highfreq_factor
    small = cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA).astype(np.float64)
    coeffs = dct(dct(small, axis=0, norm="ortho"), axis=1, norm="ortho")[:hash_size, :hash_size]
    med = np.median(coeffs.flatten()[1:])
    bits = (coeffs > med).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def phash_imagehash(path: Union[str, Path]) -> int:
    """pHash computed with the ``imagehash`` package (``imagehash.phash``, 8x8 bits), as an integer.

    ``imagehash`` resizes with PIL and takes the median over all 64 coefficients (DC included), so
    distances can differ slightly from :func:`phash`; use the backend that produced the original list.
    """
    try:
        import imagehash
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("pip install imagehash pillow") from exc
    with Image.open(path) as im:
        return int(str(imagehash.phash(im)), 16)


def hamming(a: int, b: int) -> int:
    """Number of differing bits between two hashes."""
    return bin(a ^ b).count("1")


def hash_files(paths: Iterable[Union[str, Path]], backend: str = "builtin") -> Dict[str, int]:
    """pHash for each path, keyed by the path string (``backend``: ``builtin`` or ``imagehash``)."""
    fn = {"builtin": phash, "imagehash": phash_imagehash}[backend]
    return {str(p): fn(p) for p in paths}


def find_near_duplicates(
    test_hashes: Dict[str, int], train_hashes: Dict[str, int], max_distance: int = 6
) -> List[Tuple[str, str, int]]:
    """Test images whose hash lies within ``max_distance`` of any training hash: (test, nearest train, distance)."""
    train_keys = list(train_hashes)
    train_arr = np.array([train_hashes[k] for k in train_keys], dtype=np.uint64)
    out: List[Tuple[str, str, int]] = []
    for t, h in test_hashes.items():
        if not len(train_arr):
            break
        x = np.bitwise_xor(train_arr, np.uint64(h))
        dists = np.array([bin(int(v)).count("1") for v in x])
        j = int(dists.argmin())
        if dists[j] <= max_distance:
            out.append((t, train_keys[j], int(dists[j])))
    return out


def within_set_duplicates(hashes: Dict[str, int], max_distance: int = 6) -> List[Tuple[str, str, int]]:
    """Pairs inside one set (e.g. the test set) that are near-duplicates of each other."""
    keys: Sequence[str] = list(hashes)
    out = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            d = hamming(hashes[keys[i]], hashes[keys[j]])
            if d <= max_distance:
                out.append((keys[i], keys[j], d))
    return out


def duplicate_groups(pairs: Sequence[Tuple[str, str, int]]) -> List[List[str]]:
    """Connected components of near-duplicate pairs: each group lists images that are linked by a chain of pairs."""
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    groups: Dict[str, List[str]] = {}
    for x in list(parent):
        groups.setdefault(find(x), []).append(x)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])
