"""
Smart low poly: choose a face budget that fits the object.

Commercial "smart low poly" / "smart mesh" tools combine two ideas:

1. Decimate with an error metric (quadric edge collapse) so that triangles are
   spent where the surface bends and removed where it is flat.
2. Move the detail that decimation removes into textures (a baked tangent-space
   normal map), so a few thousand triangles still shade like a dense mesh.

TRELLIS.2 already has both (cumesh QEM simplification and the normal map baker
in `normal_map.py`). What was missing is deciding *how many* faces to keep.
A fixed number wastes budget on a crate and starves a character.

This module measures how complex a mesh is and maps that onto a face range
for a target platform. It is pure numpy, so it runs without a GPU.

Complexity measure
------------------
The sum over interior edges of (dihedral angle x edge length), divided by
sqrt(surface area), is the integrated mean curvature of the surface made
scale invariant. A sphere scores about 7.1 (8*pi*r / sqrt(4*pi*r^2)), a cube
about 7.7, and bumpy,
multi-part or thin-featured shapes score much higher. Face normals are
smoothed first so scan-like noise and voxel staircases do not read as detail.
The score is mapped on a log scale to [0, 1] and used to interpolate the face
count between the platform minimum and maximum.
"""
from typing import Dict, Optional, Tuple, Union
import numpy as np

# (min_faces, max_faces). "Faces" are triangles.
PLATFORM_PRESETS: Dict[str, Tuple[int, int]] = {
    'mobile': (2_000, 15_000),
    'vr': (5_000, 40_000),
    'desktop': (10_000, 150_000),
}
DEFAULT_PLATFORM = 'vr'

# Complexity score range that maps to [0, 1]. Heuristic: see module docstring.
_IMC_LOW = 7.0
_IMC_HIGH = 70.0


def _face_normals_area(vertices: np.ndarray, faces: np.ndarray):
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    ln = np.linalg.norm(cr, axis=1)
    n = cr / np.maximum(ln, 1e-20)[:, None]
    return n, 0.5 * ln


def _edge_adjacency(vertices: np.ndarray, faces: np.ndarray):
    """
    Returns (fa, fb, length) for every edge shared by exactly two faces.
    Boundary and non-manifold edges are skipped.
    """
    F = faces.shape[0]
    e = np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1).reshape(-1, 2)
    fid = np.repeat(np.arange(F), 3)
    lo, hi = e.min(axis=1), e.max(axis=1)
    key = lo.astype(np.int64) * (int(faces.max()) + 1) + hi
    order = np.argsort(key, kind='stable')
    key_s = key[order]
    # edges used by exactly two faces
    start = np.flatnonzero(np.r_[True, key_s[1:] != key_s[:-1]])
    count = np.diff(np.r_[start, key_s.size])
    pair = start[count == 2]
    ia, ib = order[pair], order[pair + 1]
    fa, fb = fid[ia], fid[ib]
    length = np.linalg.norm(vertices[lo[ia]] - vertices[hi[ia]], axis=1)
    return fa, fb, length


def analyze_complexity(
    vertices: np.ndarray,
    faces: np.ndarray,
    smooth_iterations: int = 4,
) -> Dict[str, float]:
    """
    Measure how geometrically complex a triangle mesh is.

    Args:
        vertices: (V, 3) float array
        faces: (F, 3) int array
        smooth_iterations: rounds of face-normal smoothing that suppress noise

    Returns:
        dict with
            complexity: score in [0, 1], 0 = simple, 1 = very complex
            curvature: scale-invariant integrated mean curvature
            components: number of significant connected pieces
            area, diagonal: surface area and bounding box diagonal
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if faces.shape[0] == 0:
        raise ValueError('Mesh has no faces.')

    normals, areas = _face_normals_area(vertices, faces)
    area = float(areas.sum())
    diagonal = float(np.linalg.norm(vertices.max(0) - vertices.min(0)))
    fa, fb, length = _edge_adjacency(vertices, faces)

    # Smooth normals over face adjacency (area weighted) to drop noise.
    if smooth_iterations > 0 and fa.size:
        F = faces.shape[0]
        for _ in range(smooth_iterations):
            w = normals * areas[:, None]
            acc = w.copy()
            for k in range(3):
                acc[:, k] += np.bincount(fa, weights=w[fb, k], minlength=F)
                acc[:, k] += np.bincount(fb, weights=w[fa, k], minlength=F)
            n = np.linalg.norm(acc, axis=1, keepdims=True)
            normals = acc / np.maximum(n, 1e-20)

    if fa.size:
        cos = np.clip((normals[fa] * normals[fb]).sum(1), -1.0, 1.0)
        theta = np.arccos(cos)
    else:
        theta = np.zeros(0)
        length = np.zeros(0)

    norm = np.sqrt(max(area, 1e-20))
    curvature = float((theta * length).sum() / norm)

    # Significant connected components (>= 0.5% of area).
    roots = _components(fa, fb, faces.shape[0])
    comp_area = np.bincount(roots, weights=areas)
    components = int((comp_area >= 0.005 * area).sum())

    # Extra pieces cost faces on their own (each needs a minimum silhouette).
    imc = curvature * (1.0 + 0.1 * max(components - 1, 0))
    score = np.log(max(imc, 1e-9) / _IMC_LOW) / np.log(_IMC_HIGH / _IMC_LOW)
    score = float(np.clip(score, 0.0, 1.0))
    return dict(
        complexity=score, curvature=curvature,
        components=components, area=area, diagonal=diagonal,
    )


def _components(fa, fb, n):
    """Connected components of the face adjacency graph by min-label propagation."""
    labels = np.arange(n)
    while True:
        m = np.minimum(labels[fa], labels[fb])
        new = labels.copy()
        np.minimum.at(new, fa, m)
        np.minimum.at(new, fb, m)
        new = new[new]  # pointer jumping
        if np.array_equal(new, labels):
            return labels
        labels = new


def resolve_platform(platform: Union[str, Tuple[int, int]]) -> Tuple[int, int]:
    if isinstance(platform, (tuple, list)):
        lo, hi = int(platform[0]), int(platform[1])
    else:
        if platform not in PLATFORM_PRESETS:
            raise ValueError(f"Unknown platform '{platform}'. Choose from: {', '.join(PLATFORM_PRESETS)}")
        lo, hi = PLATFORM_PRESETS[platform]
    if not 4 <= lo <= hi:
        raise ValueError(f'Face range must satisfy 4 <= min <= max, got ({lo}, {hi}).')
    return lo, hi


def auto_face_budget(
    vertices: np.ndarray,
    faces: np.ndarray,
    platform: Union[str, Tuple[int, int]] = DEFAULT_PLATFORM,
) -> Tuple[int, Dict[str, float]]:
    """
    Pick a face count for this mesh.

    Args:
        vertices, faces: the high-resolution mesh
        platform: 'mobile', 'vr', 'desktop', or an explicit (min_faces, max_faces)

    Returns:
        (face_count, analysis) where analysis is the dict from analyze_complexity
        plus the chosen range. The count never exceeds the input face count.
    """
    lo, hi = resolve_platform(platform)
    info = analyze_complexity(vertices, faces)
    budget = lo * (hi / lo) ** info['complexity']  # log interpolation
    budget = int(round(min(budget, faces.shape[0])))
    info.update(min_faces=lo, max_faces=hi, budget=budget)
    return budget, info


def validate_manual_target(target: int, input_faces: Optional[int] = None) -> int:
    """Validate a hand-set face count. Clamps to the input size, rejects nonsense."""
    target = int(target)
    if target < 4:
        raise ValueError(f'Face count must be at least 4, got {target}.')
    if input_faces is not None:
        target = min(target, int(input_faces))
    return target


def parse_face_setting(value: Union[str, int, None]) -> Union[int, str, None]:
    """CLI helper: 'auto' stays 'auto', digits become int (accepts 8k / 12000)."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    v = str(value).strip().lower()
    if v == 'auto':
        return 'auto'
    mult = 1
    if v.endswith('k'):
        mult, v = 1000, v[:-1]
    return int(float(v) * mult)
