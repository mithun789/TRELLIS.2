"""CPU tests for smart_lowpoly. Run: python -m pytest tests/test_smart_lowpoly.py"""
import importlib.util
import os
import numpy as np
import pytest

_p = os.path.join(os.path.dirname(__file__), '..', 'o-voxel', 'o_voxel', 'smart_lowpoly.py')
_spec = importlib.util.spec_from_file_location('smart_lowpoly', _p)
sl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sl)


def icosphere(subdiv=3, radius=1.0, center=(0, 0, 0)):
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
                  [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                  [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(subdiv):
        cache, nf = {}, []
        v = list(v)

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = (v[a] + v[b]) / 2
                v.append(m / np.linalg.norm(m))
                cache[k] = len(v) - 1
            return cache[k]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        v, f = np.array(v), np.array(nf)
    return v * radius + np.array(center), f


def subdivided_cube(n=12):
    verts, faces = [], []
    for axis in range(3):
        for sign in (-0.5, 0.5):
            g = np.linspace(-0.5, 0.5, n + 1)
            u, w = np.meshgrid(g, g, indexing='ij')
            pts = np.zeros((u.size, 3))
            a1, a2 = [i for i in range(3) if i != axis]
            pts[:, axis], pts[:, a1], pts[:, a2] = sign, u.ravel(), w.ravel()
            base = sum(len(x) for x in verts)
            verts.append(pts)
            for i in range(n):
                for j in range(n):
                    p = base + i * (n + 1) + j
                    q = [p, p + 1, p + n + 2, p + n + 1]
                    faces += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    v, f = np.concatenate(verts), np.array(faces)
    # weld duplicate vertices
    key = np.round(v, 6)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    f = inv.ravel()[f]
    # fix winding to point outward
    c = uniq[f].mean(1)
    nrm = np.cross(uniq[f[:, 1]] - uniq[f[:, 0]], uniq[f[:, 2]] - uniq[f[:, 0]])
    flip = (nrm * c).sum(1) < 0
    f[flip] = f[flip][:, ::-1]
    return uniq, f


def merge(*meshes):
    vs, fs, off = [], [], 0
    for v, f in meshes:
        vs.append(v), fs.append(f + off)
        off += len(v)
    return np.concatenate(vs), np.concatenate(fs)


def bumpy(subdiv=4, bumps=12, amp=0.25, seed=0):
    v, f = icosphere(subdiv)
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(bumps, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = 1 + amp * np.exp(8 * (v @ d.T - 1)).sum(1)
    return v * r[:, None], f


def test_scale_and_translation_invariant():
    v, f = icosphere(3)
    a = sl.analyze_complexity(v, f)
    b = sl.analyze_complexity(v * 37 + 5, f)
    assert a['curvature'] == pytest.approx(b['curvature'], rel=1e-6)


def test_sphere_curvature_near_theory():
    v, f = icosphere(4)
    a = sl.analyze_complexity(v, f, smooth_iterations=0)
    assert 6.8 < a['curvature'] < 7.4  # 8*pi*r / sqrt(4*pi*r^2) = 7.09


def test_cube_and_sphere_both_simple():
    assert sl.analyze_complexity(*subdivided_cube())['complexity'] < 0.3
    assert sl.analyze_complexity(*icosphere(3))['complexity'] < 0.2


def test_complexity_ordering():
    sphere = sl.analyze_complexity(*icosphere(4))['complexity']
    bumps = sl.analyze_complexity(*bumpy(4, bumps=12, amp=0.6))['complexity']
    many = sl.analyze_complexity(*merge(*[icosphere(3, 0.2, (i * 1.0, 0, 0)) for i in range(8)]))
    assert sphere < bumps
    assert many['components'] == 8
    assert many['complexity'] > sphere


def test_resolution_independent():
    lo = sl.analyze_complexity(*bumpy(3, amp=0.6))['complexity']
    hi = sl.analyze_complexity(*bumpy(5, amp=0.6))['complexity']
    assert abs(lo - hi) < 0.15


def test_noise_does_not_inflate():
    v, f = icosphere(5)
    clean = sl.analyze_complexity(v, f)['complexity']
    rng = np.random.default_rng(1)
    noisy = sl.analyze_complexity(v * (1 + rng.normal(0, 0.002, (len(v), 1))), f)['complexity']
    assert noisy - clean < 0.2


def test_budget_within_range_and_monotonic():
    simple = icosphere(6)
    complex_ = bumpy(6, bumps=40, amp=0.6)
    for plat in sl.PLATFORM_PRESETS:
        lo, hi = sl.PLATFORM_PRESETS[plat]
        bs, _ = sl.auto_face_budget(*simple, platform=plat)
        bc, _ = sl.auto_face_budget(*complex_, platform=plat)
        assert lo <= bs <= bc <= hi


def test_budget_capped_by_input_faces():
    v, f = icosphere(1)  # 80 faces
    b, _ = sl.auto_face_budget(v, f, platform='desktop')
    assert b <= len(f)


def test_platform_validation_and_custom_range():
    with pytest.raises(ValueError):
        sl.resolve_platform('toaster')
    with pytest.raises(ValueError):
        sl.resolve_platform((100, 10))
    b, info = sl.auto_face_budget(*icosphere(5), platform=(3000, 6000))
    assert 3000 <= b <= 6000


def test_manual_and_parse():
    assert sl.validate_manual_target(5000, 100) == 100
    assert sl.validate_manual_target(5000) == 5000
    with pytest.raises(ValueError):
        sl.validate_manual_target(1)
    assert sl.parse_face_setting('auto') == 'auto'
    assert sl.parse_face_setting('8k') == 8000
    assert sl.parse_face_setting('12000') == 12000


def test_open_mesh_ok():
    v, f = icosphere(3)
    sl.analyze_complexity(v, f[: len(f) // 2])  # boundary edges skipped
