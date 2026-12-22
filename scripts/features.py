"""Initial geometry and crystallography for periodic FCC aggregates."""
import itertools
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt
from sampling import GRID, require


def adjacency(grain):
    G = int(grain.max()) + 1
    a = np.zeros((G, G), np.float32)
    for axis in range(3):
        other = np.roll(grain, -1, axis=axis)
        changed = grain != other
        np.add.at(a, (grain[changed], other[changed]), 1)
        np.add.at(a, (other[changed], grain[changed]), 1)
    a /= np.maximum(a.sum(axis=1, keepdims=True), 1)
    return a


def geometry(grain):
    N = grain.shape[0]
    G = int(grain.max()) + 1
    coords = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing="ij"), axis=-1).astype(np.float32)
    rel = np.empty(grain.shape + (3,), np.float32)
    distance = np.empty(grain.shape, np.float32)
    normal = np.empty(grain.shape + (3,), np.float32)
    counts = np.bincount(grain.ravel(), minlength=G).astype(np.float32)
    assert (counts > 0).all()
    for g in range(G):
        mask = grain == g
        occupied = coords[mask]
        theta = 2 * np.pi * occupied / N
        center = np.mod(
            np.arctan2(np.sin(theta).mean(axis=0), np.cos(theta).mean(axis=0)) * N / (2 * np.pi), N
        )
        rel[mask] = ((occupied - center + N / 2) % N - N / 2) / N
        tiled = np.tile(mask, (3, 3, 3))
        d = distance_transform_edt(tiled)[N : 2 * N, N : 2 * N, N : 2 * N].astype(np.float32)
        distance[mask] = d[mask] / N
        grad = np.stack(
            [(np.roll(d, -1, axis=a) - np.roll(d, 1, axis=a)) * 0.5 for a in range(3)], axis=-1
        )
        grad /= np.maximum(np.linalg.norm(grad, axis=-1, keepdims=True), 1e-6)
        normal[mask] = grad[mask]
    vol = (counts / counts.sum())[grain][..., None]
    return np.concatenate((rel, distance[..., None], normal, vol), axis=-1), adjacency(grain)


def slip_systems():
    normals = np.array(((1, 1, 1), (1, -1, 1), (-1, 1, 1), (1, 1, -1)), np.float32)
    normals /= np.sqrt(3)
    dirs = []
    for d in itertools.product((-1, 0, 1), repeat=3):
        d = np.array(d, np.float32)
        if np.count_nonzero(d) != 2:
            continue
        if d[np.flatnonzero(d)[0]] < 0:
            continue
        dirs.append(d / np.sqrt(2))
    slip = []
    for n in normals:
        selected = [(n, d) for d in dirs if abs(float(n @ d)) < 1e-6]
        assert len(selected) == 3
        slip.extend(selected)
    return np.stack([x[0] for x in slip]), np.stack([x[1] for x in slip])


NORMALS, DIRECTIONS = slip_systems()


def orientation_features(quat):
    G = len(quat)
    R = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix().astype(np.float32)
    factors = []
    modulus = []
    for rr in (R, np.swapaxes(R, 1, 2)):
        n = np.einsum("gij,sj->gsi", rr, NORMALS)
        d = np.einsum("gij,sj->gsi", rr, DIRECTIONS)
        factors.append(np.sort(np.abs(n[..., 0] * d[..., 0]), axis=-1))
        modulus.append((rr[:, 0, :] ** 4).sum(axis=-1, keepdims=True))
    return np.concatenate((quat, R.reshape((G, 9)), *factors, *modulus), axis=-1).astype(np.float32)


def morphology(grain, geo=None):
    G = int(grain.max()) + 1
    counts = np.bincount(grain.ravel(), minlength=G).astype(np.float32)
    volume = (counts / counts.sum())[:, None]
    interface = []
    for axis in range(3):
        changed = grain != np.roll(grain, -1, axis=axis)
        interface.append((np.bincount(grain[changed], minlength=G) / counts)[:, None])
    if geo is None:
        geo, _ = geometry(grain)
    spread = np.stack(
        [
            np.bincount(grain.ravel(), weights=(geo[..., a] ** 2).ravel(), minlength=G) / counts
            for a in range(3)
        ],
        axis=-1,
    )
    return np.concatenate((volume, *interface, spread), axis=-1).astype(np.float32)


def stiffness21(quat, backend="damask", elastic=(106.75e9, 60.41e9, 28.34e9)):
    """Upper triangular Voigt entries in units of 100 GPa. Scalar-first q."""
    q = np.asarray(quat, dtype=float)
    if backend == "damask":
        import damask

        o = damask.Orientation(rotation=q, lattice="cF")
        R = o.as_matrix().swapaxes(-1, -2)
    elif backend == "scipy":
        # Active crystal-to-sample matrix for the scalar-first convention here.
        R = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    else:
        raise ValueError("Choose damask or scipy")
    I = np.eye(3)
    C11, C12, C44 = elastic
    C = (
        C12 * np.einsum("ij,kl->ijkl", I, I)
        + C44 * (np.einsum("ik,jl->ijkl", I, I) + np.einsum("il,jk->ijkl", I, I))
        + (C11 - C12 - 2 * C44) * np.einsum("...ia,...ja,...ka,...la->...ijkl", R, R, R, R)
    )
    pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    upper = [(a, b) for a in range(6) for b in range(a, 6)]
    return np.stack(
        [C[..., pairs[a][0], pairs[a][1], pairs[b][0], pairs[b][1]] / 1e11 for a, b in upper], -1
    ).astype(np.float32)


def construct(grain, quat, backend="damask", elastic=(106.75e9, 60.41e9, 28.34e9)):
    """Build one label-free case. Stacking matching grids creates a bank."""
    grain = np.asarray(grain)
    quat = np.asarray(quat, dtype=np.float32)
    g = len(quat)
    require(
        grain.dtype.kind in "iu" and g in GRID and grain.shape == (GRID[g],) * 3, "Invalid grid"
    )
    require(
        np.array_equal(np.unique(grain), np.arange(g)),
        "Expected contiguous IDs and occupied grains",
    )
    require(
        quat.shape == (g, 4)
        and np.isfinite(quat).all()
        and np.allclose(np.linalg.norm(quat, axis=1), 1.0, rtol=0, atol=2e-6),
        "Expected one unit quaternion per grain",
    )
    grain = grain.astype(np.int64)
    geo, adj = geometry(grain)
    counts = np.bincount(grain.ravel(), minlength=g)
    return dict(
        grain=grain,
        quat=quat,
        base=np.concatenate((orientation_features(quat), morphology(grain, geo)), axis=-1).astype(
            np.float32
        ),
        static=np.concatenate((quat[grain], geo), axis=-1).astype(np.float32),
        stiffness21=stiffness21(quat, backend, elastic),
        volume=(counts / counts.sum()).astype(np.float32),
        adj=adj,
    )


def centers():
    a = 1 / np.sqrt(2)
    c = 1 / np.sqrt(3)
    cs = {
        "C100": np.eye(3),
        "C110": np.array([[a, -a, 0], [a, a, 0], [0, 0, 1.0]]),
        "C111": np.array(
            [[c, -c, -c], [c, (1 + c) / 2, -(1 - c) / 2], [c, -(1 - c) / 2, (1 + c) / 2]]
        ),
    }
    for k, v in cs.items():
        assert np.allclose(v.T @ v, np.eye(3), atol=1e-14) and abs(np.linalg.det(v) - 1) < 1e-14
    assert np.allclose(cs["C110"][:, 0], [a, a, 0]) and np.allclose(cs["C111"][:, 0], [c, c, c])
    return cs


def orientations(group, g, seed):
    """Synthetic or prospective orientations. The cap is uniform in angle."""
    rng = np.random.default_rng(seed)
    if group == "random":
        q = rng.normal(size=(g, 4))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
    else:
        center = centers()["C100" if group == "weak" else group]
        axis = rng.normal(size=(g, 3))
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        angle = rng.uniform(0, np.deg2rad(45 if group == "weak" else 15), g)
        # In passive convention the perturbation multiplies the centre on
        # the right of the perturbation matrix. Transpose for SciPy.
        active = center.T @ Rotation.from_rotvec(axis * angle[:, None]).as_matrix()
        q = Rotation.from_matrix(active).as_quat()[:, [3, 0, 1, 2]]
    return np.where(q[:, :1] < 0, -q, q)


def tessellation(g, seed):
    """Periodic Voronoi labels at voxel centres, with no reseeding."""
    from scipy.spatial import cKDTree

    n = GRID[g]
    points = np.random.default_rng(seed).random((g, 3))
    grid = (np.indices((n, n, n)).transpose(1, 2, 3, 0) + 0.5) / n
    _, grain = cKDTree(points, boxsize=1.0).query(grid)
    require(len(np.unique(grain)) == g, "Voronoi cell without a voxel")
    return grain
