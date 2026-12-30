"""Find the tools with a simulated RGB-D camera: depth image -> points -> plane -> clusters -> pose.

`backproject` is copied, and `segment` adapted, from my own public repo (MIT licence)
https://github.com/1371aliahmadi/surgical-tray-3d-perception (stage1/capture.py, baseline.py, commit ed4ebfa).
The fit to the known tool shape (ICP, from Open3D) is new here.
"""
import mujoco
import numpy as np
import open3d as o3d

from . import scene

SIZE = (480, 640)
NOISE_K = 0.0074        # depth noise = NOISE_K * z^2, about 1.5 mm at 0.45 m (rough RealSense D435 value)
PLANE_DIST, MIN_HEIGHT = 0.004, 0.015
DBSCAN_EPS, DBSCAN_MIN, MIN_POINTS = 0.012, 10, 60


def backproject(depth_m, K, cam2world, valid):
    """Pinhole back-projection. depth_m: HxW metres (z along OpenCV optical axis).
    Returns world points (N, 3) and the (row, column) of the pixels used."""
    v, u = np.nonzero(valid)
    z = depth_m[v, u]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (u + 0.5 - cx) * z / fx
    y = (v + 0.5 - cy) * z / fy
    pts_cam = np.stack([x, y, z, np.ones_like(z)], axis=1)
    pts_world = pts_cam @ cam2world.T
    return pts_world[:, :3], (v, u)


class Camera:
    def __init__(self, model, name="tools"):
        self.m, self.name, self.id = model, name, model.camera(name).id
        self.renderer = mujoco.Renderer(model, *SIZE)
        f = SIZE[0] / 2 / np.tan(np.radians(model.cam_fovy[self.id]) / 2)
        self.K = np.array([[f, 0, SIZE[1] / 2], [0, f, SIZE[0] / 2], [0, 0, 1]])

    def shoot(self, data, noise=0.0, rng=None):
        """RGB image, depth image [m] and camera pose. noise = factor on NOISE_K."""
        r = self.renderer
        r.update_scene(data, self.name)
        rgb = r.render()
        r.enable_depth_rendering()
        r.update_scene(data, self.name)
        depth = r.render().astype(float)
        r.disable_depth_rendering()
        if noise > 0:
            depth += rng.normal(0, noise * NOISE_K * depth**2)
        T = np.eye(4)       # MuJoCo cameras look along -z with y up; OpenCV looks along +z with y down
        T[:3, :3] = data.cam_xmat[self.id].reshape(3, 3) @ np.diag([1, -1, -1])
        T[:3, 3] = data.cam_xpos[self.id]
        return rgb, depth, T


def cloud(points):
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))


def segment(xyz):
    """Largest plane near the holder top = holder; what sticks out of it = tools; DBSCAN splits them."""
    o3d.utility.random.seed(0)
    (a, b, c, d), _ = cloud(xyz).segment_plane(distance_threshold=PLANE_DIST, ransac_n=3, num_iterations=1000)
    if c < 0:
        a, b, c, d = -a, -b, -c, -d
    height = xyz @ np.array([a, b, c]) + d
    above = np.where(height > MIN_HEIGHT)[0]
    lab = np.array(cloud(xyz[above]).cluster_dbscan(eps=DBSCAN_EPS, min_points=DBSCAN_MIN))
    return [above[lab == k] for k in range(lab.max() + 1 if len(lab) else 0) if (lab == k).sum() >= MIN_POINTS]


def tool_shape(model, i, n=1500, seed=0):
    """Points on the surface of tool i relative to its grip point, from the known shape."""
    rng, b, out = np.random.default_rng(seed), model.body(scene.TOOLS[i]).id, []
    for g in np.where(model.geom_bodyid == b)[0]:
        s, pos = model.geom_size[g], model.geom_pos[g]
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            mesh = o3d.geometry.TriangleMesh.create_cylinder(s[0], 2 * s[1])
        else:
            mesh = o3d.geometry.TriangleMesh.create_box(*(2 * s)).translate(-s)
        o3d.utility.random.seed(int(rng.integers(1 << 30)))
        out.append(np.asarray(mesh.sample_points_uniformly(n).points) + pos)
    p = np.concatenate(out)
    return p[p[:, 2] + scene.GRIP_Z > scene.HOLDER_SIZE[2]]      # only what sticks out of the holder


def find_tools(model, rgb, depth, K, T):
    """Returns {tool index: estimated grip point (3,)}. Tools are told apart by colour."""
    xyz, (v, u) = backproject(depth, K, T, (depth > 0) & (depth < 1.5))
    keep = (xyz[:, 0] > 0.35) & (xyz[:, 0] < 0.49) & (np.abs(xyz[:, 1]) < 0.32) & (xyz[:, 2] > 0.055) & (xyz[:, 2] < 0.20)
    xyz, col = xyz[keep], rgb[v, u][keep] / 255.0
    found = {}
    for idx in segment(xyz):
        c = col[idx]
        c = c[np.ptp(c, axis=1) > 0.25 * c.max(1)]          # ignore grey pixels (steel, holder)
        if len(c) < 10:
            continue
        hue = c.mean(0) / np.linalg.norm(c.mean(0))
        ref = np.array(scene.COLORS)[:, :3]
        i = int(np.argmax(ref @ hue / np.linalg.norm(ref, axis=1)))
        pts, shape = xyz[idx], tool_shape(model, i)
        start = np.eye(4)
        # first guess: middle on middle, known height
        start[:2, 3] = shape[:, :2].mean(0) - pts[:, :2].mean(0)
        start[2, 3] = -scene.GRIP_Z
        fit = o3d.pipelines.registration.registration_icp(
            cloud(pts), cloud(shape), 0.03, start,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
        grip = np.linalg.inv(fit.transformation)[:3, 3]     # tool origin (grip point) in the world
        if i not in found or len(idx) > found[i][1]:
            found[i] = (grip, len(idx))
    return {i: g for i, (g, _) in found.items()}


def random_layout(rng):
    """Tools in a random slot order, holder moved by up to 1.5 cm."""
    return scene.SLOTS[rng.permutation(4)] + rng.uniform(-0.015, 0.015, 2)
