"""Export TacEx/UIPC gelpad contact reactions as Newton force grids."""

from __future__ import annotations

import numpy as np


def _scatter_force_grid(xy: np.ndarray, force: np.ndarray, bounds: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bilinearly deposit nodal forces while preserving their vector sum."""
    height, width = shape
    lo, hi = bounds
    uv = (xy - lo) / (hi - lo) * np.array([width - 1, height - 1])
    if not np.isfinite(uv).all() or np.any(uv < -1e-6) or np.any(uv > np.array([width - 1, height - 1]) + 1e-6):
        raise ValueError("FEM surface nodes fall outside the reference force grid")
    uv = np.clip(uv, 0, [width - 1, height - 1])
    x, y = np.floor(uv).astype(int).T
    ax, ay = (uv - np.floor(uv)).T
    grid = np.zeros((height, width, 3), dtype=np.float64)
    for dx, dy, weight in (
        (0, 0, (1 - ax) * (1 - ay)),
        (1, 0, ax * (1 - ay)),
        (0, 1, (1 - ax) * ay),
        (1, 1, ax * ay),
    ):
        np.add.at(grid, (np.minimum(y + dy, height - 1), np.minimum(x + dx, width - 1)), force * weight[:, None])
    np.testing.assert_allclose(grid.sum(axis=(0, 1)), force.sum(axis=0), atol=1e-10, rtol=1e-9)
    return grid


class ForceArrayExporter:
    """Export selected gelpad surface contact reactions as ``[H, W, 3]`` Newtons."""

    def __init__(self, tactile, shape: tuple[int, int] = (9, 8)) -> None:
        from uipc import builtin
        from uipc.core import ContactSystemFeature

        self.tactile = tactile
        self.shape = tuple(int(value) for value in shape)
        if len(self.shape) != 2 or min(self.shape) < 2:
            raise ValueError(f"Invalid FEM grid shape: {self.shape}")
        if not len(tactile.attachment.attachment_points_idx):
            raise ValueError(f"{tactile.name} gelpad has no attachment points")
        self.feature = tactile.uipc_sim.world.features().find(ContactSystemFeature)
        if self.feature is None:
            raise RuntimeError("UIPC ContactSystemFeature is unavailable")
        slots = tactile.gelpad.geo_slot_list
        if len(slots) != 1:
            raise ValueError(f"Expected one gelpad geometry, found {len(slots)}")
        self.geometry = slots[0].geometry()
        self.offset = int(self.geometry.meta().find(builtin.global_vertex_offset).view()[0])
        self.count = len(self.geometry.positions().view())
        marker_sim = tactile.sensor.marker_motion_simulator.marker_motion_sim
        self.surface_ids = np.asarray(marker_sim.vertices_on_surface, dtype=np.int64)
        if self.surface_ids.size == 0 or np.any(self.surface_ids < 0) or np.any(self.surface_ids >= self.count):
            raise ValueError("Invalid gelpad surface node indices")
        self.reference = tactile.get_init_pts().detach().cpu().numpy().copy()
        if self.reference.shape != (self.count, 3) or not np.isfinite(self.reference).all():
            raise ValueError(f"Invalid reference gelpad geometry: {self.reference.shape}")

        self.axes = np.array([1, 0])
        xy = self.reference[self.surface_ids][:, self.axes]
        self.bounds = np.stack([xy.min(axis=0), xy.max(axis=0)])
        if np.any(self.bounds[1] <= self.bounds[0]):
            raise ValueError("Degenerate gelpad surface extent")

    def read(self) -> dict[str, np.ndarray | float | int]:
        from uipc.geometry import Geometry

        exported = Geometry()
        self.feature.contact_gradient(exported)
        instances = exported.instances()
        ids_attr = instances.find("i")
        grad_attr = instances.find("grad")
        if ids_attr is None or grad_attr is None:
            raise RuntimeError("UIPC contact gradients lack required 'i'/'grad' attributes")
        ids = np.asarray(ids_attr.view()).reshape(-1).astype(np.int64, copy=False)
        grad = np.asarray(grad_attr.view()).reshape(-1, 3)
        if len(ids) != len(grad) or not np.isfinite(grad).all():
            raise ValueError("Invalid UIPC contact gradient snapshot")
        dt = float(self.tactile.uipc_sim.cfg.dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError(f"Invalid UIPC timestep: {dt}")

        selected = (ids >= self.offset) & (ids < self.offset + self.count)
        world_force = np.zeros((self.count, 3), dtype=np.float64)
        np.add.at(world_force, ids[selected] - self.offset, -grad[selected] / dt**2)
        pose = self.tactile.get_attach_pose().to_transformation_matrix()
        local_from_world = self.tactile.attach_to_init.detach().cpu().numpy() @ np.linalg.inv(pose)
        rotation = local_from_world[:3, :3]
        if not np.isfinite(rotation).all() or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5):
            raise ValueError("Invalid world-to-initial-gelpad rotation")
        local_force = world_force @ rotation.T
        surface_force = local_force[self.surface_ids]
        grid = _scatter_force_grid(
            self.reference[self.surface_ids][:, self.axes],
            surface_force,
            self.bounds,
            self.shape,
        )

        self_contact_count = 0
        for kind in ("PP", "PE", "PT", "EE"):
            primitives = Geometry()
            self.feature.contact_primitives(kind, primitives)
            topo = primitives.instances().find("topo")
            if topo is not None and len(topo.view()):
                primitive_ids = np.asarray(topo.view()).reshape(len(topo.view()), -1)
                on_pad = (primitive_ids >= self.offset) & (primitive_ids < self.offset + self.count)
                self_contact_count += int(on_pad.all(axis=1).sum())

        result: dict[str, np.ndarray | float | int] = {
            "force_grid_N": grid.astype(np.float32),
            "surface_force_N": surface_force.astype(np.float32),
            "local_from_world": local_from_world.astype(np.float64),
            "sum_force_N": surface_force.sum(axis=0),
            "dt_s": dt,
            "self_contact_primitive_count": self_contact_count,
        }
        force_grid = result["force_grid_N"]
        valid_shape = isinstance(force_grid, np.ndarray) and force_grid.shape == (*self.shape, 3)
        if not valid_shape or not np.isfinite(force_grid).all():
            raise ValueError("Invalid exported FEM grid")
        return result
