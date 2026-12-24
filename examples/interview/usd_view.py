"""Draws one controller.Scenario in the USD stage of a running Kit application.

Display only.  Nothing in this file is read back into the engine: poses come in as the
controller's float64 matrices and are written out, never the other way round.

How the plant is drawn
    * Prototypes are shared by asset, material class and rotation. Static objects are instances of those
      meshes in a single PointInstancer, which keeps the stage small and the frame rate
      high.
    * A PointInstancer is less precise than the engine.  Positions are single precision.
      Orientations are worse: the only orientation attribute this renderer reads is the
      half-precision ``orientations``.  It ignores the single-precision ``orientationsf``
      (with that one alone every rotated object was drawn unrotated), and half precision
      draws a 4 m machine up to 3 mm away from where it stands.  So no orientation is
      encoded in that attribute: every distinct rotation of an asset becomes a prototype of its own,
      with the rotation applied to the vertices in double precision.  That costs about
      2,200 extra prototypes on the large plant and leaves ``display_error_mm``, the
      worst displacement of any drawn point, at a few micrometres.  The display is still
      never used as input.
    * The objects the slider moves are taken out of the instancer (``invisibleIds``) and
      drawn as ordinary prims with a double-precision transform, up to three times:
      where they are committed, at the requested target, and where the path was stopped.
      Accepted placements also update the hidden instances so that changing the
      selection returns the previous subject to the plant at its committed position.
    * Blue and gold show the two objects. A measured intersection replaces
      the covered surfaces in red. Hiding it restores both input surfaces.
    * Hiding storeys is a display filter.  The engine always checks the whole plant.

Conventions: the stage is Z-up in metres, like the engine.  The engine's matrices have
the translation in the last column; Gf.Matrix4d uses row vectors, so every matrix is
transposed on the way out (``_gf``).
"""
from __future__ import annotations

import numpy as np
import omni.ui as ui
import omni.ui.scene as sc
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

from fabclash import fab, shapes
from framing import fit_distance, locate_view
from ghost import GhostLayer, draft_picks
from presentation import row_key

# One colour per object class, in the order of fab.CLASS_NAMES.
CLASS_COLOR = {
    "structure": (0.62, 0.63, 0.64), "tool": (0.25, 0.47, 0.75), "precision": (0.90, 0.55, 0.10),
    "utility": (0.30, 0.60, 0.45), "power": (0.80, 0.70, 0.20), "pipe": (0.55, 0.42, 0.72),
    "support": (0.45, 0.45, 0.48), "amhs": (0.20, 0.65, 0.70), "access": (0.55, 0.85, 0.60),
    "mover": (0.80, 0.35, 0.35), "misc": (0.70, 0.60, 0.50),
}
ROLE_COLOR = {
    "committed": (0.92, 0.92, 0.95),  # where the subject stands
    "clear": (0.20, 0.80, 0.30),  # requested target, path proven clear
    "blocked": (0.80, 0.22, 0.22),  # requested target that was refused
    "endpoint": (0.20, 0.66, 0.90),  # endpoint clear but path blocked
    "review": (0.65, 0.35, 0.85),  # requested target, no proof
    "stop": (0.98, 0.60, 0.10),  # the last pose with a proof, where the path was stopped
    "pair_a": (0.07, 0.45, 1.00),
    "pair_b": (1.00, 0.73, 0.06),
    "intersection": (1.00, 0.015, 0.025),
    "other_region": (0.25, 0.012, 0.023),
    "region_edge": (1., 0.46, 0.28),
    "alternative": (0.08, 0.80, 0.60),
    "locator": (0.015, 0.83, 1.00),
    "corners": (0.68, 1.00, 1.00),
    "pick_a": (0.07, 0.45, 1.00),
    "pick_b": (1.00, 0.73, 0.06),
    "outline": CLASS_COLOR["access"],
}
GHOST_LOOKS = ("clear", "blocked", "review", "stop", "endpoint", "pair_a", "pair_b")
# Keep-out volumes (work areas, escape routes) are rules, not things: hidden unless asked for.
VOLUME_CLASS = fab.CLASS_NAMES.index("access")


def _gf(pose: np.ndarray) -> Gf.Matrix4d:
    return Gf.Matrix4d(pose.T.tolist())


def _placement_data(model, ids, poses):
    """Instancer translations, their rounding errors and world boxes at the supplied poses."""
    xyz = poses[:, :3, 3]
    positions = np.ascontiguousarray(xyz, dtype=np.float32)
    errors = np.linalg.norm(positions.astype(float) - xyz, axis=1)
    # Same box construction as FabModel.world_box, using the editor's poses.
    lo = np.array([model.mesh_lo[model.mesh[i]] for i in ids])
    hi = np.array([model.mesh_hi[model.mesh[i]] for i in ids])
    rotation = poses[:, :3, :3]
    center = xyz + np.einsum("nij,nj->ni", rotation, .5 * (lo + hi))
    radius = np.einsum("nij,nj->ni", np.abs(rotation), .5 * (hi - lo))
    return positions, errors, center - radius, center + radius


class PlantView:
    """The USD side: prototypes, the instancer and the few individually drawn objects."""

    def __init__(self, stage):
        self.stage = stage
        self.model = None
        self._instancer = None
        self._subject = set()  # ids drawn individually instead of by the instancer
        self._anchor = None
        self._volume_ids = set()
        self._pair = set()  # the same, for the highlighted pair
        self._pair_key = None
        self._locator = None  # focused id and the visibility settings to restore
        self._ghost = GhostLayer(stage)
        self.reveal = None
        self._draft = {}  # ordered measurement picks before a pair report
        self._foreground_ids = frozenset()
        self._visible_copies = set()
        self._alternative = {}  # id -> low z at its alternative pose
        self._only = False  # intersection without context
        self._cut = None  # hide everything whose lowest point is at or above this height
        self._editing_subject = False
        self._volumes = False
        self._hidden = set()  # ids the instancer does not draw at the moment
        self._isolated = False  # draw only the foreground (edit group, locator, or pair)
        self._low_z = None
        self._ops = {}  # (group, id) -> transform op of an individually drawn prim
        self._looks = {}
        self.display_error_mm = 0.0  # worst displacement of a drawn point of the static plant
        self.prototypes = 0

    # -- building
    def load(self, scenario) -> None:
        """Throw the old stage content away and draw the scenario from scratch."""
        stage, m = self.stage, scenario.model
        self._ghost.clear()
        self._draft.clear()
        self._locator = self._cut = None
        self._editing_subject = False
        if stage.GetPrimAtPath("/World"):
            stage.RemovePrim("/World")
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(stage, "/World")
        self.reveal = None
        self.model, self._ops = m, {}
        self._looks.clear()
        self._materials = {name: self._material(name, rgb) for name, rgb in {**CLASS_COLOR, **ROLE_COLOR}.items()}

        self._instancer = UsdGeom.PointInstancer.Define(stage, "/World/Plant")
        n = len(m)
        # The model retains the input placements. Only the standalone column
        # has no editor, so it can use those placements directly.
        editor = scenario.editor
        poses = (np.stack([editor.transform(i) for i in range(n)])
                 if editor is not None else np.stack(m.xf))
        rotation = poses[:, :3, :3]
        self._volume_ids = {i for i, c in enumerate(m.cls) if c == VOLUME_CLASS}
        turned = (rotation != np.eye(3)).any(axis=(1, 2))
        # The same mesh can stand for a column, a machine and an invisible
        # work area. Reuse only when the material and orientation also agree.
        # USD paths use internal numbers, never untrusted asset names.
        prototype = {}
        targets = []
        proto_index = np.empty(n, dtype=np.int32)
        rounding = 0.0  # worst vertex displacement from storing vertices in single precision
        for i in range(n):
            key = (m.mesh[i], m.cls[i], rotation[i].tobytes() if turned[i] else None)
            if key not in prototype:
                prototype[key] = len(prototype)
                mesh, off = self._mesh(f"/World/Plant/Assets/A{len(prototype) - 1}", m.mesh_names[m.mesh[i]],
                                       fab.CLASS_NAMES[m.cls[i]], rotation[i] if turned[i] else None)
                rounding = max(rounding, off)
                targets.append(mesh.GetPath())
            proto_index[i] = prototype[key]
        self._rotations = rotation.copy()
        self._committed = poses  # keep double poses for individually highlighted instances
        self._positions, self._errors, self._box_lo, self._box_hi = _placement_data(m, range(n), poses)
        self._low_z = self._box_lo[:, 2]
        self._instancer.GetPrototypesRel().SetTargets(targets)
        self._instancer.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(proto_index))
        self._instancer.CreateIdsAttr(Vt.Int64Array.FromNumpy(np.arange(n, dtype=np.int64)))
        self._instancer.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(self._positions))
        # Kit 6.2 Fabric can try to read a missing orientation or scale array
        # as an invalid data source. Identity factors keep the baked rotation.
        self._instancer.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(1)] * n))
        self._instancer.CreateScalesAttr(Vt.Vec3fArray([Gf.Vec3f(1)] * n))
        self.prototypes = len(prototype)
        self._vertex_error = rounding
        self.display_error_mm = float(self._errors.max() + rounding) * 1000.0
        self.reselect(scenario)

    def reselect(self, scenario) -> None:
        """Replace just the edit overlays, preserving the committed plant and its prototypes."""
        if scenario.model is not self.model:
            self.load(scenario)
            return
        keep_mode = self._editing_subject and bool(scenario.subject) and not self._pair
        if not keep_mode:
            self._ghost.clear()
        self._set_draft({})
        self._reset_selection()
        self._remove_group("alternative")
        self._alternative.clear()
        if not keep_mode:
            self._isolated = False
        editor = scenario.editor
        self._anchor = scenario.anchor
        self._subject = {i for root in scenario.subject for i in editor.assembly_members(root)}
        poses = {i: editor.transform(i) for i in self._subject}
        for group, look in (("committed", "committed"), ("target", "clear"), ("stop", "stop")):
            self._remove_group(group)
            UsdGeom.Xform.Define(self.stage, f"/World/{group}")
            for i, pose in poses.items():
                self._single(group, i, look, pose)
            self.set_look(group, look if group == "committed" else None)
        self._apply_visibility()

    def refresh_placements(self, scenario, ids) -> None:
        """Mirror all members of an accepted edit. Never called for drag previews."""
        if scenario.model is not self.model:
            self.load(scenario)
            return
        ids = list(ids)
        if not ids:
            return
        poses = np.stack([scenario.editor.transform(i) for i in ids])
        # A rigid translation of an already rotated member can round its
        # rotation by a few ulps. Keep the baked prototype in that case.
        # Always compare against the *baked* matrix, never the last update.
        delta = poses[:, :3, :3] - self._rotations[ids]
        if np.max(np.abs(delta)) > 1e-12:
            # Baking a changed rotation requires new prototypes. Retain the
            # same-plant edit view while discarding obsolete preview poses.
            editing, mode, opacity = self._edit_active(), self.background_mode, self._ghost.opacity
            cut = self._cut
            self.load(scenario)
            self.cut_above(cut)
            if editing:
                self.editing_subject(True)
                self.set_background(mode, .08 if opacity is None else opacity)
            return
        pos, errors, lo, hi = _placement_data(self.model, ids, poses)
        if np.any(delta):
            # ||delta @ v|| <= ||delta||_F * ||v||. Include this extra
            # displacement in the static display bound, even on large meshes.
            extent = np.array([self.model.meshes[self.model.mesh[i]].max_abs for i in ids])
            errors += np.linalg.norm(delta, axis=(1, 2)) * np.sqrt(3.) * extent
        self._positions[ids], self._errors[ids] = pos, errors
        self._reset_locator()
        self._committed[ids] = poses
        self._box_lo[ids], self._box_hi[ids] = lo, hi
        self.display_error_mm = float(self._errors.max() + self._vertex_error) * 1000.0
        # USD authors the positions array as one attribute. Only the ids above
        # require new transforms and bounds, even for a multi-assembly edit.
        self._instancer.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(self._positions))
        self.set_poses("committed", {i: pose for i, pose in zip(ids, poses) if i in self._subject})
        self.set_poses("draft", {i: pose for i, pose in zip(ids, poses) if i in self._draft})
        self._apply_visibility()

    def _material(self, name: str, rgb) -> UsdShade.Material:
        material = UsdShade.Material.Define(self.stage, f"/World/Looks/{name}")
        shader = UsdShade.Shader.Define(self.stage, f"/World/Looks/{name}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
        if name in ("pick_a", "pick_b", "pair_a", "pair_b"):
            # Faces almost parallel to a gap view receive little direct light.
            intensity = .075 if name.startswith("pick") else .027
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb) * intensity)
        if name in GHOST_LOOKS:
            # Copies of the subject overlap each other, and one object of a pair can be inside
            # the other; see-through keeps all of them readable.
            opacity = 0.18 if name == "pair_a" else 0.30 if name == "pair_b" else 0.55
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
        elif name == "intersection":
            # Bring out the overlap even inside the surrounding ghost meshes.
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.35, 0.005, 0.005))
        elif name == "other_region":
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.055, .001, .002))
        elif name in ("locator", "corners", "region_edge"):
            intensity = .32 if name == "locator" else 1.
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb) * intensity)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material

    def _mesh(self, path: str, asset: str, look: str, rotation=None):
        """Define one mesh; returns it and the worst rounding of its vertices, in metres."""
        vertices, triangles = self.model.geometry[asset]
        if rotation is not None:
            vertices = vertices @ rotation.T
        return self._triangles(path, vertices, triangles, look)

    def _triangles(self, path, vertices, triangles, look):
        stored = vertices.astype(np.float32)
        mesh = UsdGeom.Mesh.Define(self.stage, path)
        mesh.CreateSubdivisionSchemeAttr("none")  # the triangles as they are, no smoothing
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(stored))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles.astype(np.int32).ravel()))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, dtype=np.int32)))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self._materials[look])
        return mesh, float(np.linalg.norm(stored.astype(float) - vertices, axis=1).max())

    def _single(self, group: str, i: int, look: str, pose) -> None:
        m = self.model
        mesh, _ = self._mesh(f"/World/{group}/o{i}", m.mesh_names[m.mesh[i]], look)
        self._ops[group, i] = mesh.AddTransformOp(UsdGeom.XformOp.PrecisionDouble)
        self._ops[group, i].Set(_gf(pose))

    # -- updating
    def set_poses(self, group: str, poses: dict) -> None:
        for i, pose in poses.items():
            self._ops[group, i].Set(_gf(pose))

    def set_look(self, group: str, look: str | None) -> None:
        """Colour of one of the subject's copies ('target' or 'stop'), or None to hide it."""
        if group in self._looks and self._looks[group] == look:
            return
        root = self.stage.GetPrimAtPath(f"/World/{group}")
        if not root:
            return
        UsdGeom.Imageable(root).CreateVisibilityAttr().Set("invisible" if look is None else "inherited")
        if look is not None:
            for prim in root.GetChildren():
                UsdShade.MaterialBindingAPI(prim).Bind(self._materials[look])
        self._looks[group] = look

    def _remove_group(self, group):
        path = f"/World/{group}"
        self._looks.pop(group, None)
        self._ops = {k: v for k, v in self._ops.items() if k[0] != group}
        if self.stage.GetPrimAtPath(path):
            self.stage.RemovePrim(path)

    def _reset_selection(self, pair_key=None):
        self._reset_locator()
        if pair_key is None or pair_key != self._pair_key:
            self.reveal = None
        self._pair_key = pair_key
        self._remove_group("Inspection")
        self._remove_group("pair")
        self._pair.clear()
        self._only = False

    def clear_inspection(self):
        """Remove the selected geometry. Keep the caller's isolation and floor settings."""
        self._reset_selection()
        self._apply_visibility()

    def highlight(self, poses: dict | None = None) -> None:
        """Highlight an ordered pair without displaying an intersection."""
        if not poses:
            self.clear_inspection()
            return
        a, b = poses
        self.inspection(poses, dict(a=a, b=b), show=False)

    def inspection(self, poses, row, *, only=False, show=True, region=0):
        """Draw A and B using report order. Only an actual solved mesh can be red."""
        try:
            a, b = row["a"], row["b"]
            # Repainting an overlap replaces its prims but keeps the user's
            # reveal. A different measurement or a changed pose invalidates it.
            key = (row_key(row), *(np.asarray(poses[i], dtype=np.float64).tobytes() for i in (a, b)))
            self._reset_selection(key)
            self._pair = {a, b}
            data = row.get("intersection_mesh")
            surfaces = None
            if show and data and row.get("complete") and (row.get("overlap_m3") or 0.) > 0:
                self._intersection(data, row.get("regions", []), region)
                self._only = bool(only)
                surfaces = row.get("pair_surfaces")
            if not self._only:
                UsdGeom.Xform.Define(self.stage, "/World/pair")
                # Keep both surfaces solid when there is no volume inside them.
                prefix = "pick_" if row.get("surface_gap_m") and not data else "pair_"
                for i, side in ((a, "a"), (b, "b")):
                    if surfaces is None:
                        self._single("pair", i, prefix + side, poses[i])
                    else:
                        # A wholly contained input can have no exposed faces.
                        # Keep its transform for the work area outline.
                        path = f"/World/pair/o{i}"
                        part = surfaces[side]
                        if part is None:
                            prim = UsdGeom.Xform.Define(self.stage, path)
                        else:
                            prim, _ = self._triangles(path, np.asarray(part["vertices_m"]),
                                                      np.asarray(part["triangles"]), prefix + side)
                        op = prim.AddTransformOp(UsdGeom.XformOp.PrecisionDouble)
                        op.Set(_gf(poses[i]))
                        self._ops["pair", i] = op
                    if self.model.cls[i] == VOLUME_CLASS:
                        self._outline(i)
        except Exception:
            self.clear_inspection()
            raise
        self._apply_visibility()

    def _intersection(self, data, regions, region):
        world = np.asarray(data["vertices_m"], dtype=np.float64)
        faces = np.asarray(data["triangles"])
        if (world.ndim != 2 or world.shape[1] != 3 or not len(world) or not np.isfinite(world).all()
                or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
                or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(world)):
            raise ValueError("Invalid intersection mesh")
        # FP32 USD points lose detail far from the origin. Rebase the world
        # vertices locally, restoring the offset once with a double transform.
        origin = (world.min(0) + world.max(0)) / 2
        UsdGeom.Xform.Define(self.stage, "/World/Inspection")
        mesh, _ = self._triangles("/World/Inspection/Intersection", world - origin, faces, "intersection")
        mesh.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, origin)))
        if not regions or not all(r.get("mesh") for r in regions):
            return
        if not 0 <= region < len(regions):
            raise ValueError("Invalid region index")
        # solids._drawing concatenates the very same sorted shell meshes.
        # Bind once per face, with no second copy of the overlap at this depth.
        counts = [len(r["mesh"]["triangles"]) for r in regions]
        if sum(counts) != len(faces) or any(r["region_id"] != i for i, r in enumerate(regions)):
            raise ValueError("Inconsistent region partition")
        if len(regions) > 1:
            start = sum(counts[:region])
            end = start + counts[region]
            indices = np.arange(len(faces), dtype=np.int32)
            binding = UsdShade.MaterialBindingAPI(mesh.GetPrim())
            for name, which, look in (("Active", indices[start:end], "intersection"),
                                      ("Others", np.r_[indices[:start], indices[end:]], "other_region")):
                subset = binding.CreateMaterialBindSubset(name, Vt.IntArray.FromNumpy(which))
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(self._materials[look])
            binding.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)
        current = regions[region]["mesh"]
        xyz = np.asarray(current["vertices_m"]) - origin
        if not self._creases("/World/Inspection/Intersection/Outline", xyz,
                             np.asarray(current["triangles"]), "region_edge"):
            # Smooth solids have no crease to outline. Mark their true bounds
            # with the same short corner ticks used by object selection.
            self._corners("/World/Inspection/Intersection/Corners", .5 * (xyz.min(0) + xyz.max(0)),
                          .5 * np.ptp(xyz, axis=0), "region_edge")

    def _outline(self, i):
        """Mark a keep-out zone with its actual crease edges, without face diagonals."""
        v, t = self.model.meshes[self.model.mesh[i]].geometry()
        self._creases(f"/World/pair/o{i}/Outline", v, t, "outline")

    def _creases(self, path, v, t, look):
        # The outline is an optional visual cue. Never build an unbounded
        # second triangle mesh for a dense imported volume.
        if len(t) > 4096:
            return False
        xyz = v[t]
        normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
        edges = np.stack([t, np.roll(t, -1, axis=1)], axis=-1).reshape(-1, 2)
        edges.sort(axis=1)
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        edges = edges[order]
        first = np.r_[0, 1 + np.flatnonzero(np.any(edges[1:] != edges[:-1], axis=1))]
        last = np.r_[first[1:], len(edges)] - 1
        cosine = np.sum(normals[order[first] // 3] * normals[order[last] // 3], axis=1)
        cutoff = .96 if look == "region_edge" else .999
        lines = edges[first[(last - first != 1) | (cosine < cutoff)]]
        lines = lines[np.any(v[lines[:, 0]] != v[lines[:, 1]], axis=1)]
        if not 0 < len(lines) <= 1024:
            return False
        # A single display mesh avoids Kit's unsupported ribbon curve
        # fallback. Its edge thickness is purely a drawing convention.
        extent = np.ptp(v, axis=0)
        radius = min(extent.max() * .0018 if look == "region_edge" else .0075, extent.min() * .01)
        verts, faces = shapes.merge(shapes.cylinder_between(v[a], v[b], radius, seg=6)
                                    for a, b in lines)
        self._triangles(path, verts, faces, look)
        return True

    def alternative(self, poses_or_None):
        """Substitute the moved instances without editing their original prototypes."""
        self._remove_group("alternative")
        self._alternative.clear()
        if poses_or_None:
            UsdGeom.Xform.Define(self.stage, "/World/alternative")
            for i, pose in poses_or_None.items():
                self._single("alternative", i, "alternative", pose)
                v, _ = self.model.geometry[self.model.mesh_names[self.model.mesh[i]]]
                self._alternative[i] = float((v @ pose[2, :3]).min() + pose[2, 3])
        self._apply_visibility()

    def isolate(self, on: bool) -> None:
        """Draw only the highlighted pair, so that it can be seen whatever stands around it."""
        self.reveal = None
        self._ghost.clear()
        self._isolated = on
        self._apply_visibility()

    @property
    def background_mode(self):
        if self._isolated:
            return "isolate"
        return "ghost" if self._ghost.layer is not None else "context"

    @property
    def foreground_ids(self):
        return self._foreground_ids

    def _set_draft(self, selected):
        if selected == self._draft:
            return
        self._remove_group("draft")
        self._draft = selected
        if selected:
            UsdGeom.Xform.Define(self.stage, "/World/draft")
            for i, side in selected.items():
                self._single("draft", i, "pick_" + side, self._committed[i])

    def set_background(self, mode, opacity=.08, picks=()):
        """Change only the surroundings. Keep the foreground geometry, poses and materials."""
        if mode not in ("context", "isolate", "ghost"):
            raise ValueError("Unknown background mode")
        opacity = float(opacity)
        if not 0. <= opacity <= 1.:
            raise ValueError("Background opacity must be between 0 and 1")
        if self._instancer is None:
            return
        selected = draft_picks(picks, len(self.model))
        if self._editing_subject and not (self._subject or self._pair or self._locator or selected):
            # A plant with no editable objects must not become an empty viewport.
            mode = "context"
        # Overlap only temporarily isolates the mesh without leaving the pair.
        if mode != "ghost" and not (self._only and mode == "isolate"):
            self.reveal = None
        if (selected == self._draft and mode == self.background_mode
                and (mode != "ghost" or self._ghost.opacity == opacity)
                and not (mode == "isolate" and self._ghost.layer is not None)):
            return
        try:
            self._set_draft(selected)
            if mode != "ghost":
                self._ghost.clear()
            self._isolated = mode == "isolate"
            self._apply_visibility(ghost=opacity if mode == "ghost" else None)
        except Exception:
            self.clear_background()
            raise

    def clear_background(self):
        """Remove this view's shader opinions and draft highlights, including at shutdown."""
        self.reveal = None
        self._ghost.clear()
        self._set_draft({})
        self._isolated = False
        if self._instancer:
            self._apply_visibility()

    def cut_above(self, z: float | None) -> None:
        """Stop drawing whatever lies entirely above ``z`` so that a storey can be seen from above."""
        self._cut = z
        self._apply_visibility()

    @property
    def cut_height(self):
        return self._cut

    def _reset_locator(self):
        if self._locator is not None:
            _, self._cut, self._isolated = self._locator
            self._locator = None
            self._remove_group("locator")

    def clear_locator(self):
        """Restore the user's cut and isolation after a temporary search view."""
        if self._locator is not None:
            self._reset_locator()
            self._apply_visibility()

    def body_center(self, i):
        return tuple(.5 * (self._box_lo[i] + self._box_hi[i]))

    def editing_subject(self, enabled):
        if enabled != self._editing_subject:
            self.reveal = None
            self._editing_subject = enabled
            self._apply_visibility()

    def _edit_active(self):
        # A measured pair or a temporary search view takes over the foreground.
        return self._editing_subject and self._locator is None and not self._pair and not self._draft

    def _subject_visible(self, i):
        editing = self._edit_active()
        # A linked work area can itself be a root in the controller's move
        # group. Only an explicitly selected area may override the display filter.
        if not self._volumes and i in self._volume_ids and not (editing and i == self._anchor):
            return False
        return editing or self._cut is None or self._low_z[i] < self._cut

    def visible_body(self, i, *, include_background=True):
        """Constant-time pick and marker visibility for a local object ID."""
        if self._only:
            return False
        if i in self._foreground_ids:
            # Comparison can hide the committed copy. Never allow a ray against
            # committed geometry to select a phantom at the old location.
            return not self._edit_active() or self._looks.get("committed") is not None
        if self._isolated or self._ghost.opacity == 0. or (
                not include_background and self._ghost.layer is not None):
            return False
        return 0 <= i < len(self.model) and (i not in self._hidden or i in self._visible_copies)

    def locate(self, i, *, aspect, fov_ratio):
        """Emphasize one committed object without changing the editor or a measurement."""
        if not 0 <= i < len(self.model):
            raise ValueError("Unknown object")
        self._reset_selection()
        hidden = () if self._volumes else self._volume_ids
        eye, target, mode, cut = locate_view(
            self._box_lo, self._box_hi, i, aspect=aspect, fov_ratio=fov_ratio,
            cut=self._cut, hidden=hidden)
        self._locator = i, self._cut, self._isolated
        try:
            self._cut, self._isolated = cut, mode == "isolated"
            UsdGeom.Xform.Define(self.stage, "/World/locator")
            self._single("locator", i, "locator", self._committed[i])
            half = .5 * (self._box_hi[i] - self._box_lo[i])
            self._corners("/World/locator/Corners", target, half, "corners")
            self._apply_visibility()
        except Exception:
            self.clear_locator()
            raise
        return eye, target, mode

    def _corners(self, path, center, half, look):
        """Mark the bounds with short ticks. Keep their cost independent of mesh density."""
        size = float(half.max()) if look == "region_edge" else max(float(half.max()), .001)
        half = half + .045 * size
        ticks = []
        for vertex in np.ndindex(2, 2, 2):
            signs = 2 * np.array(vertex) - 1
            start = signs * half
            for step in np.diag(signs * np.minimum(.22 * size, .6 * half)):
                ticks.append(shapes.cylinder_between(start, start - step, .006 * size, seg=6))
        mesh, _ = self._triangles(path, *shapes.merge(ticks), look)
        mesh.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, center)))

    def frame(self, ids=None, *, poses=None, direction=None, aspect=1., fov_ratio=1.,
              offset=None, avoid_blockers=False):
        """Return a world eye and target for the plant, one body, or a set of IDs.

        Bounds come from the committed poses or the queried pair at its preview
        poses. fov_ratio is the default horizontal aperture / focal length.
        offset is a temporary translation in metres, e.g. an active XYZ drag.
        This reads no vertex or placement back from the lower-precision USD stage.
        """
        if ids is None and poses is not None:
            ids = list(poses)
        if ids is None:
            low, high = self._box_lo, self._box_hi
        else:
            ids = [int(ids)] if isinstance(ids, (int, np.integer)) else list(ids)
            if poses is None:
                low, high = self._box_lo[ids], self._box_hi[ids]
            else:
                transforms = np.stack([poses[i] for i in ids])
                _, _, low, high = _placement_data(self.model, ids, transforms)
        lo, hi = low.min(axis=0), high.max(axis=0)
        target = .5 * (lo + hi)
        if offset is not None:
            target += np.asarray(offset, dtype=float)
        # Fit a sphere inside both planes of the narrower field of view.
        # A selected object also needs room for the XYZ arrows and their labels.
        radius = .5 * np.linalg.norm(hi - lo)
        if avoid_blockers:
            radius = max(radius, float((hi - lo).max()))
        distance = fit_distance(radius, aspect, fov_ratio)
        if direction is None:
            direction = (1.2, -1.8, 1.35)
        ray = np.array(direction, dtype=float)
        if not ray[:2].any():  # avoid singular look-at with Z-up
            ray[1] = -.01
        ray *= distance / np.linalg.norm(ray)
        eye = target + ray
        if avoid_blockers:
            # Try several azimuths only when explicitly framing an edit.
            # Do not ray-test the whole plant on every mouse movement.
            best = self.blockers(eye, target)
            for angle in (90, -90, 180, 45, -45, 135, -135):
                if best == 0:
                    break
                c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
                x, y, z = ray
                candidate = target + np.array([c*x - s*y, s*x + c*y, z])
                count = self.blockers(candidate, target)
                if count < best:
                    eye, best = candidate, count
        return eye, target

    def blockers(self, eye, target) -> int:
        """How many drawn objects stand between two points.

        Judged on world boxes, so it can only count too many.  Used to choose a camera
        position that is not inside a wall or behind a column.
        """
        eye, target = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
        step = target - eye
        step[step == 0.0] = 1e-12
        a, b = (self._box_lo - eye) / step, (self._box_hi - eye) / step
        enter, leave = np.minimum(a, b).max(axis=1), np.maximum(a, b).min(axis=1)
        hit = (enter <= leave) & (leave >= 0.0) & (enter <= 1.0)
        hit[list(self._hidden)] = False
        return int(hit.sum())

    def show_volumes(self, on: bool) -> None:
        self._volumes = on
        self._apply_visibility()

    def reveal_pair(self, eye, poses):
        """Temporarily hide background above or in front of the measured pair."""
        if self._pair and self.background_mode == "ghost":
            _, _, low, high = _placement_data(self.model, list(poses), np.stack(list(poses.values())))
            self._toggle_reveal(eye, low, high)

    def reveal_edit(self, eye, poses=None):
        """Reveal the assembly at its committed and optional preview locations.

        Sample the two group bounds only on request. Drag frames never rescan
        the plant or change the active cut and work-area settings.
        """
        if not self._edit_active() or self.background_mode != "ghost" or not self._foreground_ids:
            return
        ids = list(self._foreground_ids)
        low = [self._box_lo[ids].min(axis=0)]
        high = [self._box_hi[ids].max(axis=0)]
        if poses:
            _, _, lo, hi = _placement_data(self.model, ids, np.stack([poses[i] for i in ids]))
            low.append(lo.min(axis=0))
            high.append(hi.max(axis=0))
        self._toggle_reveal(eye, np.stack(low), np.stack(high))

    def _toggle_reveal(self, eye, low, high):
        """Conservative boxes can hide extra neighbours. Keep the user's cut intact."""
        if self.reveal is not None:
            self.reveal = None
        else:
            from picking import segment_candidates
            eye = np.asarray(eye)
            top = float(high[:, 2].max())
            hide = set(np.flatnonzero(self._low_z >= top).tolist())
            for lo, hi in zip(low, high):
                for fraction in ((.5, .5, .5), (.5, .5, .1), (.5, .5, .9),
                                 (.1, .1, .5), (.9, .9, .5), (.1, .9, .5), (.9, .1, .5)):
                    pt = lo + (hi - lo) * fraction
                    hide.update(segment_candidates(eye, pt-eye, self._box_lo, self._box_hi, 1.).tolist())
            hide.difference_update(self._foreground_ids)
            self.reveal = top, hide
        self._apply_visibility()

    def _apply_visibility(self, *, ghost=None) -> None:
        editing = self._edit_active()
        opacity = self._ghost.opacity if ghost is None else ghost
        if opacity is not None:
            # A previous edit's committed copies rejoin the background when
            # locating a different object or investigating a reported pair.
            # Preview, stop, manipulator and evidence materials are independent.
            extra = ("alternative",) if editing else ("committed", "alternative")
            self._ghost.set(opacity, (*CLASS_COLOR, *extra))
        off = self._subject | self._pair | set(self._alternative)
        located = self._locator[0] if self._locator is not None else None
        foreground = set(self._pair)
        if located is not None:
            foreground.add(located)
        if editing:
            foreground.update(i for i in self._subject if i not in self._alternative and self._subject_visible(i))
        elif not self._pair:
            foreground.update(i for i in self._draft if self._subject_visible(i))
        self._foreground_ids = frozenset() if self._only else frozenset(foreground)
        off.update(foreground)
        if self.reveal is not None:
            off.update(self.reveal[1])
        if self._cut is not None:
            off.update(np.flatnonzero(self._low_z >= self._cut).tolist())
        if not self._volumes:
            off.update(self._volume_ids)
        if off != self._hidden or not self._instancer.GetInvisibleIdsAttr().HasAuthoredValueOpinion():
            self._hidden = off
            self._instancer.CreateInvisibleIdsAttr(Vt.Int64Array(sorted(off)))
        hide_background = self._isolated or self._only or self._ghost.opacity == 0.
        rest = "invisible" if hide_background else "inherited"
        self._instancer.CreateVisibilityAttr().Set(rest)
        # Keep the target/stop root look intact while hiding its children, so
        # restoring context never makes an unrequested ghost visible.
        self._visible_copies.clear()
        for (group, i), op in self._ops.items():
            if group in ("pair", "locator"):
                continue
            hide = hide_background or i in foreground or (self.reveal is not None and i in self.reveal[1])
            if group == "draft":
                hide = bool(self._pair) or i == located or i not in foreground
            elif group == "alternative":
                hide |= self._cut is not None and self._alternative[i] >= self._cut
                hide |= i in self._volume_ids and not self._volumes
            elif editing:
                # Only the parent look controls whether a preview or stop was
                # requested. Keep all three edit copies through Isolate and 0%.
                hide = i not in foreground
            else:
                hide |= (group in ("target", "stop") or i in self._alternative
                         or not self._subject_visible(i))
            if not hide and group in ("alternative", "committed"):
                self._visible_copies.add(i)
            prim = op.GetAttr().GetPrim()
            UsdGeom.Imageable(prim).CreateVisibilityAttr().Set("invisible" if hide else "inherited")


class Overlay:
    """What is drawn over the viewport: the measured gap, and the rail the subject is dragged along.

    Measure's picker has a separate gesture layer. The rail is a straight line
    along the slider's axis. A drag reports how far the mouse moved
    along that line, in metres, computed from the mouse ray and the rail's own
    double-precision end points.  No pose is read from the stage, and the caller turns
    the distance into the same "offset in millimetres" the slider sends.
    """

    RAIL = (0.25, 0.80, 1.00)

    def __init__(self, viewport_window):
        self._window = viewport_window
        with viewport_window.get_frame("fabclash.overlay"):
            self._view = sc.SceneView()
            with self._view.scene:
                self._picks = sc.Transform()
                self._last_picks = ()
                self._root = sc.Transform()  # the measured gap; rebuilt with every reply
                self._rail = sc.Transform()  # the rail; built once per scenario
        viewport_window.viewport_api.add_scene_view(self._view)
        self._origin = self._axis = self._handle = self._label = None
        self._grab = 0.0
        self._rail_id = None
        self.dragging = False

    # -- the drag rail
    def rail(self, origin, axis, length: float, on_drag, on_release=None) -> None:
        """Draw a rail from ``origin`` along ``axis`` (unit vector), ``length`` metres long.

        ``on_drag(None)`` is called when the mouse takes hold of the rail and
        ``on_drag(metres)`` on every mouse move, with the signed distance along the
        axis since it took hold. The final coordinate is processed before
        on_release(). Gestures from an earlier rail must never reach that callback.
        """
        self.remove_rail()
        rail_id = self._rail_id = object()
        self._rail.visible = True
        self._origin, self._axis = np.asarray(origin, dtype=float), np.asarray(axis, dtype=float)
        colour = ui.color(*self.RAIL)
        start, end = self._origin, self._origin + self._axis * length

        def along(shape):
            # The point of the rail closest to the mouse ray, as a distance from its start.
            payload = shape.gesture_payload
            if payload is None or payload.item_closest_point is None:
                return None
            point = np.array(list(payload.item_closest_point)[:3], dtype=float)
            if point.shape != (3,) or not np.isfinite(point).all():
                return None
            return float((point - self._origin) @ self._axis)

        def began(shape):
            if rail_id is not self._rail_id or not self._rail.visible:
                return
            position = along(shape)
            if position is None:
                return
            self._grab, self.dragging = position, True
            on_drag(None)

        def changed(shape):
            if rail_id is self._rail_id and self.dragging:
                position = along(shape)
                if position is not None:
                    on_drag(position - self._grab)

        def ended(shape):
            if rail_id is not self._rail_id or not self.dragging:
                return
            changed(shape)
            if rail_id is not self._rail_id or not self.dragging:
                return
            self.dragging = False
            if on_release is not None:
                on_release()

        with self._rail:
            sc.Line(start.tolist(), end.tolist(), color=colour, thickness=4, intersection_thickness=24,
                    gesture=sc.DragGesture(on_began_fn=began, on_changed_fn=changed, on_ended_fn=ended))
            sc.Points([start.tolist(), end.tolist()], colors=[colour, colour], sizes=[8, 8])
            self._handle = sc.Transform(transform=sc.Matrix44.get_translation_matrix(*start.tolist()))
            with self._handle:
                sc.Points([[0, 0, 0]], colors=[ui.color(1.0, 1.0, 1.0)], sizes=[20])
                sc.Points([[0, 0, 0]], colors=[colour], sizes=[14])
                with sc.Transform(look_at=sc.Transform.LookAt.CAMERA, scale_to=sc.Space.SCREEN):
                    with sc.Transform(transform=sc.Matrix44.get_translation_matrix(0, 30, 0)):
                        self._label = sc.Label("", color=colour, size=20, alignment=ui.Alignment.CENTER)

    def handle(self, distance: float, text: str) -> None:
        """Move the rail's handle to ``distance`` metres from the start of the rail."""
        if self._handle is not None:
            at = self._origin + self._axis * distance
            self._handle.transform = sc.Matrix44.get_translation_matrix(*at.tolist())
            self._label.text = text

    def handle_position(self, distance: float) -> np.ndarray:
        """World position of a point on the rail (for tests that aim the mouse at it)."""
        return self._origin + self._axis * distance

    def cancel_drag(self) -> None:
        self.dragging = False

    def rail_visible(self, visible: bool) -> None:
        if not visible:
            self.cancel_drag()
        self._rail.visible = bool(visible)

    def remove_rail(self) -> None:
        self.cancel_drag()
        self._rail_id = None
        self._rail.clear()
        self._handle = self._label = None

    # -- the measured gap

    def clear(self) -> None:
        self._root.clear()

    @staticmethod
    def _callout(text, colour, dark):
        """Centre the caption above its witness. Outline it against bright meshes."""
        # Keep long gap labels narrow in a portrait or docked viewport.
        lines = text.replace("   SHORT ", "\nSHORT ").replace(", required ", "\nRequired ").splitlines()
        for width, ink in ((5, dark), (2, colour)):
            sc.Line([0, 0, 0], [0, 28, 0], color=ink, thickness=width)
        for i, line in enumerate(reversed(lines)):
            y = 50 + 36 * i
            for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (0, 0)):
                with sc.Transform(transform=sc.Matrix44.get_translation_matrix(dx, y + dy, 0)):
                    sc.Label(line, color=dark if dx or dy else colour, size=19, alignment=ui.Alignment.CENTER)

    def picks(self, marks):
        """Indicate the two chosen objects independently of solved evidence."""
        if tuple(marks) == self._last_picks:
            return
        self._picks.clear()
        self._last_picks = tuple(marks)
        dark = ui.color(.01, .02, .04)
        with self._picks:
            for side, i, name, point in marks:
                text = f"{side.upper()}  #{i}  {name}" if name else side.upper()
                colour = ui.color(.35, .82, 1.) if side == "a" else ui.color(1., .82, .3)
                with sc.Transform(transform=sc.Matrix44.get_translation_matrix(*map(float, point))):
                    with sc.Transform(look_at=sc.Transform.LookAt.CAMERA, scale_to=sc.Space.SCREEN):
                        # Stagger the labels even for two concentric bodies.
                        y = -33 if side == "a" else -59
                        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)):
                            offset = sc.Matrix44.get_translation_matrix(dx, y + dy, 0)
                            with sc.Transform(transform=offset):
                                sc.Label(text, color=dark if dx or dy else colour,
                                         size=15, alignment=ui.Alignment.CENTER)

    def marker(self, point, text: str) -> None:
        """Place the dot at the reported point and draw a screen-sized leader."""
        self.clear()
        if point is None:
            return
        p = np.asarray(point, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            return
        white = ui.color(1., 1., 1.)
        dark = ui.color(0.02, 0.04, 0.08)
        with self._root:
            with sc.Transform(transform=sc.Matrix44.get_translation_matrix(*p.tolist())):
                with sc.Transform(look_at=sc.Transform.LookAt.CAMERA, scale_to=sc.Space.SCREEN):
                    self._callout(text, white, dark)
                    sc.Points([[0, 0, 0]], colors=[dark], sizes=[15])
                    sc.Points([[0, 0, 0]], colors=[white], sizes=[10])

    def measure(self, point_a, point_b, text: str, rgb=(1.0, 0.85, 0.1), *, endpoints=False, tiny=False) -> None:
        """A line between two world points with a label at its middle."""
        colour = ui.color(*rgb)
        dark = ui.color(0.02, 0.04, 0.08)
        a, b = [float(x) for x in point_a], [float(x) for x in point_b]
        mid = [(x + y) / 2 for x, y in zip(a, b)]
        self._root.clear()
        with self._root:
            sc.Line(a, b, color=dark, thickness=5)
            sc.Line(a, b, color=colour, thickness=3)
            sc.Points([a, b], colors=[dark, dark], sizes=[14, 14])
            inks = [ui.color(.29, .85, 1.), ui.color(1., .80, .24)] if endpoints else [colour, colour]
            sc.Points([a, b], colors=inks, sizes=[10, 10])
            with sc.Transform(transform=sc.Matrix44.get_translation_matrix(*mid)):
                with sc.Transform(look_at=sc.Transform.LookAt.CAMERA, scale_to=sc.Space.SCREEN):
                    self._callout(text, colour, dark)
                    if tiny:
                        # Schematic only. The measurement stays at its actual world coordinates.
                        # The camera can orbit. Only the world markers encode A/B order.
                        white = ui.color(1., 1., 1.)
                        for thickness, ink in ((6, dark), (2, white)):
                            sc.Line([-78, 138, 0], [78, 138, 0], color=ink, thickness=thickness)
                            for x in (-78, 78):
                                sc.Line([x, 128, 0], [x, 148, 0], color=ink, thickness=thickness)
                        for x, y in ((-2, 0), (2, 0), (0, -2), (0, 2), (0, 0)):
                            with sc.Transform(transform=sc.Matrix44.get_translation_matrix(x, 173+y, 0)):
                                sc.Label("Gap diagram / Not to scale", color=dark if x or y else white,
                                         size=16, alignment=ui.Alignment.CENTER)

    def destroy(self) -> None:
        self.remove_rail()
        self._window.viewport_api.remove_scene_view(self._view)
        self._view.destroy()
