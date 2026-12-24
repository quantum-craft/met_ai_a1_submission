"""Temporary background shading for the plant. Does not own the Kit session layer."""
from numbers import Integral


def draft_picks(picks, count):
    """Keep A/B identity when only B exists. Ignore incomplete or invalid ID edits."""
    if isinstance(picks, dict):
        picks = (picks.get("a"), picks.get("b"))
    selected = {}
    for side, i in zip(("a", "b"), picks):
        if isinstance(i, Integral) and not isinstance(i, bool) and 0 <= i < count:
            selected.setdefault(int(i), side)
    return selected


class GhostLayer:
    """One anonymous sublayer for this view. Never write the camera or another tool's layer."""

    def __init__(self, stage):
        self.stage = stage
        self.layer = None
        self.opacity = None
        self._names = ()

    def clear(self):
        if self.layer is not None:
            paths = self.stage.GetSessionLayer().subLayerPaths
            if self.layer.identifier in paths:
                paths.remove(self.layer.identifier)
            self.layer = self.opacity = None
            self._names = ()

    def set(self, opacity, names):
        from pxr import Gf, Sdf

        names = tuple(names)
        if self.layer is not None and self._names == names:
            if opacity != self.opacity:
                with Sdf.ChangeBlock():
                    for name in names:
                        attr = self.layer.GetAttributeAtPath(f"/World/Looks/{name}/Shader.inputs:opacity")
                        attr.default = opacity
                self.opacity = opacity
            return

        # Author detached before inserting. The original material bindings, shader
        # values and the stage's edit target survive removal of this layer.
        layer = Sdf.Layer.CreateAnonymous("fabclash-background.usda")
        for name in names:
            prim = Sdf.CreatePrimInLayer(layer, f"/World/Looks/{name}/Shader")
            color = Sdf.AttributeSpec(prim, "inputs:diffuseColor", Sdf.ValueTypeNames.Color3f)
            color.default = Gf.Vec3f(.55, .69, .79)
            # Keep the outlines of deep rooms visible under the camera light.
            Sdf.AttributeSpec(prim, "inputs:emissiveColor", Sdf.ValueTypeNames.Color3f).default = Gf.Vec3f(.003, .005, .008)
            Sdf.AttributeSpec(prim, "inputs:opacity", Sdf.ValueTypeNames.Float).default = opacity
        self.clear()
        self.stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier)
        self.layer, self.opacity, self._names = layer, opacity, names
