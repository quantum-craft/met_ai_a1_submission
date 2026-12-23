"""World-axis translation handles in a Kit viewport, independent of the USD stage."""
import numpy as np
import omni.ui as ui
import omni.ui.scene as sc
from pxr import Gf

from gizmo_math import intersect


class _Pointer(sc.GestureManager):
    """Observe Kit's pointer in normalized device coordinates without modifying events."""

    def __init__(self):
        super().__init__()
        self.ndc = None
        self.modifiers = 0

    def amend_input(self, event):
        self.ndc = event.mouse[0], event.mouse[1]
        self.modifiers = event.modifiers
        return event


_AXES = dict(zip("XYZ", np.eye(3)))
_COLOURS = {"X": (1., .32, .26), "Y": (.37, .95, .44), "Z": (.25, .68, 1.)}
_GOLD = (1., .82, .26)
_DARK = (.025, .055, .09)
_PAD = .32


class Gizmo:
    """A single subject proxy or a selected translation tool.

    The caller supplies world coordinates in metres. begin(axis) authorizes a
    gesture and records the original target. change(delta_m) receives the total
    signed displacement since that grab, never an incremental screen distance.
    finish() requests a final check, never a write to the scene.
    """

    def __init__(self, viewport_window, begin, change, finish, warn, select):
        self._viewport = viewport_window.viewport_api
        self._begin, self._change, self._finish = begin, change, finish
        self._warn, self._select = warn, select
        with viewport_window.get_frame("fabclash.gizmo"):
            self._view = sc.SceneView()
            with self._view.scene:
                self._root = sc.Transform()
        self._viewport.add_scene_view(self._view)
        self._pointer = _Pointer()
        self._generation = self._geometry = self._active = None

    @property
    def dragging(self):
        return self._active is not None

    def cancel_drag(self):
        self._active = None

    def clear(self):
        self.cancel_drag()
        self._generation = self._geometry = None
        self._root.clear()

    def _point(self, axis, anchor, inverse):
        mouse = self._pointer.ndc
        if mouse is None:
            return None
        # Two finite clip depths work for perspective and orthographic views.
        # Hold the inverse fixed to avoid feeding camera motion into the grab.
        x, y = mouse
        eye = np.array(inverse.Transform(Gf.Vec3d(x, y, -1.)))
        other = np.array(inverse.Transform(Gf.Vec3d(x, y, .5)))
        return intersect(axis, anchor, eye, other - eye)

    def _gesture(self, axis):
        generation, token = self._generation, object()
        message = f"{axis} drag is nearly edge-on. Change view or use the arrow keys."

        def began(_shape):
            if self._generation is not generation or self.dragging or self._pointer.modifiers:
                return
            anchor = self._center.copy()
            inverse = self._viewport.ndc_to_world
            grab = self._point(axis, anchor, inverse)
            if grab is None:
                self._warn(message)
                return
            self._active = token
            self._anchor, self._inverse, self._grab = anchor, inverse, grab
            self._last = np.zeros(3)
            if not self._begin(axis):
                self.cancel_drag()

        def changed(_shape):
            if self._active is not token or self._pointer.modifiers:
                return
            point = self._point(axis, self._anchor, self._inverse)
            if point is None:
                self._warn(message)
                return
            delta = point - self._grab
            if not np.array_equal(delta, self._last):
                self._last = delta
                self._change(delta.copy())

        def ended(shape):
            if self._active is token:
                changed(shape)
                if self._active is token:
                    self.cancel_drag()
                    self._finish()

        return sc.DragGesture(mouse_button=0, modifiers=0, manager=self._pointer,
                              on_began_fn=began, on_changed_fn=changed, on_ended_fn=ended)

    def handle_position(self, axis):
        """World position of a shaft, XY pad or subject button for input tests."""
        if axis == "subject":
            offset = self._proxy
        elif axis == "XY":
            offset = self._length * np.array([_PAD, _PAD, 0.])
        else:
            offset = .72 * self._length * _AXES[axis]
        return self._center + offset

    def refresh(self, center, lo, hi, length, locked=None, selected=True):
        """Translate the overlay during a drag without replacing the active gesture."""
        center = np.asarray(center, dtype=float)
        low, high = np.asarray(lo) - center, np.asarray(hi) - center
        if length <= 0 or not np.isfinite([*center, *low, *high, length]).all():
            raise ValueError("invalid gizmo bounds")
        self._center = center.copy()
        self._root.transform = sc.Matrix44.get_translation_matrix(*center.tolist())
        # Matrix translation is sufficient when only the position changed.
        geometry = (tuple(np.round(low, 9)), tuple(np.round(high, 9)), round(length, 9), locked, selected)
        if self._geometry == geometry or (self.dragging and selected and locked == self._geometry[3]):
            return
        self.clear()
        self._geometry, self._generation = geometry, object()
        self._length = length
        self._proxy = np.array([0., 0., .72 * high[2]])
        with self._root:
            if not selected:
                self._subject()
                return
            self._outline(low, high)
            if not locked:
                self._pad()
            for i, axis in enumerate("XYZ"):
                if not locked or axis == locked:
                    self._arrow(axis, i, bool(locked))
            sc.Points([[0., 0., 0.]], colors=[ui.color(*_DARK)], sizes=[12])
            sc.Points([[0., 0., 0.]], colors=[ui.color(1., 1., 1.)], sizes=[7])

    def _subject(self):
        generation = self._generation

        def select(_shape):
            if self._generation is generation and not self._pointer.modifiers:
                self._select()

        at = [self._proxy.tolist()]
        sc.Points(at, colors=[ui.color(*_DARK)], sizes=[20])
        sc.Points(at, colors=[ui.color(.26, .95, 1.)], sizes=[16],
                  gesture=sc.ClickGesture(mouse_button=0, modifiers=0, manager=self._pointer,
                                          on_ended_fn=select))

    @staticmethod
    def _outline(lo, hi):
        for axis in range(3):
            for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
                mask = np.roll([0, a, b], axis)
                start = np.where(mask, hi, lo)
                end = start.copy()
                end[axis] = hi[axis]
                sc.Line(start.tolist(), end.tolist(), color=ui.color(.25, .89, 1., .75), thickness=1.5)

    def _arrow(self, axis, i, locked):
        d = self._length * _AXES[axis]
        tint = _GOLD if locked else _COLOURS[axis]
        a, b = (.07*d).tolist(), d.tolist()
        sc.Line(a, b, color=ui.color(*_DARK), thickness=8)
        sc.Line(a, b, color=ui.color(*tint), thickness=5, intersection_thickness=20,
                gesture=self._gesture(axis))
        # Two crossed fins make the tip visible even when one is edge-on.
        for j in (1, 2):
            wing = np.eye(3)[(i + j) % 3] * (.053*self._length)
            vertices = [b, (.84*d + wing).tolist(), (.84*d - wing).tolist()]
            sc.PolygonMesh(vertices, [ui.color(*tint)]*3, [3], [0, 1, 2])
        with sc.Transform(transform=sc.Matrix44.get_translation_matrix(*(1.13*d).tolist())):
            with sc.Transform(look_at=sc.Transform.LookAt.CAMERA, scale_to=sc.Space.SCREEN):
                sc.Label(axis, color=ui.color(*tint), size=18, alignment=ui.Alignment.CENTER)

    def _pad(self):
        points = [[(_PAD+x)*self._length, (_PAD+y)*self._length, 0.]
                  for x, y in ((-.11, -.11), (.11, -.11), (.11, .11), (-.11, .11))]
        sc.PolygonMesh(points, [ui.color(.96, .67, .13)]*4, [4], [0, 1, 2, 3],
                       gesture=self._gesture("XY"))
        for i, point in enumerate(points):
            sc.Line(points[i-1], point, color=ui.color(*_GOLD), thickness=2)
        with sc.Transform(transform=sc.Matrix44.get_translation_matrix(
                _PAD*self._length, _PAD*self._length, 0.)):
            with sc.Transform(look_at=sc.Transform.LookAt.CAMERA, scale_to=sc.Space.SCREEN):
                sc.Label("XY", color=ui.color(*_DARK), size=14, alignment=ui.Alignment.CENTER)
