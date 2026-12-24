"""Opt-in viewport clicks. Leave Kit selection, navigation and the USD stage untouched."""

import numpy as np
import omni.ui.scene as sc

from picking import pick_bodies


def _ray(ndc, inverse):
    """Unproject the visible segment with Kit/Gf's row-vector convention."""
    x, y = ndc
    near, far = np.array([[x, y, -1., 1.], [x, y, 1., 1.]]) @ inverse
    if not np.isfinite([near, far]).all() or near[3] <= 0.:
        return None
    start = near[:3] / near[3]
    if far[3] > 0.:
        return start, far[:3] / far[3] - start, 1.
    # A perspective camera may have an infinite far plane.
    return start, far[:3] - far[3] * start, np.inf


class _ClickDrag(sc.DragGesture):
    # Below manipulators and camera controls, above Kit's default marquee (-100).
    priority = -1


class _Click(sc.ClickGesture):
    priority = _ClickDrag.priority


class _Pointer(sc.GestureManager):
    modifiers = 0

    def amend_input(self, event):
        self.modifiers = event.modifiers
        return event

    def should_prevent(self, gesture, preventer):
        return getattr(preventer, "priority", 0) > _ClickDrag.priority


class Picker:
    """Deliver visible local IDs at mouse-up in front-to-back order, or [] on a miss."""

    def __init__(self, app, on_hits):
        self.app = app
        self._on_hits = on_hits
        self._press = self._result = None
        self._pointer = _Pointer()
        # Kit cancels the drag on a stationary click. Track the press with
        # the drag recognizer and accept only a completed click on the same view.
        self._drag = _ClickDrag(mouse_button=0, modifiers=0, manager=self._pointer,
                                on_began_fn=self._began, on_changed_fn=self._changed)
        self._gesture = _Click(mouse_button=0, modifiers=0, manager=self._pointer,
                               on_ended_fn=self._ended)
        # One separate branch in the existing scene. Redrawing measurements or
        # rails must not destroy an in-flight gesture.
        self._canvas = app.overlay._view
        with self._canvas.scene:
            self._layer = sc.Transform()
        with self._layer:
            self._screen = sc.Screen(gesture=[self._drag, self._gesture], visible=False)

    @property
    def enabled(self):
        return self._screen is not None and self._screen.visible

    @enabled.setter
    def enabled(self, value):
        # Re-arming for another side cancels both a press and any previous hit list.
        self._press = self._result = None
        if self._screen is not None:
            self._screen.visible = bool(value)

    def close(self):
        self.enabled = False
        self._layer.clear()
        # Release Kit's references to the bound callbacks as well as the shape.
        self._screen = self._drag = self._gesture = self._on_hits = None

    def _snapshot(self):
        a = self.app
        view, vp = a.view, a.viewport
        return (a.demo.epoch, a.demo.revision, a.mode, view.cut_height, view.background_mode,
                view._ghost.opacity, view._volumes, view.foreground_ids, view._hidden,
                frozenset(view._visible_copies), vp.camera_path, tuple(vp.resolution),
                self._canvas.computed_width, self._canvas.computed_height,
                np.asarray(vp.ndc_to_world, dtype=float).tobytes())

    @property
    def current(self):
        """Whether a pending list of candidates still describes this view."""
        return self.enabled and self._result is not None and self._result == self._snapshot()

    def _mouse(self, shape):
        a = self.app
        if not self.enabled or self._pointer.modifiers or a.inputs.busy or a.inputs.dirty:
            return None
        mouse = shape.gesture_payload.mouse
        # The inverse matrix already conforms to the whole canvas. Only use
        # texture coordinates to reject clicks in the letterbox bars.
        _, viewport = a.viewport.map_ndc_to_texture(mouse)
        if viewport is not None:
            return mouse[0], mouse[1]
        return None

    def _began(self, shape):
        mouse = self._mouse(shape)
        self._press = None if mouse is None else (mouse, self._snapshot())

    def _changed(self, shape):
        if self._press is None:
            return None
        (x, y), snapshot = self._press
        mouse = self._mouse(shape)
        if (mouse is None or snapshot != self._snapshot()
                or np.hypot((mouse[0] - x) * self._canvas.computed_width / 2,
                            (mouse[1] - y) * self._canvas.computed_height / 2) > 3.):
            # A drag remains a drag even if it eventually returns to its start.
            self._press = None
            return None
        return mouse

    def _ended(self, shape):
        if not self.enabled or self._gesture.state != sc.GestureState.ENDED:
            self._press = None
            return
        self._release(shape)

    def _release(self, shape):
        mouse = self._changed(shape)
        if mouse is None:
            return
        _, self._result = self._press
        self._press = None
        ray = _ray(mouse, np.asarray(self.app.viewport.ndc_to_world, dtype=float))
        if ray is None:
            self._result = None
            return
        origin, direction, limit = ray
        self._on_hits(pick_bodies(self.app.view, origin, direction, limit=limit))
