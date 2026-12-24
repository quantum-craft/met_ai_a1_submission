"""Coordinate Edit displays and design history across the three task views."""
import numpy as np

from coordinates import Coordinates, MAX_OFFSET_UM
import panel


class EditWorkflow:
    def sync_history(self):
        """Only offer history for a committed plant, never for a draft or a sample."""
        undo, redo = self.demo.can_undo, self.demo.can_redo
        ready = not (self.inputs.busy or self.inputs.dirty or self.frame or self._comparison
                     or self._column or self.measure_ui.side)
        state = (self.demo.epoch, self.demo.revision, ready, undo, redo)
        if getattr(self, "_history_state", None) == state:
            return
        self._history_state = state
        self.undo_button.visible = self.redo_button.visible = undo or redo
        self.undo_button.enabled = ready and undo
        self.redo_button.enabled = ready and redo
        self.undo_button.tooltip = "Undo last design change (Ctrl+Z). May restore violations. Path not checked."
        self.redo_button.tooltip = "Redo design change (Ctrl+Y). Path not checked."
        if not ready:
            self.undo_button.tooltip = self.redo_button.tooltip = "Finish or cancel the current action first."
        self._history_key = self.demo.epoch, self.demo.revision

    def history_step(self, operation):
        """Discard all old evidence after an atomic history change, including inactive lists."""
        demo = self.demo
        epoch, revision = self._history_key
        if (operation not in ("undo", "redo") or self.inputs.busy or self.inputs.dirty
                or self.frame or self._comparison or self._column or self.measure_ui.side):
            return
        command = demo.undo if operation == "undo" else demo.redo
        try:
            result = command(revision, epoch=epoch)
        except (ValueError, RuntimeError) as exc:
            self.alert.text = f"REVIEW   /   {exc}"
            return
        if result["status"] != "ACCEPTED":
            self.alert.text = f"{operation.title()}   /   {result['status']}"
            return

        self._restore_plant()
        self.motion.cancel()
        self.batch.invalidate()
        self.compare_ui.reset()
        self.reply = self.accepted = None
        self.replay_button.enabled = False
        self.view.refresh_placements(demo.scenario, result["ids"])
        # Reselecting between long moves can put a historic placement beyond
        # the input range. Rebase the UI only, never clamp the restored pose.
        rebase = (self.free_edit and
                  any(abs(v) > MAX_OFFSET_UM / 1000 for v in demo.committed_xyz_mm()))
        if rebase:
            demo.select_object(demo.scenario.anchor)
        self._capture()
        self.inputs.coords = Coordinates(demo.home_xyz_mm())
        self.inputs.coords.set_mm(demo.committed_xyz_mm())
        if demo.scenario.subject:
            # geometry() is relative to the edit origin, even after a reselection.
            offset = np.asarray(demo.committed_xyz_mm()) / 1000.
            self.primary_box = tuple(v - offset for v in self._box(demo.scenario.anchor))
        self._mode(self.mode)
        self._clear_results()
        self._show(None)
        if self.mode == "Inspect":
            self.check_plant(self._scope)
        elif self.mode == "Measure" and self.pair_ready:
            self.measure_ids()

        verdict = result["verdict"]
        parts = len(result["ids"])
        clashes = result["clashes"]
        message = (f"{operation.title()} {result['action']}   /   REV {revision} -> {demo.revision}"
                   f"   /   {parts} part{'s' if parts != 1 else ''}\n"
                   f"Whole plant {verdict}   /   {clashes} violation{'s' if clashes != 1 else ''}"
                   "   /   Path not checked")
        if rebase:
            message += "   /   Offset origin reset"
        self.alert.text = message
        if self.placing:
            self.status_label.text = verdict
            self.status_label.style = {"font_size": 22, "color": panel.COLOUR[verdict]}
            self.reason_label.text = "Restored design checked. Preview a move to check its path."
            self.revision_label.text = message
        return result

    def show_comparison_pose(self, side):
        """Switch only the rendered copies. No change to the motion trial or its evidence."""
        # Restore edit controls even when a scene switch invalidated the preview.
        self.move_bar.enabled = self.input_tools.enabled = self.end_tools.enabled = not side
        self.list_box.enabled = not side
        self.view.set_look("committed", None if side == "after" else "committed")
        if not side and (self.view.model is not self.demo.scenario.model or not self.frame
                         or not self.motion.is_current(self.frame["target_id"])):
            return
        if side:
            self.view.set_look("target", "committed" if side == "after" else None)
            self.view.set_look("stop", None)
            self.overlay.clear()
            self.progress.text = "Viewing one layout. Resume editing to change or commit."
        elif self.reply and not self._detail:
            self._paint_reply(self.reply, self.demo.committed_xyz_mm())
            self._end_summary(self._detail_state)
        self.commit_button.enabled = self._can_commit()
        self.inputs.paint()
        self.refresh_view()
