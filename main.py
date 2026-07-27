"""Gesture Drawing Studio.

Entry point that wires together the camera, hand tracker, gesture
recognizer, canvas, brushes, renderer, and UI into a single real-time
update/render loop.
"""

import logging
import sys
import time

import cv2

from brushes.base_brush import BaseBrush
from brushes.classic import ClassicBrush
from brushes.fire import FireBrush
from brushes.neon import NeonBrush
from camera import Camera, CameraError
from canvas import Canvas
from config import DEFAULT_CONFIG, AppConfig
from gesture_detector import GestureRecognizer
from hand_tracker import HandTracker, HandTrackerError
from renderer import Renderer
from ui import PaletteDwellState, PaletteOverlay, Toolbar
from utils import landmark_to_pixel

logger = logging.getLogger(__name__)


class FpsMeter:
    """Exponential-moving-average FPS counter with no per-frame allocation."""

    def __init__(self, smoothing: float = 0.9):
        self._smoothing = smoothing
        self._fps = 0.0
        self._last_t: float | None = None

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last_t is not None:
            dt = now - self._last_t
            if dt > 0:
                instant_fps = 1.0 / dt
                self._fps = self._smoothing * self._fps + (1 - self._smoothing) * instant_fps
        self._last_t = now
        return self._fps


def _enable_windows_dpi_awareness() -> None:
    """Fix coordinate mismatches on scaled (125%/150%) Windows displays by
    opting into per-monitor DPI awareness before any screen-size query."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        logger.warning("Could not set DPI awareness; overlay may be inaccurate on scaled displays")


def _configure_logging(config: AppConfig) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if config.log_to_file:
        handlers.append(logging.FileHandler(config.log_file_path, encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, config.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


class App:
    """Owns the main loop and the lifecycle of every subsystem."""

    def __init__(self, config: AppConfig = DEFAULT_CONFIG):
        self._config = config
        self._camera = Camera(config)
        self._hand_tracker = HandTracker(config)
        self._gesture_recognizer = GestureRecognizer(config, num_brushes=3)
        self._canvas = Canvas(config, (config.frame_height, config.frame_width))

        self._brushes: list[BaseBrush] = [ClassicBrush(config), NeonBrush(config), FireBrush(config)]
        self._active_brush: BaseBrush = self._brushes[0]

        self._renderer = Renderer(config)
        self._toolbar = Toolbar(config)
        self._palette = PaletteOverlay(config)
        self._dwell = PaletteDwellState(config)
        self._fps_meter = FpsMeter()

        self._current_color = config.ui_palette_colors[0]
        self._brush_size = config.brush_size_default

    def setup(self) -> None:
        try:
            _configure_logging(self._config)
            self._config.validate()
            _enable_windows_dpi_awareness()

            self._camera.open()
            self._hand_tracker.init()
            logger.info("Gesture Drawing Studio setup complete")
        except Exception:
            # Release whatever was already acquired (e.g. the camera) so a
            # failure partway through setup doesn't leave the device locked
            # for the next run.
            self.shutdown()
            raise

    def run(self) -> None:
        try:
            self._loop()
        except KeyboardInterrupt:
            logger.info("Shutdown requested via KeyboardInterrupt")
        except Exception:
            logger.critical("Unhandled exception in main loop", exc_info=True)
        finally:
            self.shutdown()

    def _loop(self) -> None:
        config = self._config
        last_t = time.perf_counter()

        while True:
            frame = self._camera.read()
            hand_result = self._hand_tracker.process(frame)

            now = time.perf_counter()
            # Clamped so a camera hitch or frame stall doesn't cause
            # particles to jump or a spawn accumulator to dump a burst all
            # at once.
            dt = min(max(now - last_t, 0.0), config.max_dt)
            last_t = now

            events = self._gesture_recognizer.update(hand_result, now)

            if events.cleared_this_frame:
                self._canvas.clear()
                logger.info("Canvas cleared")
            self._canvas.set_paused(events.paused)

            if events.brush_switch_requested:
                self._canvas.end_stroke()
                new_index = self._gesture_recognizer.advance_brush_cycle()
                self._active_brush = self._brushes[new_index]
                self._active_brush.on_selected()
                logger.info("Switched to %s brush", self._active_brush.display_name)

            fingertip_px = None
            if events.fingertip_norm is not None:
                fingertip_px = landmark_to_pixel(events.fingertip_norm, frame.shape[1], frame.shape[0])

            palette_rects: list[tuple[int, int, int, int]] = []
            palette_hovered: int | None = None
            palette_dwell_frac = 0.0
            if events.palette_open:
                palette_rects = self._palette.layout(frame.shape[:2])
                if fingertip_px is not None:
                    palette_hovered = self._palette.hit_test(fingertip_px, palette_rects)
                selected, palette_dwell_frac = self._dwell.update(palette_hovered, now)
                if selected is not None:
                    self._current_color = config.ui_palette_colors[selected]
                    self._gesture_recognizer.close_palette()

            if events.drawing_active and fingertip_px is not None:
                self._canvas.extend_stroke(
                    fingertip_px, self._active_brush, self._brush_size, self._current_color, now
                )
            else:
                self._canvas.end_stroke()

            self._active_brush.update(dt, now, fingertip_px, events.drawing_active)

            if events.save_requested:
                path = self._canvas.save_png(config.drawings_dir)
                logger.info("Saved drawing to %s", path)

            display = self._renderer.render(
                frame,
                self._canvas.render_state(),
                self._active_brush.get_particle_render_data(),
                self._active_brush.get_glow_layer(frame.shape[:2]),
            )

            if config.draw_landmarks:
                display = self._hand_tracker.draw(display, hand_result)

            fps = self._fps_meter.tick()

            if config.show_preview:
                if events.palette_open:
                    self._palette.render(display, palette_rects, palette_hovered, palette_dwell_frac)
                self._toolbar.render(
                    display, fps, self._active_brush, self._brush_size, self._current_color,
                    events.raw_gesture.name, events.paused,
                )
                cv2.imshow(config.window_name, display)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
                    logger.info("ESC pressed -- shutting down")
                    break

    def shutdown(self) -> None:
        self._camera.release()
        self._hand_tracker.close()
        cv2.destroyAllWindows()
        logger.info("Gesture Drawing Studio shut down cleanly")


def main() -> int:
    app = App(DEFAULT_CONFIG)
    try:
        app.setup()
    except (CameraError, HandTrackerError, ValueError) as exc:
        logging.getLogger(__name__).critical("Startup failed: %s", exc)
        return 1

    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
