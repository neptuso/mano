from dataclasses import dataclass
import cv2
import numpy as np


# Índices de landmarks de MediaPipe Hand Landmarker usados para calcular la pinza.
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9

# Umbrales con histéresis normalizados al tamaño de la palma para evitar parpadeos al dibujar.
DEFAULT_PINCH_THRESHOLD = 0.28
DEFAULT_RELEASE_THRESHOLD = 0.36
MIN_RECT_SIZE_PX = 12

# Paleta coherente con el modo oscuro de hand_tracking.py (BGR).
RECT_FIXED_COLOR = (185, 255, 65)    # Verde menta neón para rectángulos fijados
RECT_ACTIVE_COLOR = (255, 160, 210)  # Violeta neón para previsualización en vivo
DARK_SURFACE = (25, 20, 18)
WHITE_TEXT = (245, 247, 250)


# Gesto (etiqueta de gestures.py) que agarra el borrador; abrir la mano lo suelta.
GRAB_GESTURE = "Closed fist"
# Tamaño del botón/borrador en píxeles y margen de tolerancia al tocarlo.
ERASER_W, ERASER_H = 124, 44
ERASER_GRAB_MARGIN = 20
ERASER_COLOR = (80, 80, 255)  # Rojo/coral (BGR) para distinguirlo de los rectángulos


def eraser_dock_rect(width: int) -> tuple[int, int, int, int]:
    """QUÉ: Posición del botón en reposo (debajo del indicador de FPS, arriba a la derecha).
    POR QUÉ: Se calcula desde el ancho del frame para que funcione con cualquier resolución."""
    left = max(0, width - 146)
    return left, 64, left + ERASER_W, 64 + ERASER_H


def palm_center_px(points, width: int, height: int) -> tuple[int, int] | None:
    """QUÉ: Centro de la palma (punto medio muñeca-nudillo medio) en píxeles espejados.
    POR QUÉ: Es un punto estable de la mano, no depende de la posición de los dedos."""
    try:
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[0] < 21 or not np.isfinite(pts[:, :2]).all():
            return None
    except (TypeError, ValueError):
        return None
    mid = (pts[WRIST, :2] + pts[MIDDLE_MCP, :2]) * 0.5
    return norm_to_mirrored_pixel(mid, width, height)


@dataclass(frozen=True)
class Rectangle:
    """Representa un rectángulo dibujado en coordenadas de píxeles sobre el frame."""

    x1: int
    y1: int
    x2: int
    y2: int
    color: tuple[int, int, int] = RECT_FIXED_COLOR

    def normalized(self) -> tuple[int, int, int, int]:
        """Devuelve (left, top, right, bottom) ordenados sin importar la dirección del trazo."""
        return (
            min(self.x1, self.x2),
            min(self.y1, self.y2),
            max(self.x1, self.x2),
            max(self.y1, self.y2),
        )

    def dimensions(self) -> tuple[int, int]:
        """Devuelve (ancho, alto) en píxeles."""
        left, top, right, bottom = self.normalized()
        return right - left, bottom - top


def norm_to_mirrored_pixel(point_xy, width: int, height: int) -> tuple[int, int]:
    """
    QUÉ: Convierte una coordenada normalizada (x, y) en píxeles del frame espejado.
    POR QUÉ: La cámara se muestra invertida horizontalmente (cv2.flip(original, 1)),
    por lo que el eje X debe reflejarse para que coincida con la mano en pantalla.
    """
    px = int(round((1.0 - float(point_xy[0])) * max(width - 1, 0)))
    py = int(round(float(point_xy[1]) * max(height - 1, 0)))
    px = max(0, min(px, max(width - 1, 0)))
    py = max(0, min(py, max(height - 1, 0)))
    return px, py


def detect_pinch(
    points,
    was_pinching: bool = False,
    pinch_threshold: float = DEFAULT_PINCH_THRESHOLD,
    release_threshold: float = DEFAULT_RELEASE_THRESHOLD,
) -> tuple[bool, tuple[float, float] | None]:
    """
    QUÉ: Detecta si el pulgar (4) y el índice (8) forman una pinza y devuelve su punto medio.
    POR QUÉ: Normalizar la distancia respecto al tamaño de la palma (muñeca a nudillo medio)
    hace que el gesto sea invariante a la distancia entre la mano y la cámara, y la
    histéresis evita cortes accidentales mientras se arrastra el rectángulo.
    """
    try:
        pts = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        return False, None

    if pts.ndim != 2 or pts.shape[0] < 21 or pts.shape[1] < 2:
        return False, None
    if not np.isfinite(pts[:, :2]).all():
        return False, None

    palm_size = float(np.linalg.norm(pts[MIDDLE_MCP, :2] - pts[WRIST, :2]))
    if palm_size < 1e-6:
        return False, None

    pinch_distance = float(np.linalg.norm(pts[THUMB_TIP, :2] - pts[INDEX_TIP, :2])) / palm_size
    threshold = release_threshold if was_pinching else pinch_threshold
    is_pinching = pinch_distance <= threshold

    midpoint = (
        float((pts[THUMB_TIP, 0] + pts[INDEX_TIP, 0]) * 0.5),
        float((pts[THUMB_TIP, 1] + pts[INDEX_TIP, 1]) * 0.5),
    )
    return is_pinching, midpoint


class RectangleDrawer:
    """
    QUÉ: Administra el ciclo de vida de creación, previsualización y borrado de rectángulos
    mediante el gesto de pinza con los dedos.
    POR QUÉ: Mantener este estado desacoplado de la captura de cámara permite probar toda la
    geometría y transiciones de estado de forma determinista sin depender de hardware.
    """

    def __init__(self, min_size_px: int = MIN_RECT_SIZE_PX):
        self.min_size_px = min_size_px
        self.rectangles: list[Rectangle] = []
        self.is_pinching: bool = False
        self.active_start: tuple[int, int] | None = None
        self.active_end: tuple[int, int] | None = None
        # Estado del borrador: agarrado o en su base, y su centro mientras se lo arrastra.
        self.eraser_held: bool = False
        self.eraser_pos: tuple[int, int] | None = None
        self.frame_size: tuple[int, int] = (0, 0)

    def _update_eraser(self, hands_points, gestures, width: int, height: int) -> None:
        """
        QUÉ: Agarra el borrador con puño cerrado sobre el botón, lo arrastra y lo suelta al abrir.
        POR QUÉ: Reutiliza el gesto ya estabilizado (GestureLatch) para no duplicar detección,
        y borra por intersección para que solo toque lo que el borrador cubre.
        """
        fists = []
        for pts, gesture in zip(hands_points, gestures):
            if gesture == GRAB_GESTURE:
                center = palm_center_px(pts, width, height)
                if center is not None:
                    fists.append(center)

        if self.eraser_held:
            if not fists:
                # Puño abierto: el borrador vuelve a su botón.
                self.eraser_held = False
                self.eraser_pos = None
                return
            ref = self.eraser_pos or fists[0]
            self.eraser_pos = min(fists, key=lambda c: (c[0] - ref[0]) ** 2 + (c[1] - ref[1]) ** 2)
            self._erase_under(self.eraser_pos)
            return

        left, top, right, bottom = eraser_dock_rect(width)
        m = ERASER_GRAB_MARGIN
        for cx, cy in fists:
            if left - m <= cx <= right + m and top - m <= cy <= bottom + m:
                self.eraser_held = True
                self.eraser_pos = (cx, cy)
                # Se cancela cualquier trazo en curso para no dejar rectángulos accidentales.
                self.is_pinching = False
                self.active_start = None
                self.active_end = None
                break

    def _erase_under(self, center) -> None:
        """Elimina los rectángulos que se superponen con el área del borrador."""
        el, et = center[0] - ERASER_W // 2, center[1] - ERASER_H // 2
        er, eb = el + ERASER_W, et + ERASER_H
        kept = []
        for rect in self.rectangles:
            l, t, r, b = rect.normalized()
            if r < el or l > er or b < et or t > eb:
                kept.append(rect)
        self.rectangles = kept

    def clear(self) -> None:
        """Elimina todos los rectángulos fijados y cancela cualquier trazo en curso."""
        self.rectangles.clear()
        self.is_pinching = False
        self.active_start = None
        self.active_end = None
        self.eraser_held = False
        self.eraser_pos = None

    def _commit_active(self) -> None:
        """Fija el rectángulo actual si supera el tamaño mínimo para evitar clics accidentales."""
        if self.active_start is not None and self.active_end is not None:
            rect = Rectangle(
                self.active_start[0],
                self.active_start[1],
                self.active_end[0],
                self.active_end[1],
                color=RECT_FIXED_COLOR,
            )
            w, h = rect.dimensions()
            if w >= self.min_size_px and h >= self.min_size_px:
                self.rectangles.append(rect)
        self.is_pinching = False
        self.active_start = None
        self.active_end = None

    def update(self, hands_points, width: int, height: int, gestures=None) -> None:
        """
        QUÉ: Actualiza borrador y pinza/rectángulo activo a partir de los landmarks y gestos.
        POR QUÉ: Las manos en puño o con el borrador agarrado no dibujan (el cierre del puño
        suele juntar pulgar e índice); al soltar la pinza o perder la mano se consolida el trazo.
        """
        hands_points = list(hands_points) if hands_points is not None else []
        if width <= 0 or height <= 0:
            if self.is_pinching:
                self._commit_active()
            return
        self.frame_size = (width, height)
        gestures = list(gestures) if gestures is not None else []
        gestures += [None] * (len(hands_points) - len(gestures))

        self._update_eraser(hands_points, gestures, width, height)

        eligible = [] if self.eraser_held else [
            pts for pts, g in zip(hands_points, gestures) if g != GRAB_GESTURE]
        if not eligible:
            if self.is_pinching:
                self._commit_active()
            return

        pinching, midpoint = detect_pinch(eligible[0], was_pinching=self.is_pinching)
        if pinching and midpoint is not None:
            cursor = norm_to_mirrored_pixel(midpoint, width, height)
            if not self.is_pinching:
                self.is_pinching = True
                self.active_start = cursor
            self.active_end = cursor
        elif self.is_pinching:
            self._commit_active()

    def _draw_single_rect(self, frame, rect: Rectangle, is_preview: bool) -> None:
        """Dibuja un rectángulo con relleno translúcido oscuro y esquinas resaltadas."""
        left, top, right, bottom = rect.normalized()
        if right <= left or bottom <= top:
            return

        roi = frame[top:bottom + 1, left:right + 1]
        if roi.size:
            alpha = 0.78 if is_preview else 0.84
            tint = np.full_like(roi, rect.color)
            cv2.addWeighted(roi, alpha, tint, 1.0 - alpha, 0, dst=roi)

        thickness = 2 if is_preview else 2
        cv2.rectangle(frame, (left, top), (right, bottom), rect.color, thickness, cv2.LINE_AA)

        # Marcas en las 4 esquinas para reforzar la estética HUD en modo oscuro.
        corner_len = min(14, max(4, (right - left) // 4), max(4, (bottom - top) // 4))
        for cx, cy, dx, dy in (
            (left, top, 1, 1),
            (right, top, -1, 1),
            (left, bottom, 1, -1),
            (right, bottom, -1, -1),
        ):
            cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), WHITE_TEXT, 2, cv2.LINE_AA)
            cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), WHITE_TEXT, 2, cv2.LINE_AA)

        w, h = rect.dimensions()
        label = f"{w}x{h}px"
        label_y = max(18, top - 8)
        cv2.putText(
            frame,
            label,
            (left + 4, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            WHITE_TEXT,
            1,
            cv2.LINE_AA,
        )

    def draw(self, frame) -> None:
        """Renderiza todos los rectángulos fijados y, si existe, la previsualización activa."""
        if frame is None or frame.size == 0:
            return

        for rect in self.rectangles:
            self._draw_single_rect(frame, rect, is_preview=False)

        if self.is_pinching and self.active_start is not None and self.active_end is not None:
            preview = Rectangle(
                self.active_start[0],
                self.active_start[1],
                self.active_end[0],
                self.active_end[1],
                color=RECT_ACTIVE_COLOR,
            )
            self._draw_single_rect(frame, preview, is_preview=True)
            cv2.circle(frame, self.active_end, 7, DARK_SURFACE, -1, cv2.LINE_AA)
            cv2.circle(frame, self.active_end, 4, RECT_ACTIVE_COLOR, -1, cv2.LINE_AA)

        # El borrador se dibuja al final para quedar por encima de los rectángulos.
        self._draw_eraser(frame)

    def _draw_eraser(self, frame) -> None:
        """QUÉ: Dibuja el botón ERASER en su base y, si está agarrado, sigue a la mano.
        POR QUÉ: La base queda atenuada mientras se usa, indicando de dónde vuelve al soltarlo."""
        height, width = frame.shape[:2]
        dl, dt, dr, db = eraser_dock_rect(width)
        dock_color = (90, 90, 90) if self.eraser_held else ERASER_COLOR
        self._draw_button(frame, dl, dt, dr, db, dock_color, "ERASER", filled=False)
        if self.eraser_held and self.eraser_pos is not None:
            cx, cy = self.eraser_pos
            l, t = cx - ERASER_W // 2, cy - ERASER_H // 2
            self._draw_button(frame, l, t, l + ERASER_W, t + ERASER_H, ERASER_COLOR,
                              "ERASER", filled=True)

    @staticmethod
    def _draw_button(frame, l, t, r, b, color, text, filled) -> None:
        """Botón oscuro con borde neón; relleno de color cuando está activo."""
        h, w = frame.shape[:2]
        l, t = max(0, l), max(0, t)
        r, b = min(w - 1, r), min(h - 1, b)
        if r <= l or b <= t:
            return
        roi = frame[t:b, l:r]
        base = np.full_like(roi, color if filled else DARK_SURFACE)
        cv2.addWeighted(roi, 0.35, base, 0.65, 0, dst=roi)
        cv2.rectangle(frame, (l, t), (r, b), color, 2, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(frame, text, ((l + r - tw) // 2, (t + b + th) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE_TEXT, 1, cv2.LINE_AA)
