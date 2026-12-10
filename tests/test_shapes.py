import unittest

import numpy as np

from shapes import Rectangle, RectangleDrawer, detect_pinch, norm_to_mirrored_pixel


def make_hand(thumb_xy=(0.5, 0.5), index_xy=(0.5, 0.5)):
    """Construye una mano sintética de 21 landmarks con palma de tamaño 0.2."""
    pts = np.zeros((21, 3), dtype=float)
    pts[0, :2] = (0.5, 0.8)   # Muñeca
    pts[9, :2] = (0.5, 0.6)   # Nudillo medio -> palm_size = 0.2
    pts[4, :2] = thumb_xy
    pts[8, :2] = index_xy
    return pts


class ShapesTests(unittest.TestCase):
    def test_detect_pinch_with_hysteresis_and_invalid_inputs(self):
        # Distancia 0.02 / 0.2 = 0.10 <= 0.28 -> pinza activa
        pinched, mid = detect_pinch(make_hand((0.40, 0.40), (0.42, 0.40)), was_pinching=False)
        self.assertTrue(pinched)
        self.assertAlmostEqual(mid[0], 0.41)
        self.assertAlmostEqual(mid[1], 0.40)

        # Distancia 0.06 / 0.2 = 0.30 -> se mantiene si ya estaba en pinza (<= 0.36)
        still_pinched, _ = detect_pinch(make_hand((0.40, 0.40), (0.46, 0.40)), was_pinching=True)
        self.assertTrue(still_pinched)

        # Distancia 0.10 / 0.2 = 0.50 -> suelta la pinza (> 0.36)
        released, _ = detect_pinch(make_hand((0.40, 0.40), (0.50, 0.40)), was_pinching=True)
        self.assertFalse(released)

        # Entradas inválidas o degeneradas no rompen la detección
        self.assertEqual(detect_pinch(None), (False, None))
        self.assertEqual(detect_pinch(np.zeros((10, 3))), (False, None))
        self.assertEqual(detect_pinch(np.zeros((21, 3))), (False, None))

    def test_norm_to_mirrored_pixel_mirrors_x_axis(self):
        self.assertEqual(norm_to_mirrored_pixel((0.0, 0.0), 640, 480), (639, 0))
        self.assertEqual(norm_to_mirrored_pixel((1.0, 1.0), 640, 480), (0, 479))

    def test_rectangle_drawer_create_commit_and_clear(self):
        drawer = RectangleDrawer(min_size_px=12)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # 1. Inicia pinza en (0.7, 0.2) -> x espejada ~192, y ~96
        drawer.update([make_hand((0.7, 0.2), (0.71, 0.2))], 640, 480)
        self.assertTrue(drawer.is_pinching)
        self.assertEqual(len(drawer.rectangles), 0)

        # 2. Arrastra hacia (0.3, 0.6) -> x espejada ~447, y ~287
        drawer.update([make_hand((0.3, 0.6), (0.31, 0.6))], 640, 480)
        drawer.draw(frame)
        self.assertTrue(drawer.is_pinching)
        self.assertTrue(np.any(frame > 0))

        # 3. Suelta la pinza -> fija el rectángulo
        drawer.update([make_hand((0.3, 0.6), (0.6, 0.6))], 640, 480)
        self.assertFalse(drawer.is_pinching)
        self.assertEqual(len(drawer.rectangles), 1)
        w, h = drawer.rectangles[0].dimensions()
        self.assertGreaterEqual(w, 200)
        self.assertGreaterEqual(h, 150)

        # 4. Limpia todos los rectángulos
        drawer.clear()
        self.assertEqual(len(drawer.rectangles), 0)

    def test_tiny_pinch_does_not_create_accidental_rectangle(self):
        drawer = RectangleDrawer(min_size_px=12)
        drawer.update([make_hand((0.5, 0.5), (0.5, 0.5))], 640, 480)
        drawer.update([make_hand((0.5, 0.5), (0.8, 0.5))], 640, 480)
        self.assertEqual(len(drawer.rectangles), 0)

    def test_rectangle_normalization_handles_reverse_drag(self):
        rect = Rectangle(300, 250, 100, 50)
        self.assertEqual(rect.normalized(), (100, 50, 300, 250))
        self.assertEqual(rect.dimensions(), (200, 200))


def fist_hand(px, py, width=640, height=480):
    """Mano sintética cuyo centro de palma cae en el píxel espejado (px, py)."""
    nx, ny = 1 - px / (width - 1), py / (height - 1)
    pts = np.zeros((21, 3), dtype=float)
    pts[0, :2] = (nx, ny + 0.1)
    pts[9, :2] = (nx, ny - 0.1)
    pts[4, :2] = pts[8, :2] = (nx, ny)  # un puño suele juntar pulgar e índice
    return pts


class EraserTests(unittest.TestCase):
    def drawer_with_rect(self):
        drawer = RectangleDrawer(min_size_px=12)
        drawer.rectangles.append(Rectangle(250, 150, 390, 230))
        return drawer

    def test_grab_drag_erase_and_release(self):
        drawer = self.drawer_with_rect()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fist = "Closed fist"
        # Puño fuera del botón: no lo agarra.
        drawer.update([fist_hand(100, 400)], 640, 480, [fist])
        self.assertFalse(drawer.eraser_held)
        # Puño sobre el botón (centro ~ (556, 86)): lo agarra y no dibuja.
        drawer.update([fist_hand(556, 86)], 640, 480, [fist])
        self.assertTrue(drawer.eraser_held)
        self.assertFalse(drawer.is_pinching)
        self.assertEqual(len(drawer.rectangles), 1)
        # Arrastra sobre el rectángulo: lo borra.
        drawer.update([fist_hand(320, 190)], 640, 480, [fist])
        drawer.draw(frame)
        self.assertEqual(len(drawer.rectangles), 0)
        # Abre la mano: suelta y vuelve a la base.
        drawer.update([fist_hand(320, 190)], 640, 480, ["Open palm"])
        self.assertFalse(drawer.eraser_held)
        self.assertIsNone(drawer.eraser_pos)

    def test_open_hand_over_button_does_not_grab(self):
        drawer = self.drawer_with_rect()
        drawer.update([fist_hand(556, 86)], 640, 480, ["Open palm"])
        self.assertFalse(drawer.eraser_held)

    def test_fist_without_eraser_does_not_draw_and_clear_releases(self):
        drawer = self.drawer_with_rect()
        drawer.update([fist_hand(100, 400)], 640, 480, ["Closed fist"])
        self.assertFalse(drawer.is_pinching)
        drawer.update([fist_hand(556, 86)], 640, 480, ["Closed fist"])
        drawer.clear()
        self.assertFalse(drawer.eraser_held)
        self.assertEqual(len(drawer.rectangles), 0)


if __name__ == "__main__":
    unittest.main()
