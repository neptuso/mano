from contextlib import ExitStack
import runpy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import hand_tracking as app


class AppTests(unittest.TestCase):
    def setup_app(self, stack):
        self.frame = np.zeros((360, 640, 3), dtype=np.uint8)
        self.frame[:, :320] = (10, 50, 90)
        camera = stack.enter_context(patch.object(cv2, 'VideoCapture')).return_value
        camera.isOpened.return_value = True
        camera.read.return_value = (True, self.frame.copy())
        model = MagicMock()
        detector = model.__enter__.return_value
        detector.detect_for_video.return_value = SimpleNamespace(
            hand_landmarks=[], hand_world_landmarks=[], handedness=[])
        stack.enter_context(patch.object(app, 'create_landmarker', return_value=model))
        stack.enter_context(patch.object(app, 'ensure_model', return_value=Path('unused.task')))
        fake_mp = SimpleNamespace(Image=lambda **kwargs: kwargs,
                                  ImageFormat=SimpleNamespace(SRGB=1))
        stack.enter_context(patch.dict(sys.modules, {'mediapipe': fake_mp}))
        for name in ('namedWindow', 'resizeWindow'):
            stack.enter_context(patch.object(cv2, name))
        destroy = stack.enter_context(patch.object(cv2, 'destroyAllWindows'))
        show = stack.enter_context(patch.object(cv2, 'imshow'))
        key = stack.enter_context(patch.object(cv2, 'waitKey', return_value=ord('q')))
        stack.enter_context(patch.object(cv2, 'getWindowProperty', return_value=1))
        return camera, model, detector, destroy, show, key

    def test_import_has_no_camera_or_model_side_effects(self):
        with patch('cv2.VideoCapture') as camera, patch('urllib.request.urlopen') as download:
            runpy.run_path(str(Path(app.__file__)), run_name='import_check')
        camera.assert_not_called()
        download.assert_not_called()

    def test_rgb_inference_mirrored_display_monotonic_timestamps_and_cleanup(self):
        with ExitStack() as stack:
            camera, model, detector, destroy, show, key = self.setup_app(stack)
            key.side_effect = [-1, ord('q')]
            self.assertEqual(app.run([]), 0)
            calls = detector.detect_for_video.call_args_list
            self.assertEqual(len(calls), 2)
            self.assertGreater(calls[1].args[1], calls[0].args[1])
            np.testing.assert_array_equal(calls[0].args[0]['data'],
                                          cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB))
            np.testing.assert_array_equal(show.call_args.args[1][150:200],
                                          cv2.flip(self.frame, 1)[150:200])
            camera.release.assert_called_once()
            destroy.assert_called_once()
            model.__exit__.assert_called_once()

    def test_two_detected_hands_render_with_gesture_rules(self):
        from test_hand_tracking import pose
        with ExitStack() as stack:
            camera, model, detector, destroy, show, key = self.setup_app(stack)
            def landmarks(points):
                return [SimpleNamespace(x=x, y=y, z=z) for x, y, z in points]
            world = [pose(), pose((True, True, False, False), False)]
            normalized = [p * .1 + offset for p, offset in zip(world, (.3, .6))]
            detector.detect_for_video.return_value = SimpleNamespace(
                hand_landmarks=[landmarks(p) for p in normalized],
                hand_world_landmarks=[landmarks(p) for p in world],
                handedness=[[SimpleNamespace(category_name=label)] for label in ('Left', 'Right')])
            classify = stack.enter_context(patch.object(app, 'classify_gesture', wraps=app.classify_gesture))
            draw = stack.enter_context(patch.object(app, 'draw_hand', wraps=app.draw_hand))
            self.assertEqual(app.run([]), 0)
            self.assertEqual(draw.call_count, 2)
            self.assertEqual(classify.call_count, 2)
            for i, call in enumerate(classify.call_args_list):
                np.testing.assert_allclose(call.args[0], world[i])
                np.testing.assert_allclose(call.args[1], normalized[i][:, :2] * [640, 360])
            self.assertTrue(np.any(show.call_args.args[1] != cv2.flip(self.frame, 1)))

    def test_missing_camera_releases_and_returns_error(self):
        with ExitStack() as stack:
            camera, model, detector, destroy, show, key = self.setup_app(stack)
            camera.isOpened.return_value = False
            self.assertEqual(app.run([]), 1)
            camera.release.assert_called_once()
            model.__exit__.assert_called_once()
            show.assert_not_called()

    def test_frame_failure_and_inference_failure_release_resources(self):
        for failure in ('read', 'inference'):
            with self.subTest(failure=failure), ExitStack() as stack:
                camera, model, detector, destroy, show, key = self.setup_app(stack)
                if failure == 'read':
                    camera.read.return_value = (False, None)
                else:
                    detector.detect_for_video.side_effect = RuntimeError('inference failed')
                self.assertEqual(app.run([]), 1)
                camera.release.assert_called_once()
                destroy.assert_called_once()
                model.__exit__.assert_called_once()

    def test_self_test_does_not_open_camera(self):
        with ExitStack() as stack:
            camera, model, detector, destroy, show, key = self.setup_app(stack)
            self.assertEqual(app.run(['--self-test']), 0)
            cv2.VideoCapture.assert_not_called()
            show.assert_not_called()
            detector.detect_for_video.assert_called_once()


if __name__ == '__main__':
    unittest.main()
