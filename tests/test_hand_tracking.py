"""Camera-free regression tests. Run: python -m unittest discover -s tests -v."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from gestures import GestureLatch, classify_gesture, front_facing_peace
from hand_tracking import AppError, HandTracks, ensure_model


def pose(extended=(True, True, True, True), thumb_open=True):
    p = np.zeros((21, 3))
    p[1:5] = [(-0.4, 0.3, 0), (-0.65, 0.55, 0),
              (-0.9, 0.8, 0), (-1.15, 1.05, 0)]
    if not thumb_open:
        p[3], p[4] = (-0.4, 0.9, 0), (-0.1, 1.0, 0)
    for x, mcp, straight in zip((-0.45, 0, 0.4, 0.75), (5, 9, 13, 17), extended):
        p[mcp] = (x, 1, 0)
        p[mcp + 1] = (x, 1.5, 0)
        p[mcp + 2] = (x, 1.85, 0) if straight else (x, 1.4, 0.3)
        p[mcp + 3] = (x, 2.2, 0) if straight else (x, 0.95, 0.25)
    return p


def ok_pose():
    p = pose()
    p[6:9] = [(-0.65, 1.45, 0), (-0.95, 1.35, 0), (-0.95, 1.08, 0)]
    p[3], p[4] = (-0.9, 0.8, 0), (-0.95, 1.05, 0)
    return p


class GestureTests(unittest.TestCase):
    def test_peace_with_folded_pinky_projecting_toward_wrist(self):
        fixture = Path(__file__).parent / 'fixtures' / 'peace_folded_pinky.json'
        sample = json.loads(fixture.read_text())
        self.assertEqual(classify_gesture(sample['world'], sample['image']), 'Peace sign')

    def test_iphone_clip_gestures_with_noisy_depth(self):
        fixture = Path(__file__).parent / 'fixtures' / 'iphone_gestures.json'
        for sample in json.loads(fixture.read_text()):
            with self.subTest(seconds=sample['seconds']):
                self.assertEqual(classify_gesture(sample['world'], sample['image']), sample['expected'])

    def test_supported_poses_survive_rotation_scale_and_reflection(self):
        examples = [(pose(), "Open palm"),
                    (pose((False,) * 4, False), "Closed fist"),
                    (pose((True, True, False, False), False), "Peace sign"),
                    (ok_pose(), "OK sign")]
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        for points, expected in examples:
            for transformed in (points, points @ rotation * 0.07 + 0.3,
                                points * [-1, 1, 1]):
                self.assertEqual(classify_gesture(transformed), expected)

    def test_ok_sign_survives_out_of_plane_rotation(self):
        for radians in (0.5, 1.2, 2.5):
            rotation = np.array([[1, 0, 0], [0, np.cos(radians), -np.sin(radians)],
                                 [0, np.sin(radians), np.cos(radians)]])
            self.assertEqual(classify_gesture(ok_pose() @ rotation), "OK sign")

    def test_ok_requires_contact_and_three_extended_fingers(self):
        separated = ok_pose()
        separated[4, 0] -= 0.35
        self.assertNotEqual(classify_gesture(separated), "OK sign")
        depth_separated = ok_pose()
        depth_separated[4, 2] += 1.2
        self.assertNotEqual(classify_gesture(depth_separated, depth_separated[:, :2]), "OK sign")
        for mcp in (9, 13, 17):
            folded = ok_pose()
            folded[mcp:mcp + 4] = pose((False,) * 4)[mcp:mcp + 4]
            self.assertNotEqual(classify_gesture(folded), "OK sign")
        straight_index = pose()
        straight_index[4] = straight_index[8]
        self.assertNotEqual(classify_gesture(straight_index), "OK sign")

    def test_ok_accepts_naturally_bent_raised_fingers(self):
        relaxed = ok_pose()
        for mcp in (9, 13, 17):
            x = relaxed[mcp, 0]
            relaxed[mcp + 2] = (x + 0.12, 1.75, 0)
            relaxed[mcp + 3] = (x + 0.35, 1.85, 0)
        # These bends fail the original open-palm 155-degree threshold.
        self.assertEqual(classify_gesture(relaxed), "OK sign")
        self.assertEqual(classify_gesture(relaxed * [-1, 1, 1]), "OK sign")

    def test_ok_frontal_loop_tolerates_noisy_tip_depth(self):
        visible = ok_pose()
        noisy = visible.copy()
        noisy[4, 2] = 0.45
        self.assertIsNone(classify_gesture(noisy))
        for radians in (0, 0.7, 2.1):
            rotation = np.array([[np.cos(radians), -np.sin(radians)],
                                 [np.sin(radians), np.cos(radians)]])
            image = visible[:, :2] @ rotation * 160 + 300
            self.assertEqual(classify_gesture(noisy, image), "OK sign")
        self.assertNotEqual(classify_gesture(noisy, visible[:, :2] * [0.1, 1]), "OK sign")
        self.assertNotEqual(classify_gesture(noisy, np.full((21, 2), np.nan)), "OK sign")
        self.assertNotEqual(classify_gesture(noisy, np.zeros((21, 2))), "OK sign")

    def test_recorded_palm_facing_ok_with_incorrect_fingertip_depth(self):
        fixture = Path(__file__).parent / "fixtures" / "palm_facing_ok.json"
        sample = json.loads(fixture.read_text())
        world, image = np.array(sample['world']), np.array(sample['image'])
        for radians in (0, 0.8, np.pi):
            rotation = np.array([[np.cos(radians), -np.sin(radians)],
                                 [np.sin(radians), np.cos(radians)]])
            for mirror in (1, -1):
                transformed = image * [mirror, 1] @ rotation * 180 + 300
                self.assertEqual(classify_gesture(world, transformed), "OK sign")
        # A thumb pulled away should stop qualifying even when the other
        # landmarks still describe the captured OK posture.
        separated = image.copy()
        separated[4] += [0.6, 0]
        self.assertNotEqual(classify_gesture(world, separated), "OK sign")

    def test_ok_uses_existing_label_confirmation(self):
        latch = GestureLatch()
        candidate = classify_gesture(ok_pose())
        self.assertIsNone(latch.update(candidate, 1.0))
        self.assertEqual(latch.update(candidate, 1.17), "OK sign")
        self.assertEqual(latch.update(None, 1.25), "OK sign")
        self.assertIsNone(latch.update(None, 1.6))

    def test_unsupported_and_degenerate_poses(self):
        self.assertIsNone(classify_gesture(pose((True, False, False, False), False)))
        self.assertIsNone(classify_gesture(pose((False,) * 4, True)))  # Thumbs up.
        self.assertIsNone(classify_gesture(np.zeros((21, 3))))
        self.assertIsNone(classify_gesture(np.full((21, 3), np.nan)))
        self.assertIsNone(classify_gesture(np.zeros((20, 3))))

    def test_confirmation_ambiguity_and_release(self):
        latch = GestureLatch()
        self.assertIsNone(latch.update("Open palm", 10))
        self.assertEqual(latch.update("Open palm", 10.17), "Open palm")
        self.assertEqual(latch.update("Peace sign", 10.20), "Open palm")
        self.assertEqual(latch.update(None, 10.25), "Open palm")
        self.assertIsNone(latch.update(None, 10.6))
        self.assertIsNone(latch.update("Closed fist", 10.7))
        self.assertEqual(latch.update("Closed fist", 10.9), "Closed fist")

    def test_frontal_peace_with_unreliable_world_depth(self):
        visible = pose((True, True, False, False), False)
        noisy = visible.copy()
        # Depth errors bend otherwise straight index/middle fingers and make
        # occluded curled fingertips appear farther from the wrist.
        noisy[[8, 12], 2] = 0.8
        noisy[[16, 20], 2] = 1.2
        self.assertIsNone(classify_gesture(noisy))
        for radians in (0, 0.8, 2.1):
            rotation = np.array([[np.cos(radians), -np.sin(radians)],
                                 [np.sin(radians), np.cos(radians)]])
            for mirror in (1, -1):
                image = (visible[:, :2] * [mirror, 1]) @ rotation * 150 + 300
                self.assertEqual(classify_gesture(noisy, image), "Peace sign")

    def test_frontal_fallback_rejects_other_finger_patterns(self):
        for fingers in ((True, True, True, True), (False,) * 4,
                        (True, False, False, False), (True, True, True, False),
                        (True, True, False, True)):
            self.assertFalse(front_facing_peace(pose(fingers, False)[:, :2]))
        peace = pose((True, True, False, False), False)[:, :2]
        self.assertFalse(front_facing_peace(peace * [0.1, 1]))  # Edge-on palm.
        self.assertFalse(front_facing_peace(np.zeros((21, 2))))
        self.assertFalse(front_facing_peace(np.full((21, 2), np.nan)))
        self.assertFalse(front_facing_peace(np.zeros((20, 2))))


class PipelineTests(unittest.TestCase):

    def test_hand_states_follow_positions_when_result_order_changes(self):
        tracks = HandTracks()
        left, right = pose() * 0.1 + 0.2, pose() * 0.1 + 0.6
        a, b = tracks.update([left, right], 1.0)
        a.gesture.label, b.gesture.label = "Open palm", "Closed fist"
        b2, a2 = tracks.update([right + 0.01, left + 0.01], 1.03)
        self.assertIs(a, a2)
        self.assertIs(b, b2)
        self.assertEqual(a2.gesture.label, "Open palm")
        tracks.update([], 1.4)
        new = tracks.update([left], 1.5)[0]
        self.assertIsNone(new.gesture.label)



    def test_invalid_model_is_rejected_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.task"
            path.write_text("not a model")
            with self.assertRaisesRegex(AppError, "Invalid model"):
                ensure_model(path)

    def test_failed_download_leaves_no_partial_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hand.task"
            with patch("urllib.request.urlopen", side_effect=OSError("offline")):
                with self.assertRaisesRegex(AppError, "Could not download"):
                    ensure_model(path)
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
