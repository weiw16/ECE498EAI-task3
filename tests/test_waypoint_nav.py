import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

from examples.waypoint_nav import Strategy, project
from nav.core import Decision, Feedback, Observation


class WaypointTests(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, V3_H="3", V3_MODE="adaptive"):
            self.s = Strategy()
        self.s.reset()
        self.obs = Observation("navigate to the Cup in the room", None, None, np.ones((100,100)))
        self.client = Mock()
        self.client.generate.return_value = "[]"

    def test_projection_after_turn(self):
        self.assertEqual(project((1,0), 1, 0.5, 1.0), (1.25, -0.5))

    def test_waypoint_prefix(self):
        self.s.target = (0, 4)
        self.s.confidence = 0.2
        self.s.plan()
        self.assertEqual(self.s.waypoint, (0,3))
        self.assertEqual(len(self.s.route), 3)

    def test_blocked_invalidates_route(self):
        self.s.target = (0, 4)
        self.s.confidence = 0.2
        self.s.plan()
        self.s.advance([Decision("FORWARD", Feedback("blocked"))])
        self.assertFalse(self.s.route)
        self.assertEqual(self.s.cell, (0,0))
        self.s.plan()
        self.assertNotEqual(self.s.route[0][0], "FORWARD")

    def test_duplicate_position_cannot_confirm(self):
        self.s.samples.extend([((0,0.6), 0.1, (0,0), 0)] * 3)
        self.assertNotEqual(self.s.act(self.obs, [], self.client), "STOP")
        self.assertEqual(self.s.support, 1)

    def test_supported_stop(self):
        for z in [-1,0]:
            self.s.samples.append(((0,0.7),0.2,(0,z),0))
        self.assertEqual(self.s.act(self.obs, [], self.client), "STOP")

    def test_stale_evidence(self):
        self.s.samples.append(((0,1),0.2,(0,0),0))
        self.s.step = 16
        self.s.locate()
        self.assertIsNone(self.s.target)

    def test_adaptive_skip(self):
        self.s.target = (0, 3)
        for z in [-1,0]:
            self.s.samples.append((self.s.target,0.2,(0,z),0))
        self.s.locate()
        self.s.plan()
        self.s.route.popleft()
        self.s.act(self.obs, [Decision("FORWARD", Feedback("ok"))], self.client)
        self.client.generate.assert_not_called()

    def test_dense_queries_every_view(self):
        self.s.mode = "dense"
        self.s.act(self.obs, [], self.client)
        self.s.act(self.obs, [], self.client)
        self.assertEqual(self.client.generate.call_count, 2)

    def test_no_map_and_reset(self):
        self.s.mode = "no_map"
        self.s.map_depth(self.obs.depth, 42)
        self.assertFalse(self.s.obstacles)
        self.s.mode = "adaptive"
        self.s.map_depth(self.obs.depth, 42)
        self.assertTrue(self.s.obstacles)
        self.s.reset()
        self.assertFalse(self.s.obstacles)
