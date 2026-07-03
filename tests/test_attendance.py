import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from attendance.attendance import AttendanceManager


class AttendanceManagerTests(unittest.TestCase):

    def test_red_confidence_is_ignored(self):
        manager = AttendanceManager(queries=None)

        self.assertEqual(manager.classify_confidence(0.49), "red")
        self.assertFalse(manager.should_count_confidence(0.49))

    def test_yellow_and_green_confidence_are_counted(self):
        manager = AttendanceManager(queries=None)

        self.assertEqual(manager.classify_confidence(0.50), "yellow")
        self.assertEqual(manager.classify_confidence(0.80), "yellow")
        self.assertEqual(manager.classify_confidence(0.81), "green")
        self.assertTrue(manager.should_count_confidence(0.50))
        self.assertTrue(manager.should_count_confidence(0.80))
        self.assertTrue(manager.should_count_confidence(0.81))


if __name__ == "__main__":
    unittest.main()
