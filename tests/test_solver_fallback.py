import unittest

import numpy as np

from ArcAgent import ArcAgent
from ArcData import ArcData
from ArcProblem import ArcProblem
from ArcSet import ArcSet


class SolverFallbackTests(unittest.TestCase):
    def predict(self, train_input, train_output, test_input):
        training = ArcSet(ArcData(train_input), ArcData(train_output))
        test = ArcSet(ArcData(test_input))
        problem = ArcProblem("synthetic", [training], test)
        return ArcAgent().make_predictions(problem)

    def assert_identity_fallback(self, predictions, test_input):
        self.assertGreaterEqual(len(predictions), 1)
        self.assertLessEqual(len(predictions), 3)
        for prediction in predictions:
            self.assertIsInstance(prediction, np.ndarray)
            self.assertEqual(prediction.ndim, 2)
            self.assertGreater(prediction.size, 0)
        np.testing.assert_array_equal(predictions[0], test_input)

    def test_overlay_without_usable_pivot_falls_back(self):
        train_input = [[3, 0, 2, 0, 4], [0, 3, 2, 0, 0]]
        train_output = [[1, 1], [0, 1]]
        test_inputs = {
            "missing pivot": [[3, 0, 0, 0, 4], [0, 3, 0, 0, 0]],
            "pivot with no halves": [[2], [2]],
        }

        for case, test_input in test_inputs.items():
            with self.subTest(case=case):
                predictions = self.predict(train_input, train_output, test_input)
                self.assert_identity_fallback(predictions, test_input)

    def test_overlay_with_pivot_still_applies(self):
        train_input = [[3, 0, 2, 0, 4], [0, 3, 2, 0, 0]]
        train_output = [[1, 1], [0, 1]]
        test_input = [[0, 4, 2, 1, 0], [0, 0, 2, 0, 1]]

        predictions = self.predict(train_input, train_output, test_input)

        self.assertEqual(len(predictions), 1)
        np.testing.assert_array_equal(predictions[0], [[1, 1], [0, 1]])

    def test_xor_with_odd_height_falls_back(self):
        train_input = [[1, 0, 0], [0, 3, 0], [0, 0, 1], [0, 3, 0]]
        train_output = [[6, 0, 6], [0, 0, 0]]
        test_inputs = {
            "unequal halves": [[1, 0, 0], [0, 3, 0], [0, 0, 0], [0, 0, 1], [0, 3, 0]],
            "broadcastable halves": [[1, 0, 0], [0, 0, 1], [0, 3, 0]],
        }

        for case, test_input in test_inputs.items():
            with self.subTest(case=case):
                predictions = self.predict(train_input, train_output, test_input)
                self.assert_identity_fallback(predictions, test_input)

    def test_xor_with_even_height_still_applies(self):
        train_input = [[1, 0, 0], [0, 3, 0], [0, 0, 1], [0, 3, 0]]
        train_output = [[6, 0, 6], [0, 0, 0]]
        test_input = [[1, 1, 0], [0, 0, 3], [0, 1, 0], [3, 0, 0]]

        predictions = self.predict(train_input, train_output, test_input)

        self.assertEqual(len(predictions), 1)
        np.testing.assert_array_equal(predictions[0], [[6, 0, 0], [6, 0, 6]])
