"""Regression checks for actual workflow mistakes caught during development."""
import unittest
import numpy as np
from aml.data import split_data


class ProtocolTests(unittest.TestCase):
    def test_random_and_track_splits_have_identical_class_sizes(self):
        # Two physical signs per class, thirty frames per sign.
        labels = np.repeat([0, 1], 60)
        tracks = np.array([f'{label}/{i // 30}' for label in [0, 1] for i in range(60)])
        _, track_valid, _ = split_data(labels, tracks, 41)
        _, random_valid, _ = split_data(labels, tracks, 41, track_safe=False)
        np.testing.assert_array_equal(np.bincount(labels[track_valid]), np.bincount(labels[random_valid]))

    def test_final_test_switch_does_not_change_training_protocol(self):
        from aml.workflow import training_protocol
        config = {'student_digits': '0041', 'mlp_epochs': 5, 'run_final_test': False}
        first = training_protocol(config)
        config['run_final_test'] = True
        self.assertEqual(first, training_protocol(config))


if __name__ == '__main__':
    unittest.main()
