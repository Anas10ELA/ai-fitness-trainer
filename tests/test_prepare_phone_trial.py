from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from scripts.prepare_phone_trial import prepare


class PhonePreparationTests(unittest.TestCase):
    def test_rotation_sampling_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source, output, checkpoint = folder/'input.mp4', folder/'output.mp4', folder/'model.bin'
            checkpoint.write_bytes(b'test-checkpoint-identity')
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 30., (96, 64))
            self.assertTrue(writer.isOpened())
            for index in range(7):
                writer.write(np.full((64, 96, 3), 20+index*20, np.uint8))
            writer.release()
            original = source.read_bytes()
            report = prepare(source, output, checkpoint, clockwise=True)
            self.assertEqual(report['dimensions'], (64, 96))
            self.assertEqual(report['output_frames'], 4)
            self.assertEqual(source.read_bytes(), original)
            with np.load(output.with_suffix('.npz')) as data:
                np.testing.assert_array_equal(data['source_rows'], [0, 2, 4, 6])
                self.assertTrue(np.all(data['effective_seconds'][data['source_rows']] <= data['grid_seconds']+1e-9))
            cap = cv2.VideoCapture(str(output))
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 4)
            cap.release()
            with self.assertRaises(ValueError):
                prepare(source, output, checkpoint)

    def test_refuses_non_mp4_output(self):
        with self.assertRaises(ValueError):
            prepare('unused.mp4', 'unused.avi', 'unused.pt')


if __name__ == '__main__':
    unittest.main()
