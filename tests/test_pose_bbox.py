"""The pose model must run on the person box we give it (POSEFIX-3).

MMPoseInferencer (mmpose 1.3.2) discarded the bboxes argument and ran its own
detector, so with a bystander in view the wrong person could be returned.
"""
from types import SimpleNamespace

import numpy as np

import pose as pose_module


def test_estimate_uses_the_given_box(monkeypatch):
    import mmpose.apis
    calls = []

    def fake_topdown(model, frame, bboxes, bbox_format):
        calls.append((model, bboxes.copy(), bbox_format))
        x1, y1, x2, y2 = bboxes[0]
        kp = np.tile([[(x1 + x2) / 2, (y1 + y2) / 2]], (17, 1))[None]      # a "person" at the box centre
        return [SimpleNamespace(pred_instances=SimpleNamespace(keypoints=kp, keypoint_scores=np.full((1, 17), .9)))]

    monkeypatch.setattr(mmpose.apis, 'inference_topdown', fake_topdown)
    est = object.__new__(pose_module.PoseEstimator)
    est._inferencer = SimpleNamespace(inferencer=SimpleNamespace(model='rtmpose'))
    est._dnn_net, est.score_threshold = None, .15
    frame = np.zeros((480, 640, 3), np.uint8)
    athlete = est.estimate_with_scores(frame, (300, 300, 600, 400))
    bystander = est.estimate_with_scores(frame, (50, 50, 150, 350))
    assert len(calls) == 2 and calls[0][0] == 'rtmpose' and calls[0][2] == 'xyxy'
    padded = est._pad_bbox_for_pose((300, 300, 600, 400), frame.shape)
    assert calls[0][1].tolist() == [list(map(float, padded))]                # the padded athlete box, not the frame
    assert athlete[0][0, 0] > 400 and bystander[0][0, 0] < 150               # different boxes, different people


def test_refine_keeps_the_locked_person_with_a_tight_box(tmp_path):
    """The athlete is locked at the start; a bigger bystander walks in later and must not be taken."""
    import cv2
    from scripts.extract_keypoints import KeypointExtractor
    video = tmp_path/'clip.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 15, (320, 240))
    for _ in range(40):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()

    class Detector:
        calls = 0
        def detect(self, frame):
            Detector.calls += 1
            athlete = (100 + Detector.calls % 3, 150, 220, 190)            # moves a little, tight box
            bystander = (10, 10, 90, 230)                                    # bigger; walks in after the lock (30 scan calls) + 10 frames
            return [athlete, bystander] if Detector.calls > 40 else [athlete]

    class Pose:
        boxes = []
        def estimate_with_scores(self, frame, bbox):
            Pose.boxes.append(tuple(bbox))
            return np.full((17, 2), 1.), np.full(17, .9)

    ex = object.__new__(KeypointExtractor)
    ex.detector, ex.pose, ex.skip, ex.smooth = Detector(), Pose(), 1, False
    out = ex.extract(str(video), refine=True)
    assert out is not None and len(Pose.boxes) == len(out['frame_ids'])
    assert all(b[0] >= 100 for b in Pose.boxes)                              # never the bystander
    assert len({b[0] for b in Pose.boxes}) > 1                               # follows the athlete's box per frame


def test_rtmdet_option_returns_person_boxes_largest_first():
    """detector='rtmdet' (tested on Penn Action, not used by default): persons only, above 0.5."""
    from scripts.extract_keypoints import RTMDetPersons

    class Instances:
        bboxes = np.array([[0, 0, 10, 10], [0, 0, 50, 40], [5, 5, 100, 100], [1, 1, 2, 2]], float)
        scores = np.array([.9, .8, .95, .3])
        labels = np.array([0, 0, 1, 0])          # the 100x100 box is not a person
        def cpu(self): return self
        def numpy(self): return self

    det = RTMDetPersons(lambda frame, return_datasamples: {'predictions': [SimpleNamespace(pred_instances=Instances())]})
    assert det.detect(np.zeros((10, 10, 3), np.uint8)) == [(0, 0, 50, 40), (0, 0, 10, 10)]
