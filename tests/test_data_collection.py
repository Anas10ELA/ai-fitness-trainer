"""Focused checks for collection integrity and subject isolation."""
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from scripts import collect_exercise_media as media
from scripts.audit_exercise_collection import inspect_pose
from scripts.clip_form_pilot import assign_splits


class CollectionTests(unittest.TestCase):
    def test_remote_zip_range_and_crc(self):
        b = io.BytesIO()
        payload = bytes(range(256)) * 4096
        with zipfile.ZipFile(b,"w",compression=zipfile.ZIP_STORED) as z:
            z.writestr("Dataset Exercise-wise/squat/good/side/subject_001_squat_good_side.mp4", payload)
        archive = b.getvalue()
        with patch.object(media,"ZIP_SIZE",len(archive)), patch.object(media,"MENDELEY",{"squat":"squat"}):
            row = list(media.catalogue_mendeley(1,archive[-524288:]))[0]
        def ranged(url,limit,byte_range):
            a,e = map(int,byte_range.split("-"))
            return archive[a:e+1]
        with tempfile.TemporaryDirectory() as d, patch.object(media,"fetch",ranged):
            root = Path(d)
            with patch.object(media,"ROOT",root), patch.object(media,"STAGE",root/"stage"):
                media.download(row)
                self.assertEqual(next((root/"stage/raw/squat").glob("*.mp4")).read_bytes(),payload)
                row["id"] += "_bad"
                row["crc"] ^= 1
                with self.assertRaisesRegex(ValueError,"CRC mismatch"):
                    media.download(row)
                self.assertFalse((root/"stage/raw/squat"/(row["id"]+".mp4")).exists())

    def test_subject_alias_cannot_cross_test_boundary(self):
        def row(i,s,h):
            return dict(id=i,subject_group=s,sha256=h,exercise="squat",clip_form="good")
        rows = [row("a","mv:005","same"),row("b","mv:006","same"),row("c","mv:005","other")]
        assign_splits(rows)
        self.assertEqual({r["split"] for r in rows},{"test"})
        self.assertEqual(sum(r["eligible"] for r in rows),2)
        self.assertEqual(rows[0]["split_group"],rows[2]["split_group"])

    def test_conflicting_duplicate_labels_are_excluded(self):
        rows = [dict(id=str(i),subject_group="mv:005",sha256="same",exercise="squat",clip_form=q)
                for i,q in enumerate(("good","bad"))]
        assign_splits(rows)
        self.assertFalse(any(r["eligible"] for r in rows))

    def test_mismatched_labels_are_flagged_not_truncated(self):
        with tempfile.TemporaryDirectory() as d:
            p,l=Path(d)/"pose.npz",Path(d)/"label.npz"
            np.savez(p,keypoints=np.ones((12,17,2)),scores=np.ones((12,17)),frame_ids=np.arange(12))
            np.savez(l,frame_states=np.zeros(10),rep_starts=np.array([0]),rep_ends=np.array([9]))
            self.assertEqual(inspect_pose(p,l)[0],"inspect_labels")


if __name__ == "__main__":
    unittest.main()
