import unittest
from pathlib import Path

import numpy as np

from embkit.constraints import PathwayConstraintInfo
from embkit.pathway import (
    build_mask,
    build_feature_map_indices,
    extract_sif_interactions,
    feature_map_intersect,
)


class TestPathwayMask(unittest.TestCase):
    def test_build_sif_mask_filters_relation_and_indices(self):
        sif_path = Path(__file__).resolve().parents[1] / "data" / "sample_pathway.sif"

        sif_data = extract_sif_interactions(str(sif_path))


        src_index = {"TF1": 0, "TF2": 1}
        dst_index = {"G1": 0, "G2": 1, "G3": 2}

        mask = build_mask(
            sif_data,
            src_index,
            dst_index,
        )

        expected = np.array(
            [
                [1.0, 0.0],  # G1 <- TF1
                [0.0, 1.0],  # G2 <- TF2
                [1.0, 0.0],  # G3 <- TF1
            ],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(mask, expected)

    def test_intersect_drops_groups_missing_from_features(self):
        # A pathway file whose genes are absent from the matrix yields no groups,
        # which is what makes a constrained model fail loudly instead of silently.
        sif_path = Path(__file__).resolve().parents[1] / "data" / "sample_pathway.sif"
        sif_data = extract_sif_interactions(str(sif_path))

        isect = feature_map_intersect(sif_data, ["X1", "X2", "X3"])
        self.assertEqual(isect, {})
        feature_idx, group_idx = build_feature_map_indices(isect)
        self.assertEqual(len(feature_idx), 0)
        self.assertEqual(len(group_idx), 0)

        with self.assertRaises(ValueError):
            PathwayConstraintInfo("features-to-group", isect).gen_mask(3, 0)


if __name__ == "__main__":
    unittest.main()
