"""Regression tests for fabrication polygon repair and tab placement."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import shapely
from shapely.geometry import Polygon, box
from shapely.errors import GEOSException

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
import utils
import fabrication


class PolygonUnionTests(unittest.TestCase):
    def test_valid_union_preserves_hole_and_disconnected_tab(self):
        ring = box(0, 0, 10, 10).difference(box(2, 2, 4, 4))
        tab = box(20, 0, 21, 1)
        with warnings.catch_warnings(record=True) as messages:
            result = utils.unionPolygons([ring, tab])
        self.assertFalse(messages)
        self.assertTrue(result.equals(shapely.union_all([ring, tab])))
        self.assertEqual(sum(len(p.interiors) for p in result.geoms), 1)

    def test_invalid_polygon_repair_keeps_both_lobes(self):
        bowtie = Polygon([(0, 0), (2, 2), (0, 2), (2, 0), (0, 0)])
        with self.assertWarnsRegex(RuntimeWarning, 'repaired input 0'):
            result = utils.unionPolygons([bowtie])
        self.assertTrue(result.is_valid)
        self.assertEqual(result.geom_type, 'MultiPolygon')
        self.assertAlmostEqual(result.area, 2)

    def test_precision_retry_on_overlay_error(self):
        ring = box(0, 0, 10, 10).difference(box(2, 2, 4, 4))
        tab = box(9, 4, 12, 6)
        expected = shapely.union_all([ring, tab])
        with patch.object(shapely.ops, 'unary_union', side_effect=GEOSException('free hole')):
            with self.assertWarnsRegex(RuntimeWarning, 'coordinate grid'):
                result = utils.unionPolygons([ring, tab], context='test tabs')
        self.assertTrue(result.is_valid)
        self.assertLess(result.symmetric_difference(expected).area, 1e-8)
        self.assertEqual(len(result.interiors), 1)

    def test_invalid_and_collapsed_inputs_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            utils.unionPolygons([Polygon([(0, 0), (1, 0), (0, np.inf)])])
        with self.assertRaisesRegex(ValueError, 'no usable polygon area'):
            utils.unionPolygons([Polygon([(0, 0), (1, 0), (2, 0)])])
        with self.assertRaisesRegex(ValueError, 'no polygons'):
            utils.unionPolygons([])

    def test_precision_must_not_remove_small_component(self):
        with patch.object(shapely.ops, 'unary_union', side_effect=GEOSException('free hole')):
            with self.assertRaises(ValueError):
                utils.unionPolygons([box(0, 0, 100, 100), box(101, 0, 101+1e-12, 1e-12)])


class TabGeometryTests(unittest.TestCase):
    def curves(self):
        boundary = np.array([[0., 0.], [0., 20.], [20., 20.], [20., 0.], [0., 0.]])
        inlet = np.array([[0., 9.9], [0., 10.1]])
        tabs = np.array([[8., 20.], [9., 20.], [20., 9.], [20., 8.]])
        return [boundary, inlet, tabs]

    def test_tab_air_channel_keeps_cut_outline(self):
        outputs = []
        for tab_air_channel in (False, True):
            with patch.object(fabrication, 'write_polylines') as write:
                fabrication.write_design_file(None, self.curves(), 1, 2, 1,
                                              tabAirChannel=tab_air_channel, fuseSeamWidth=0.3)
            curves = write.call_args.args[1]
            self.assertTrue(all(np.isfinite(p).all() for p in fabrication.flatten(curves)))
            outputs.append(curves)
        np.testing.assert_allclose(outputs[0][-1], outputs[1][-1])

    def test_zero_length_tab_edge_is_rejected(self):
        curves = self.curves()
        curves[-1][1] = curves[-1][0]
        with self.assertRaisesRegex(ValueError, 'Zero-length'):
            fabrication.write_design_file(None, curves, 1, 2, 1)


if __name__ == '__main__':
    unittest.main()
