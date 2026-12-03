"""Run in a separate process: checks the native harmonic binding and SVG export."""
import argparse
import os
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true', help='Test SVG output without notebook or video modules')
    if parser.parse_args().headless:
        os.environ['MPLBACKEND'] = 'Agg'
        # Simulate missing optional dependencies even when the local notebook has them installed.
        for name in ('pythreejs', 'ipywidgets', 'tri_mesh_viewer', 'video_writer'):
            sys.modules[name] = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
import MeshFEM
import mesh
import parametrization
import fabrication


def check_harmonic(m):
    boundary = m.boundaryVertices()
    positions = m.vertices()[boundary]
    for data in (positions, np.asfortranarray(positions), positions[:, :2]):
        original = data.copy()
        result = parametrization.harmonic(m, data)
        assert result.shape == (m.numVertices(), data.shape[1])
        assert np.isfinite(result).all()
        np.testing.assert_allclose(result[boundary], data)
        np.testing.assert_array_equal(data, original)
    for bad in (positions[:-1], positions.ravel(), np.full_like(positions, np.nan)):
        try:
            parametrization.harmonic(m, bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid boundary data was accepted')


if __name__ == '__main__':
    v = np.array([[0., 0, 0], [20., 0, 0], [20., 20, 0], [0., 20, 0], [10., 10, 0]])
    f = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    target_v = v.copy()
    target_v[-1, 2] = 2
    target = mesh.Mesh(target_v, f)
    check_harmonic(target)
    print('Small mesh harmonic: PASS', flush=True)
    check_harmonic(mesh.Mesh(str(ROOT / 'examples' / 'lilium.msh')))
    print('Lilium harmonic: PASS', flush=True)
    design = mesh.Mesh(v, f, embeddingDimension=3)
    with tempfile.TemporaryDirectory(prefix='fabrication-check-') as tmp:
        for tab_air_channel in (False, True):
            prefix = f'tabs_{tab_air_channel}'
            fabrication.writeFabricationData(
                tmp, design, design, [True, True, True, True, False], target, v[:, :2],
                scale=1.15, numTabs=4, channelMargin=2, tabMargin=1,
                tabWidth=3, tabHeight=4, fuseSeamWidth=0.3, inletScale=1,
                smartOuterChannel=False, tabAirChannel=tab_air_channel,
                flipped=False, filePrefix=prefix, lineColor='#ff0000')
            for name in ('opt.wall_boundaries', 'orig.wall_boundaries', 'mapped_wall_boundaries'):
                path = Path(tmp) / f'{prefix}.{name}.svg'
                ET.parse(path)
                assert path.stat().st_size > 0
    print('Full miniature fabrication export, tabAirChannel False/True: PASS', flush=True)
