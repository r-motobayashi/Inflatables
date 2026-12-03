"""Black-box CLI, strict format rejection and metadata invariants (standard library only)."""
import itertools
import json
import math
import pathlib
import struct
import subprocess
import sys
import tempfile


def msh(vertices, faces):
    return ('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n' + str(len(vertices)) + '\n' +
            ''.join(f'{i+1} ' + ' '.join(format(x, '.17g') for x in v) + '\n' for i, v in enumerate(vertices)) +
            '$EndNodes\n$Elements\n' + str(len(faces)) + '\n' +
            ''.join(f'{i+1} 2 0 ' + ' '.join(str(x+1) for x in f) + '\n' for i, f in enumerate(faces)) + '$EndElements\n')


def binary_msh(vertices, faces, endian="<", newline=b"\n"):
    """Independent wire-format fixture, one tagged block per triangle."""
    data = b"$MeshFormat" + newline + b"2.2 1 8" + newline
    data += struct.pack(endian + "i", 1) + newline + b"$EndMeshFormat" + newline
    data += b"$Nodes" + newline + str(len(vertices)).encode() + newline
    for index, vertex in enumerate(vertices, 1):
        data += struct.pack(endian + "i3d", index, *vertex)
    data += newline + b"$EndNodes" + newline + b"$Elements" + newline + str(len(faces)).encode() + newline
    for index, face in enumerate(faces, 1):
        tags = [-5, 12] if index % 2 else []
        data += struct.pack(endian + "3i", 2, 1, len(tags))
        values = [index, *tags, *(v+1 for v in face)]
        data += struct.pack(endian + str(len(values)) + "i", *values)
    return data + newline + b"$EndElements" + newline


def verify_binary(exe, root):
    for name, vertices, faces, point, normal in successful_fixtures():
        reference = root / name
        for endian in ("<", ">"):
            source = root / (name + ('_le' if endian == '<' else '_be') + '.msh')
            source.write_bytes(binary_msh(vertices, faces, endian))
            output = source.with_suffix('')
            result = run(exe, source, output, point, normal)
            assert result.returncode == 0, result.stderr
            data = verify_metadata(output)
            original = json.loads((reference / 'cut_metadata.json').read_text())
            data.pop('input'); original.pop('input')
            assert data == original, name
            for path in reference.glob('*.msh'):
                assert path.read_bytes() == (output / path.name).read_bytes(), name
    vertices = [(-1,0,0),(1,0,0),(0,1,0)]
    valid = binary_msh(vertices, [(0,1,2)])
    nodes = valid.index(b'$Nodes\n3\n') + len(b'$Nodes\n3\n')
    elements = valid.index(b'$Elements\n1\n') + len(b'$Elements\n1\n')
    def replaced(offset, data):
        return valid[:offset] + data + valid[offset+len(data):]
    malformed = [valid[:nodes+12], valid[:elements+15], valid[:-5],
        replaced(valid.index(b'2.2 1 8\n')+8, struct.pack('<i', 7)),
        replaced(nodes, struct.pack('<i', 9)),
        replaced(nodes+4, struct.pack('<d', float('nan'))),
        replaced(elements, struct.pack('<i', 4)),
        replaced(elements+4, struct.pack('<i', 0)),
        replaced(elements+4, struct.pack('<i', 2)),
        replaced(elements+8, struct.pack('<i', -1)),
        replaced(elements+12, struct.pack('<i', 2)),
        replaced(elements+24, struct.pack('<i', 99)),
        valid+b'$NodeData\n']
    for i, payload in enumerate(malformed):
        source=root/f'binary_bad_{i}.msh';source.write_bytes(payload)
        output=root/f'binary_bad_{i}'
        result=run(exe,source,output)
        assert result.returncode != 0 and result.stderr and not output.exists(), i
    source=root/'binary_crlf.msh';source.write_bytes(binary_msh(vertices,[(0,1,2)],newline=b'\r\n'))
    assert run(exe,source,root/'binary_crlf').returncode == 0


def read(path):
    lines = path.read_text().splitlines()
    n = int(lines[4]); vertices = [list(map(float, line.split()[1:])) for line in lines[5:5+n]]
    start = 8+n; count = int(lines[7+n])
    faces = [list(map(lambda x: int(x)-1, line.split()[3:])) for line in lines[start:start+count]]
    assert len(vertices) == n and len(faces) == count
    return vertices, faces


def run(exe, source, output, point=(0,0,0), normal=(1,0,0), extra=()):
    return subprocess.run([str(exe), '--input', str(source), '--output-dir', str(output), '--point',
                           *map(str, point), '--normal', *map(str, normal), *extra], capture_output=True, text=True)


def verify_metadata(output):
    data = json.loads((output/'cut_metadata.json').read_text())
    assert data['schema_version'] in (1, 2) and data['index_base'] == 0
    pool = data['vertices']; parts = {p['side']: p for p in data['parts']}
    for part in parts.values():
        if part['empty']:
            assert part['file'] is None and not part['local_to_global'] and not part['source_face_index']
            assert not (output/(part['side']+'.msh')).exists()
            continue
        vertices, faces = read(output/part['file'])
        if data['schema_version'] == 2:
            assert faces == part['face_vertices']
        assert len(vertices) == len(part['local_to_global']) and len(faces) == len(part['source_face_index'])
        assert {i for f in faces for i in f} == set(range(len(vertices)))
        assert vertices == [pool[g]['position'] for g in part['local_to_global']]
        boundary = {}
        for face in faces:
            for a, b in zip(face, face[1:]+face[:1]):
                boundary.setdefault(tuple(sorted((a,b))), []).append((a,b))
        boundary = {e: inc[0] for e, inc in boundary.items() if len(inc)==1}
        recorded = {tuple(sorted(b[part['side']+'_edge'])) for b in data['cut_boundary']}
        recorded |= {tuple(sorted(b['local_edge'])) for b in data['original_boundary'] if b['side']==part['side']}
        assert set(boundary) == recorded
        for item in data['cut_boundary']:
            edge = tuple(item[part['side']+'_edge'])
            assert boundary[tuple(sorted(edge))] == edge
    for edge in data['cut_boundary']:
        a = [parts['positive']['local_to_global'][i] for i in edge['positive_edge']]
        b = [parts['negative']['local_to_global'][i] for i in edge['negative_edge']]
        assert a == b[::-1] and sorted(a) == edge['global_vertices']
    return data


def successful_fixtures():
    for signs in itertools.product((-1, 0, 1), repeat=3):
        if signs == (0,0,0):
            continue
        yield 'sign_'+''.join(str(x) for x in signs), [(0,0,signs[0]),(2,0,signs[1]),(0,2,signs[2])], [(0,1,2)], (0,0,0), (0,0,1)
    yield 'flat', [(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0)], [(0,1,2),(0,2,3)], (0,0,0), (1,0,0)
    oct_v=[(1,0,0),(0,1,0),(-1,0,0),(0,-1,0),(0,0,1),(0,0,-1)]
    oct_f=[(0,1,4),(1,2,4),(2,3,4),(3,0,4),(1,0,5),(2,1,5),(3,2,5),(0,3,5)]
    for name,z in [('octahedron',.2),('tangent',1),('disjoint',5)]:
        yield name,oct_v,oct_f,(0,0,z),(0,0,1)
    for name,z in [('on_edge_cut',-1),('on_edge_contact',1)]:
        yield name,[(0,0,0),(1,0,0),(0,1,1),(0,-1,z)],[(0,1,2),(1,0,3)],(0,0,0),(0,0,1)
    yield 'components',[(0,0,1),(1,0,1),(0,1,1),(3,0,1),(4,0,1),(3,1,1)],[(0,1,2),(3,4,5)],(0,0,0),(0,0,1)


def verify_qem_flip(exe, root, point, normal, raw):
    mode = ('--repair-method', 'qem-flip')
    for name, extra in [('qem', ()), ('qem_exact_seam', ('--repair-boundary-tolerance', '0'))]:
        result = run(exe, root/'octahedron.msh', root/name, point, normal, mode + extra)
        assert result.returncode == 0, result.stderr
        data = verify_metadata(root/name)
        repair = data['diagnostics']['boundary_repair']
        assert len(raw['cut_boundary']) - len(data['cut_boundary']) == repair['shared_edge_collapses']
        if extra:
            assert [e['global_vertices'] for e in data['cut_boundary']] == [
                e['global_vertices'] for e in raw['cut_boundary']]
            assert any(d['outcome'] == 'boundary_tolerance' for d in repair['decisions'])
        else:
            assert 0 < repair['max_boundary_deviation'] <= repair['boundary_tolerance']
            accepted = [d for d in repair['decisions']
                        if d['operation'] == 'shared_collapse' and d['outcome'] == 'accepted']
            assert len(accepted) == repair['shared_edge_collapses'] > 0
            for d in accepted:
                assert all(math.isfinite(x) and x >= 0 for x in d['qem_cost'])
                assert all(after > before for before, after in zip(d['min_angle_before_deg'], d['min_angle_after_deg']))

    # Only the positive side has a quadrilateral. Its better diagonal
    # changes the 3D surface slightly, so a zero tolerance must reject it.
    source = root/'warped_quad.msh'
    source.write_text(msh([(0,0,0),(3,0,.01),(3,1,0),(0,2,0),(-2,1,0)],
                          [(0,1,3),(1,2,3),(0,3,4)]))
    exact, flipped = root/'warped_exact', root/'warped_flipped'
    for path, extra in [(exact, ('--repair-flip-tolerance','0')), (flipped, ())]:
        result = run(exe, source, path, extra=mode + extra)
        assert result.returncode == 0, result.stderr
    before, after = verify_metadata(exact), verify_metadata(flipped)
    assert before['schema_version'] == 1 and after['schema_version'] == 2
    assert before['cut_boundary'] == after['cut_boundary']
    assert (exact/'negative.msh').read_bytes() == (flipped/'negative.msh').read_bytes()
    v_before, f_before = read(exact/'positive.msh')
    v_after, f_after = read(flipped/'positive.msh')
    assert v_before == v_after and len(f_before) == len(f_after) == 2
    assert all({1, 3}.issubset(f) for f in f_before) and all({0, 2}.issubset(f) for f in f_after)
    assert after['parts'][0]['source_face_index'] == [-1, -1]
    repair = after['diagnostics']['boundary_repair']
    assert repair['positive']['edge_flips'] == 1
    assert repair['positive']['min_angle_after_deg'] > repair['positive']['min_angle_after_collapses_deg']
    assert 0 < repair['max_flip_deviation'] <= repair['flip_tolerance']
    assert any(d['outcome'] == 'surface_tolerance' for d in before['diagnostics']['boundary_repair']['decisions'])


def main():
    exe = pathlib.Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for name,v,f,p,n in successful_fixtures():
            source=root/(name+'.msh'); source.write_text(msh(v,f)); output=root/name
            result=run(exe,source,output,p,n); assert result.returncode == 0, result.stderr
            verify_metadata(output)
        verify_binary(exe, root)
        point, normal = (1, 0, -0.001), (0.1, 0.2, 1)
        raw, repaired = root/'repair_off', root/'repair_on'
        for directory, flags in [(raw, ('--no-repair',)), (repaired, ())]:
            result = run(exe, root/'octahedron.msh', directory, point, normal, flags)
            assert result.returncode == 0, result.stderr
        before, after = verify_metadata(raw), verify_metadata(repaired)
        repair = after['diagnostics']['boundary_repair']
        assert before['schema_version'] == 1 and after['schema_version'] == 2
        assert repair['shared_edge_collapses'] > 0
        assert len(before['cut_boundary']) - len(after['cut_boundary']) == repair['shared_edge_collapses']
        for side in ('positive', 'negative'):
            assert repair[side]['min_angle_after_deg'] > repair[side]['min_angle_before_deg']
        assert not after['diagnostics']['validation']['per_source_area']
        verify_qem_flip(exe, root, point, normal, before)
        source=root/'valid.msh'; valid=msh([(-1,0,0),(1,0,0),(0,1,0)],[(0,1,2)]); source.write_text(valid)
        malformed = {
            'version': valid.replace('2.2 0 8','4.1 0 8'), 'binary':valid.replace('2.2 0 8','2.2 1 8'),
            'size':valid.replace('2.2 0 8','2.2 0 4'),
            'node_id':valid.replace('2 1 0 0','5 1 0 0'), 'duplicate_node_id':valid.replace('2 1 0 0','1 1 0 0'),
            'element_id':valid.replace('1 2 0 1 2 3','2 2 0 1 2 3'),
            'duplicate_element_id':valid.replace('$Elements\n1\n1 2 0 1 2 3','$Elements\n2\n1 2 0 1 2 3\n1 2 0 1 2 3'),
            'reference':valid.replace('1 2 0 1 2 3','1 2 0 1 2 4'),
            'tags':valid.replace('1 2 0 1 2 3','1 2 2 bad 1 1 2 3'),
            'short_tags':valid.replace('1 2 0 1 2 3','1 2 3 7 1 2 3'),
            'negative_tags':valid.replace('1 2 0 1 2 3','1 2 -1 1 2 3'),
            'node_count':valid.replace('$Nodes\n3','$Nodes\n4'),
            'face_count':valid.replace('$Elements\n1','$Elements\n2'),
            'nan':valid.replace('1 -1 0 0','1 nan 0 0'), 'inf':valid.replace('1 -1 0 0','1 inf 0 0'),
            'empty_nodes':valid.replace('$Nodes\n3','$Nodes\n0'), 'empty_faces':valid.replace('$Elements\n1','$Elements\n0'),
            'missing':valid.replace('$EndNodes\n',''), 'extra':valid+'$NodeData\n',
            'extra_early':valid.replace('$Nodes','$PhysicalNames\n0\n$EndPhysicalNames\n$Nodes'),
            'extra_field':valid.replace('1 -1 0 0','1 -1 0 0 5'),
            'repeated':valid.replace('1 2 0 1 2 3','1 2 0 1 1 3'),
            'mixed': valid.replace('$Elements\n1\n1 2 0 1 2 3','$Elements\n2\n1 2 0 1 2 3\n2 1 0 1 2'),
        }
        for t in (1,3,4,9,15): malformed['type_'+str(t)]=valid.replace('1 2 0 1 2 3',f'1 {t} 0 1 2 3')
        for name,text in malformed.items():
            bad=root/('bad_'+name+'.msh'); bad.write_text(text); output=root/('bad_'+name)
            result=run(exe,bad,output)
            assert result.returncode != 0 and result.stderr and not output.exists(), name
        tagged=root/'tags.msh'; tagged.write_text(valid.replace('1 2 0 1 2 3','1 2 3 -5 12 0 1 2 3'))
        assert run(exe,tagged,root/'tags').returncode == 0
        for i,extra in enumerate([('--epsilon','0'),('--epsilon','-1'),('--epsilon','nan'),('--epsilon','inf'),('--wat',),('--input','x'),
                                  ('--repair-method','qem'), ('--no-repair','--repair-method','qem-flip'),
                                  ('--repair-boundary-tolerance','0'),
                                  ('--repair-method','qem-flip','--repair-flip-tolerance','-1')]):
            output=root/f'args_{i}'; assert run(exe,source,output,extra=extra).returncode != 0 and not output.exists()
        assert run(exe,source,root/'zero',normal=(0,0,0)).returncode != 0
        # Refuse an existing directory, including an empty directory and symlink.
        existing=root/'existing'; existing.mkdir(); sentinel=existing/'sentinel'; sentinel.write_text('keep')
        assert run(exe,source,existing).returncode != 0 and sentinel.read_text() == 'keep'
        empty=root/'empty'; empty.mkdir(); assert run(exe,source,empty).returncode != 0
        link=root/'link'; link.symlink_to(existing); assert run(exe,source,link).returncode != 0
        # Identical invocations produce byte-identical MSH and JSON.
        assert run(exe,source,root/'repeat1').returncode == 0
        assert run(exe,source,root/'repeat2').returncode == 0
        for p in (root/'repeat1').iterdir(): assert p.read_bytes() == (root/'repeat2'/p.name).read_bytes()
        # Competing writers publish one whole result without overwriting.
        cmd=[str(exe),'--input',str(source),'--output-dir',str(root/'race'),'--point','0','0','0','--normal','1','0','0']
        procs=[subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE) for _ in range(2)]
        for p in procs: p.communicate()
        assert sorted(p.returncode for p in procs)==[0,1]; verify_metadata(root/'race')
        assert not list(root.glob('.mesh-plane-cut-*'))
        assert subprocess.run([str(exe),'--help'],capture_output=True).returncode == 0
        print(f'CLI: {len(list(successful_fixtures()))} successful fixtures, {len(malformed)} malformed files, metadata, no-overwrite, concurrent publication passed')

if __name__ == '__main__': main()
