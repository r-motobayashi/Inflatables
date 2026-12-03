"""Requires a real pre-built MeshFEM Python module. No mocks or success-on-skip."""
import pathlib
import sys
import tempfile
import numpy as np
from test_cli import msh, read, run, successful_fixtures, verify_metadata

exe=pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, sys.argv[2])
import mesh
count=0

def check(output):
    global count
    data=verify_metadata(output)
    for part in data['parts']:
        if part['empty']:
            continue
        path=output/part['file']; v,f=read(path); v=np.array(v); f=np.array(f)
        for explicit in (False,True):
            actual=mesh.Mesh(str(path), embeddingDimension=3) if explicit else mesh.Mesh(str(path))
            av=np.asarray(actual.vertices()); af=np.asarray(actual.elements())
            is_2d = av.shape[1]==2
            if is_2d:
                assert np.max(np.abs(v[:,2]))<=1e-10
                av=np.column_stack((av,np.zeros(len(av))))
            assert np.array_equal(af,f), path
            np.testing.assert_allclose(av,v,rtol=0,atol=1e-10 if is_2d else 0)
            assert len(av)==len(v) and len(af)==len(f)
            count+=1

with tempfile.TemporaryDirectory() as tmp:
    root=pathlib.Path(tmp)
    for name,v,f,p,n in successful_fixtures():
        source=root/(name+'.msh'); source.write_text(msh(v,f)); output=root/name
        result=run(exe,source,output,p,n); assert result.returncode == 0, result.stderr
        check(output)
    if len(sys.argv)>3 and sys.argv[3]:
        source=pathlib.Path(sys.argv[3]); output=root/'real'
        # Fixed reproducible plane crossing the local part_sphere fixture.
        result=run(exe,source,output,(0,0,0),(1,0,0)); assert result.returncode == 0, result.stderr
        data=verify_metadata(output); assert all(not p['empty'] for p in data['parts'])
        check(output)
        print('Real fixture:',source,[(p['side'],len(p['source_face_index'])) for p in data['parts']])
print(f'MeshFEM integration: {count} actual mesh.Mesh loads passed (default and explicit 3D); module={mesh.__file__}')
