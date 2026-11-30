import numpy as np
from voxel_engine import VoxelCanvas


def test_polygon_and_erase():
    v=VoxelCanvas()
    v.apply({'op':'polygon','part':'seat','plane':'xy','start':20,'end':21,'vertices':[[10,10],[20,10],[20,20],[10,20]]})
    assert v.parts['seat'][15,15,20]
    assert v.parts['seat'][15,15,21]
    assert not v.parts['seat'][15,15,22]
    v.apply({'op':'polygon','part':'seat','plane':'xy','start':20,'end':20,'vertices':[[10,10],[20,10],[20,20],[10,20]],'mode':'erase'})
    assert not v.parts['seat'][15,15,20]
    assert v.parts['seat'][15,15,21]


def test_brush_translate():
    v=VoxelCanvas()
    v.apply({'op':'brush','part':'wheel','points':[[10,10,10],[10,10,16]],'radius':2,'mode':'add'})
    assert v.parts['wheel'][10,10,13]
    v.apply({'op':'move','part':'wheel','delta':[4,0,0]})
    assert v.parts['wheel'][14,10,13]
    assert not v.parts['wheel'][10,10,13]


def test_export_keeps_solid_material_without_shell(tmp_path):
    import json
    v=VoxelCanvas()
    for k in (0,1):
        v.apply({'op':'polygon','part':f'part{k}','plane':'xy','start':5+k*2,'end':7+k*2,
                 'vertices':[[7,7],[17,7],[17,17],[7,17]]})
    result=v.export(tmp_path)
    assert result['parts']==2
    assert not list(tmp_path.glob('*ind*.npy'))
    with np.load(tmp_path/'dense_parts.npz') as d:
        assert d['names'].tolist()==['part0','part1']
        assert np.array_equal(d['volumes'], np.stack([v.parts['part0'], v.parts['part1']]))
    index=json.loads((tmp_path/'part_index.json').read_text())
    assert [e['voxels'] for e in index]==[363, 363]
    assert index[1]['overlap_with_earlier_parts']==121
    assert result['material_voxels']==605
