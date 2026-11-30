import numpy as np

def test_material_labels_keep_agent_ownership():
    from connected_part_labels import material_labels
    volumes = np.zeros((2, 64, 64, 64), bool)
    volumes[0, 10:20, 10:14, 10:14] = True      # thick block
    volumes[1, 18:30, 11:13, 11:13] = True      # thin rod overlapping the block
    added = np.array([[30, 11, 11], [40, 40, 40]])  # refinement additions, one unreachable
    coords = np.concatenate([np.argwhere(volumes.any(0)), added])
    labels, audit = material_labels(coords, volumes)
    owners = volumes[:, coords[:, 0], coords[:, 1], coords[:, 2]]
    single = owners.sum(0) == 1
    assert (labels[single] == owners.argmax(0)[single]).all()
    shared = owners.sum(0) > 1
    assert owners[labels[shared], np.flatnonzero(shared)].all()
    assert labels[-2] == 1
    assert audit['refinement_added_rows'] == 2
