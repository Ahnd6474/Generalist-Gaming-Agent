"""Read representative completed shards; never load huge frame arrays into RAM."""
import json
from pathlib import Path
import zipfile
from collect import DATA, STATE, atomic_json, connect, stamp


def inspect_npz(path):
    import numpy as np
    arrays = {}
    with zipfile.ZipFile(path) as z:
        for member in z.namelist():
            with z.open(member) as f:
                version = np.lib.format.read_magic(f)
                reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, fortran, dtype = reader(f)
                arrays[member] = dict(shape=list(shape), dtype=str(dtype))
    n = arrays['frames.npy']['shape'][0]
    with np.load(path, allow_pickle=False) as d:
        for field in ['actions', 'rewards', 'ep_id', 'terminal', 'goal']:
            if len(d[field]) != n:
                raise ValueError('Frame/action alignment mismatch: ' + field)
        result = dict(frames=n, episodes=len(np.unique(d['ep_id'])),
                      action_values=np.unique(d['actions']).tolist(), arrays=arrays)
    return result


def inspect_parquet(path):
    import pyarrow.parquet as pq
    p = pq.ParquetFile(path)
    names = p.schema_arrow.names
    required = {'image_observations', 'discrete_actions', 'rewards'}
    if not required.issubset(names):
        raise ValueError('Unexpected Atari schema: ' + str(names))
    # Read only the small action/reward lists; images remain on disk.
    table = p.read(columns=['discrete_actions', 'rewards'])
    frames = 0
    for batch in table.to_batches(max_chunksize=16):
        for episode in batch.to_pylist():
            a, r = episode['discrete_actions'], episode['rewards']
            if len(a) != len(r):
                raise ValueError('Action/reward lengths differ')
            frames += len(a)
    return dict(episodes=p.metadata.num_rows, action_reward_steps=frames,
                row_groups=p.metadata.num_row_groups, schema=str(p.schema_arrow))


def inspect_procgen(path):
    import pyarrow.parquet as pq
    p = pq.ParquetFile(path)
    required = {'observation', 'action', 'reward', 'terminated', 'truncated'}
    if not required.issubset(p.schema_arrow.names):
        raise ValueError('Unexpected Procgen schema')
    batch = next(p.iter_batches(batch_size=8))
    samples = batch.to_pylist()
    for row in samples:
        if not (0 <= row['action'] <= 14):
            raise ValueError('Procgen action outside expected range')
        if not row['observation'].get('bytes'):
            raise ValueError('Embedded observation bytes missing')
    return dict(steps=p.metadata.num_rows, row_groups=p.metadata.num_row_groups,
                sampled_rows=len(samples), schema=str(p.schema_arrow),
                note='Metadata plus 8-row content sample; not every row decoded')


def main():
    c = connect()
    results = []
    for source, suffix, inspect in [
        ('maxmill/small-worlds-pixel-platformer', '.npz', inspect_npz),
        ('jat-project/jat-dataset', '.parquet', inspect_parquet),
        ('EpicPinkPenguin/procgen', '.parquet', inspect_procgen),
    ]:
        row = c.execute("SELECT * FROM files WHERE source=? AND status='complete' AND path LIKE ? ORDER BY priority,path LIMIT 1", (source, '%' + suffix)).fetchone()
        if row is None:
            results.append(dict(source=source, status='no_completed_sample')); continue
        try:
            result = inspect(DATA / row['path'])
            results.append(dict(source=source, path=row['path'], sha256=row['sha256'], status='verified', **result))
        except ImportError as e:
            results.append(dict(source=source, status='dependency_missing', error=str(e)))
    report = dict(updated_utc=stamp(), scope='One completed shard per source, not a full-corpus content audit', results=results)
    atomic_json(STATE / 'sample_validation.json', report)
    print(json.dumps(report, indent=2))
    c.close()


if __name__ == '__main__':
    main()
