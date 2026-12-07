"""Validate BabyAI schema and sample episodes, retaining original train splits."""
import json
import pyarrow.compute as pc
import pyarrow.parquet as pq
from collect import DATA, STATE, connect, atomic_json, stamp

def main():
    c = connect()
    rows = c.execute("SELECT * FROM files WHERE path LIKE '%/babyai-%' ORDER BY path").fetchall()
    tasks, task_totals, shards, episodes, steps = {}, {}, 0, 0, 0
    for row in rows:
        if row['status'] != 'complete':
            continue
        assert row['split'] == 'train'
        assert row['sha256'] == row['expected_sha256']
        reader = pq.ParquetFile(DATA / row['path'])
        episodes += reader.metadata.num_rows
        shards += 1
        task = row['path'].split('/')[-2]
        shard_steps = 0
        for batch in reader.iter_batches(batch_size=1024, columns=['discrete_actions']):
            shard_steps += pc.sum(pc.list_value_length(batch.column(0))).as_py()
        steps += shard_steps
        totals = task_totals.setdefault(task, dict(shards=0, episode_rows=0, action_steps=0))
        totals['shards'] += 1
        totals['episode_rows'] += reader.metadata.num_rows
        totals['action_steps'] += shard_steps
        if task in tasks:
            continue
        required = {'text_observations', 'discrete_observations', 'discrete_actions', 'rewards'}
        assert required.issubset(set(reader.schema_arrow.names)), reader.schema_arrow.names
        samples = next(reader.iter_batches(batch_size=4, columns=sorted(required))).to_pylist()
        lengths = []
        for item in samples:
            n = len(item['discrete_actions'])
            assert n > 0
            assert len(item['rewards']) == n
            assert len(item['discrete_observations']) == n
            assert len(item['text_observations']) == n
            lengths.append(n)
        tasks[task] = dict(path=row['path'], sampled_episodes=len(samples), sample_steps=lengths,
                           symbolic_observation_width=len(samples[0]['discrete_observations'][0]))
    report = dict(updated_utc=stamp(), queued_shards=len(rows), verified_complete_shards=shards,
                  completed_shard_episode_rows=episodes, completed_shard_action_steps=steps,
                  sampled_tasks=len(tasks), tasks=tasks, task_totals=task_totals,
                  scope='All completed file hashes checked against manifest; all completed Parquet footers and action lengths read; up to four episodes per task sampled. Symbolic observations, not screenshots.')
    atomic_json(STATE / 'babyai_validation.json', report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('tasks', 'task_totals')}))

if __name__ == '__main__':
    main()
