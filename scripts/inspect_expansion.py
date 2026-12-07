"""Inspect downloaded auxiliary datasets without executing stored game code."""
import json
import pyarrow as pa
import pyarrow.parquet as pq
from collect import DATA, STATE, connect, atomic_json, stamp

SOURCES = {
    'asgaardlab/GameplayCaptions': ('.parquet', {'image', 'game', 'img_id'}),
    'Bingsu/Gameplay_Images': ('.parquet', {'image', 'label'}),
    'taesiri/Gameplay-Walkthrough-QA': ('.parquet', {'filename', 'json_content_str'}),
    'yyyyyyjjjjzzz/competitive-game-dataset': ('.arrow', {'prompt', 'completion', 'action'}),
    'playable/playable-05': ('.jsonl', set()),
}


def inspect_file(path, suffix, required):
    if suffix == '.jsonl':
        count, first = 0, None
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    first = item if first is None else first
                    count += 1
        return dict(rows=count, columns=list(first) if isinstance(first, dict) else [],
                    scope='Every JSON line parsed; code content not executed')
    if suffix == '.parquet':
        reader = pq.ParquetFile(path)
        batch = next(reader.iter_batches(batch_size=4))
        total = reader.metadata.num_rows
    else:
        with pa.memory_map(str(path), 'r') as f:
            try:
                reader = pa.ipc.open_stream(f)
                batch = next(reader)
            except pa.ArrowInvalid:
                f.seek(0)
                batch = pa.ipc.open_file(f).get_batch(0)
            batch = batch.slice(0, 4)
        total = None
    columns = set(batch.schema.names)
    if not required.issubset(columns):
        raise ValueError('Missing expected fields: ' + str(required - columns))
    samples = batch.to_pylist()
    for row in samples:
        if 'image' in required and not row['image'].get('bytes'):
            raise ValueError('Embedded image bytes missing')
    result = dict(rows=total, sampled_rows=len(samples), columns=batch.schema.names,
                  scope='Schema and up to 4 sample rows, not a full-corpus quality audit')
    if 'json_content_str' in required:
        result['sample_valid_json'] = sum(valid_json(r['json_content_str']) for r in samples)
    return result


def valid_json(value):
    try:
        json.loads(value)
        return True
    except (ValueError, TypeError):
        return False


def main():
    c = connect()
    results = []
    for source, (suffix, fields) in SOURCES.items():
        row = c.execute("SELECT * FROM files WHERE source=? AND status='complete' AND path LIKE ? ORDER BY expected_size LIMIT 1", (source, '%' + suffix)).fetchone()
        if not row:
            results.append(dict(source=source, status='no_completed_sample'))
            continue
        try:
            result = inspect_file(DATA / row['path'], suffix, fields)
            results.append(dict(source=source, path=row['path'], sha256=row['sha256'], status='verified', **result))
        except Exception as e:
            results.append(dict(source=source, path=row['path'], status='needs_review', error=str(e)))
    atomic_json(STATE / 'expansion3_sample_validation.json', dict(updated_utc=stamp(), results=results))
    print(json.dumps(results, indent=2))
    c.close()


if __name__ == '__main__':
    main()
