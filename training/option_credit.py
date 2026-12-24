"""Reference real sampled callers for deferred option actions; create no samples."""
SOURCES={'host_tool_experiment_release','host_tool_experiment_primitive','host_tool_experiment_wait'}


def option_metadata(row,known):
    meta=row['action'].get('meta',{})
    if meta.get('source') not in SOURCES:return None
    origin=meta.get('origin_sample_id')
    if type(origin) is not int or origin not in known:
        raise ValueError('option execution has no real originating model sample')
    phase=meta.get('experiment_phase')
    if phase not in {'start','act','wait','finish'}:raise ValueError('unknown option execution phase')
    return {'origin':origin,'phase':phase,'primitives':meta.get('experiment_primitive_count',0),
        'status':meta.get('experiment_status')}
