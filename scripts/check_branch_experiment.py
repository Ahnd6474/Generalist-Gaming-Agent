"""Read-only Kaggle pilot status and bounded result retrieval (no job mutation)."""
import argparse
import datetime as dt
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kernel', default='dannyahn/gga-lols-vine-branch-pilot')
    parser.add_argument('--version', type=int, default=1)
    parser.add_argument('--out', type=Path, default=Path('.tools/branch-pilot-v3'))
    parser.add_argument('--retrieve', action='store_true')
    parser.add_argument('--include-rollouts', action='store_true',
                        help='also download the large factual JSON/tensor archives')
    args = parser.parse_args()
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    args.out.mkdir(parents=True, exist_ok=True)
    status = api.kernels_status(args.kernel+'/'+str(args.version))
    log = args.out/'live-stream-utf8.log'
    lines = log.read_text(encoding='utf-8-sig', errors='replace').splitlines() if log.exists() else []
    real, nodes = [], []
    for line in lines:
        if 'BRANCH_REAL_GAME ' in line:
            try:
                row = json.loads(line.split('BRANCH_REAL_GAME ', 1)[1])
                if row not in real:
                    real.append(row)
            except ValueError:
                pass
        if 'BRANCH_NODE ' in line:
            try:
                game, call_index, value = line.split('BRANCH_NODE ', 1)[1].split(' ', 2)
                row = {'game': game, 'call_index': int(call_index), **json.loads(value)}
                if row not in nodes:
                    nodes.append(row)
            except ValueError:
                pass
    state = {'checked_at': dt.datetime.now(dt.timezone.utc).isoformat(), 'status': str(status.status),
             'kernel': args.kernel, 'version': args.version,
             'message': status.failure_message or '', 'actual_game_results': real,
             'completed_evaluations': len(real), 'branch_nodes': nodes,
             'last_log_lines': lines[-6:]}
    if args.retrieve and not str(status.status).endswith(('.RUNNING', '.QUEUED')):
        import requests
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        owner, slug = args.kernel.split('/')
        token = None
        dest = (args.out/'output').resolve()
        found = []
        with api.build_kaggle_client() as client:
            for _ in range(1000):
                request = ApiListKernelSessionOutputRequest()
                request.user_name, request.kernel_slug = owner, slug
                request.version_label = api._kernel_version_label(str(args.version))
                request.page_size = 200
                if token:
                    request.page_token = token
                response = client.kernels.kernels_api_client.list_kernel_session_output(request)
                for item in response.files or []:
                    name = item.file_name
                    if not name.startswith('gga-branch-pilot-results/'):
                        continue
                    # Keep model/optimizer states, measured traces and summaries;
                    # image assets can be requested separately after inspection.
                    if Path(name).suffix not in {'.json', '.jsonl', '.md', '.pt', '.safetensors'}:
                        continue
                    if not args.include_rollouts and Path(name).name in {'factual.json', 'behavior-samples.pt'}:
                        continue
                    target = (dest/name).resolve()
                    if not target.is_relative_to(dest):
                        raise ValueError('output path escaped the project folder')
                    if not target.is_file():
                        result = requests.get(item.url, timeout=120)
                        result.raise_for_status()
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(result.content)
                    found.append(name)
                token = response.next_page_token
                if not token:
                    break
        state['retrieved_files'] = len(found)
        status_path = dest/'gga-branch-pilot-results/status.json'
        if status_path.is_file():
            state['result_status'] = json.loads(status_path.read_text(encoding='utf-8'))
    # A desktop restart can cut the log stream before its last result. Completed
    # evaluation artifacts are authoritative; do not keep reporting a stale23/24.
    for arm in ['frozen', 'group-ppo', 'branch-vine-sft']:
        path = args.out/'output/gga-branch-pilot-results'/f'{arm}-evaluation.json'
        if not path.is_file():
            continue
        for row in json.loads(path.read_text(encoding='utf-8')):
            item = {k: row.get(k) for k in ['game', 'seed', 'raw_score', 'started', 'fallback_steps', 'latency_mean_s']}
            item['arm'] = arm
            key = arm, item['game'], item['seed']
            real[:] = [r for r in real if (r['arm'], r['game'], r['seed']) != key]
            real.append(item)
    state['completed_evaluations'] = len(real)
    (args.out/'monitor-state.json').write_text(json.dumps(state, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(state, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
