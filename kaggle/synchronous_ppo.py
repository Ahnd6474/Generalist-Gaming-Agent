"""All-game on-policy rounds, lossless call storage, and resumable stage order."""
from collections import Counter, defaultdict, deque
import hashlib
import gzip
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
from types import SimpleNamespace


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    with temp.open('w',encoding='utf-8') as stream:
        stream.write(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
        stream.flush();os.fsync(stream.fileno())
    temp.replace(path)


def all_game_cases(cfg, round_index):
    """Finish pass one for every game before beginning any additional pass."""
    games = list(cfg['train_games'])
    if not games or len(set(games)) != len(games):
        raise ValueError('unique nonempty training games required')
    passes = cfg.get('episodes_per_game', 1)
    if type(passes) is not int or passes < 1 or passes >= 1000:
        raise ValueError('episodes_per_game must be 1..999')
    random.Random(cfg['sampling_seed'] + round_index).shuffle(games)
    return [{'game': game,
             'seed': cfg['train_seed'] + (round_index * passes + rep) * len(games) + cfg['train_games'].index(game),
             'sampling_seed': cfg['sampling_seed'] + (round_index * passes + rep) * len(games) + cfg['train_games'].index(game),
             'seconds': cfg.get('train_seconds_by_game', {}).get(game, cfg['train_seconds'])}
            for rep in range(passes) for game in games]


def retry_case(case, attempt):
    """Deterministic fresh seeds; preserve the game and the episode time budget."""
    if type(attempt) is not int or not 0 <= attempt < 5:
        raise ValueError('collection attempt must be 0..4')
    return {**case, 'seed': case['seed'] + attempt * 10000019,
            **({'sampling_seed': case['sampling_seed'] + attempt * 10000019}
               if 'sampling_seed' in case else {})}


def all_call_advantages(records):
    """Retain failures and zero-signal games; zero evidence never becomes reward."""
    groups = defaultdict(list)
    for row in records:
        groups[row['game']].append(row)
    output = []
    for game, rows in groups.items():
        initial_returns = {}
        for row in rows:
            initial_returns.setdefault(row['episode'], row['mc_return'])
        eligible = [dict(r) for r in rows if r['eligible']]
        episode_counts = Counter(r['episode'] for r in eligible)
        for row in eligible:
            others = [value for episode, value in initial_returns.items() if episode != row['episode']]
            baseline = sum(others) / len(others) if others else 0.
            row['advantage'] = row['mc_return'] - baseline
            if not math.isfinite(row['advantage']):
                raise ValueError('nonfinite MC return')
        # Scale within each game, without centering all-zero games into a signal.
        mean = sum(r['advantage'] for r in eligible) / max(1, len(eligible))
        std = math.sqrt(sum((r['advantage'] - mean) ** 2 for r in eligible) / max(1, len(eligible)))
        for row in eligible:
            row['advantage'] = max(-5., min(5., row['advantage'] / max(.05, std)))
            row['weight'] = 1 / (len(episode_counts) * episode_counts[row['episode']])
            output.append(row)
    return output


def balanced_order(records, seed):
    groups = defaultdict(list)
    for row in records:
        groups[row['game']].append(row)
    rng = random.Random(seed)
    for rows in groups.values():
        rng.shuffle(rows)
    queues = {game: deque(rows) for game, rows in groups.items()}
    output = []
    while queues:
        games = sorted(queues)
        rng.shuffle(games)
        for game in games:
            output.append(queues[game].popleft())
            if not queues[game]:
                del queues[game]
    return output


def full_game_batches(records,games,seed,steps=4):
    """Each Adam step covers every game; each call appears once per epoch.

    Split each game's actual calls into nonempty shards. A short game limits
    step count, rather than padding it with duplicate calls or dropping it.
    Micro-forwards may be serial; gradients are accumulated before stepping.
    """
    groups=defaultdict(list)
    for row in records:groups[row['game']].append(row)
    if set(groups)!=set(games) or any(not groups[g] for g in games):
        raise ValueError('full-game gradient coverage missing')
    if type(steps) is not int or steps<1:raise ValueError('positive effective batch count required')
    n=min(steps,min(len(v) for v in groups.values()));result=[[] for _ in range(n)]
    for gi,g in enumerate(sorted(games)):
        rows=list(groups[g]);random.Random(seed+gi).shuffle(rows)
        for i in range(n):
            shard=rows[i::n];mass=sum(r['weight'] for r in shard)
            if mass<=0:raise ValueError('nonpositive game gradient mass')
            result[i].extend({**r,'weight':r['weight']/mass/len(games)} for r in shard)
    for batch in result:
        random.Random(seed+len(batch)).shuffle(batch)
        if {r['game'] for r in batch}!=set(games):raise ValueError('optimizer step lost a game')
    return result


def coverage(records, games, metrics=()):
    result = {}
    for game in games:
        rows = [r for r in records if r['game'] == game]
        eligible = [r for r in rows if r['eligible']]
        attempted = [m for m in metrics if m['game'] == game]
        result[game] = {'episodes': max(len(attempted), len({r['episode'] for r in rows})), 'calls': len(rows),
                        'eligible_calls': len(eligible),
                        'collection_attempts': sum(m.get('collection_attempts', 1) for m in attempted),
                        'no_eligible_call_attempts': sum(m.get('collection_attempts', 1) - 1 +
                            (m.get('collection_disposition') == 'no_eligible_calls') for m in attempted),
                        'no_eligible_call_episodes': sum(m.get('collection_disposition') == 'no_eligible_calls' for m in attempted),
                        'nonzero_return_calls': sum(abs(r['mc_return']) > 1e-12 for r in eligible)}
    return result


def tensor_payload(value):
    """Only tensors and primitive containers are permitted in weights-only caches."""
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: tensor_payload(v) for k, v in value.items()}
    if isinstance(value, list):
        return [tensor_payload(v) for v in value]
    if isinstance(value, tuple):
        return tuple(tensor_payload(v) for v in value)
    if value is None or type(value) in (str, bool, int, float):
        return value
    raise TypeError('unsupported cached value: ' + type(value).__name__)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


class BufferStorageError(OSError):
    def __init__(self, report):
        self.report=report
        super().__init__('insufficient buffer storage reserve: '+json.dumps(report))


def tensor_bytes(value):
    import torch
    if isinstance(value,torch.Tensor):return value.numel()*value.element_size()
    if isinstance(value,dict):return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value,(list,tuple)):return sum(tensor_bytes(v) for v in value)
    return 0


class RoundBuffer:
    def __init__(self, root, identity, contract, cases, *, min_free_bytes=0):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / 'manifest.json'
        self.header = {'schema': 'gga-all-game-buffer-v1', 'identity': identity,
                       'contract': contract, 'cases': cases}
        self.entries = {}
        self.attempts = {}
        self.min_free_bytes=min_free_bytes
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding='utf-8'))
            if data['header'] != self.header:
                raise ValueError('cached behavior policy, harness, or collection contract differs')
            self.entries = data['entries']
            self.attempts = data.get('attempts', {})

    def contains(self, index):
        return str(index) in self.entries

    def next_attempt(self, index):
        return len(self.attempts.get(str(index), []))

    def check_space(self, payload_bytes, *, reserve=None):
        reserve=self.min_free_bytes if reserve is None else reserve
        free=shutil.disk_usage(self.root).free
        if free < payload_bytes+reserve:
            report={'free_bytes':free,'payload_bytes':payload_bytes,'reserve_bytes':reserve}
            print('CALL_PPO_STORAGE_GUARD',json.dumps(report),flush=True)
            raise BufferStorageError(report)

    def member_path(self,index,item):
        attempt=item.get('attempt',0)
        base=f'episode-{int(index):04d}.pt' if attempt==0 else f'episode-{int(index):04d}-attempt-{attempt}.pt'
        compression=item.get('compression')
        if compression not in {None,'gzip'}:raise ValueError('unknown cache compression')
        expected=base+('.gz' if compression else '')
        path=(self.root/item['file']).resolve()
        if item['file']!=expected or not path.is_relative_to(self.root.resolve()):
            raise ValueError('invalid buffer member path')
        return path

    def verify_member(self,index,item):
        path=self.member_path(index,item)
        if file_sha(path)!=item['sha256']:raise ValueError('cached episode hash differs')
        return path

    def commit(self, index, records, metric, *, attempt=0, max_attempts=1):
        import torch
        if self.contains(index):
            raise ValueError('episode already committed')
        if type(max_attempts) is not int or not 1 <= max_attempts <= 5:
            raise ValueError('collection_max_attempts must be 1..5')
        if attempt != self.next_attempt(index) or attempt >= max_attempts:
            raise ValueError('collection attempt is out of sequence')
        case = retry_case(self.header['cases'][index], attempt)
        if metric['status'] != 'complete' or not metric.get('reward_valid', True):
            raise ValueError('invalid episode cannot complete collection coverage')
        if metric['game'] != case['game'] or metric['seed'] != case['seed']:
            raise ValueError('wrong episode case')
        for row in records:
            if row['sample'].version != self.header['identity']['policy'] or row['game'] != case['game']:
                raise ValueError('stale policy or wrong game in buffer')
        # Completion means the case was actually attempted, not that the actor
        # managed to execute a learnable call. Keep unexecuted calls for audit;
        # they stay ineligible and must never acquire invented PPO credit.
        metric = dict(metric, collection_disposition=(
            'eligible_calls' if any(r['eligible'] for r in records) else 'no_eligible_calls'),
            collection_attempt=attempt, collection_attempts=attempt + 1,
            original_case_seed=self.header['cases'][index]['seed'])
        self.check_space(sum(tensor_bytes(vars(row['sample'])) for row in records)+1024**2)
        payload = [{'record': tensor_payload({k: v for k, v in row.items() if k != 'sample'}),
                    'sample': tensor_payload(vars(row['sample']))} for row in records]
        name = f'episode-{index:04d}.pt' if attempt == 0 else f'episode-{index:04d}-attempt-{attempt}.pt'
        path = self.root / name
        temp = path.with_suffix('.pt.partial')
        torch.save({'records': payload, 'metric': tensor_payload(metric)}, temp)
        temp.replace(path)
        item = {'file': name, 'sha256': file_sha(path), 'attempt': attempt}
        self.attempts.setdefault(str(index), []).append(item)
        if any(r['eligible'] for r in records) or attempt + 1 == max_attempts:
            self.entries[str(index)] = item
        write_json(self.path, {'header': self.header, 'entries': self.entries, 'attempts': self.attempts})

    def compact(self):
        """Lossless gzip after a durable learning checkpoint; keep all records.

        Archive and decompressed payload hashes are verified and the durable
        manifest is updated BEFORE removing only that verified raw cache file.
        Input checkpoints, traces and historical local datasets are untouched.
        """
        originals={}
        for index,item in self.entries.items():originals.setdefault(item['file'],(index,item))
        for index,items in self.attempts.items():
            for item in items:originals.setdefault(item['file'],(index,item))
        saved=files=0
        for index,item in originals.values():
            if item.get('compression')=='gzip':continue
            path=self.verify_member(index,item);raw_size=path.stat().st_size
            self.check_space(raw_size+1024**2,reserve=64*1024**2)
            archive=path.with_name(path.name+'.gz');temp=archive.with_name(archive.name+'.partial')
            with path.open('rb') as source,temp.open('wb') as output:
                with gzip.GzipFile(filename='',mode='wb',fileobj=output,compresslevel=1,mtime=0) as writer:
                    shutil.copyfileobj(source,writer,1024**2)
                output.flush();os.fsync(output.fileno())
            digest=hashlib.sha256()
            with gzip.open(temp,'rb') as source:
                for chunk in iter(lambda:source.read(1024**2),b''):digest.update(chunk)
            if digest.hexdigest()!=item['sha256']:raise ValueError('compressed payload differs from raw cache')
            compressed_sha=file_sha(temp);temp.replace(archive)
            old_name,old_sha=item['file'],item['sha256']
            replacement={**item,'file':archive.name,'sha256':compressed_sha,'compression':'gzip',
                'payload_sha256':old_sha,'payload_bytes':raw_size}
            for candidate in list(self.entries.values())+[v for values in self.attempts.values() for v in values]:
                if candidate['file']==old_name and candidate['sha256']==old_sha:
                    candidate.clear();candidate.update(replacement)
            write_json(self.path,{'header':self.header,'entries':self.entries,'attempts':self.attempts})
            path.unlink()  # Exact member under root, now backed by verified durable gzip+manifest.
            files+=1;saved+=raw_size-archive.stat().st_size
        report={'compressed_files':files,'bytes_saved':saved,'free_bytes':shutil.disk_usage(self.root).free}
        print('CALL_PPO_STORAGE',json.dumps(report),flush=True)
        return report

    def load(self):
        import torch
        records, metrics = [], []
        for index, attempts in self.attempts.items():
            for attempt, item in enumerate(attempts):
                if item.get('attempt') != attempt:
                    raise ValueError('invalid attempt audit path/order')
                self.verify_member(index,item)
        for index, item in sorted(self.entries.items(), key=lambda pair: int(pair[0])):
            path=self.verify_member(index,item)
            if item.get('compression')=='gzip':
                with gzip.open(path,'rb') as source:raw=source.read(512*1024**2+1)
                if len(raw)>512*1024**2 or hashlib.sha256(raw).hexdigest()!=item['payload_sha256']:
                    raise ValueError('compressed cache payload hash/size differs')
                value=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
            else:value = torch.load(path, map_location='cpu', weights_only=True)
            metrics.append(value['metric'])
            for row in value['records']:
                sample = SimpleNamespace(**row['sample'])
                if sample.version != self.header['identity']['policy']:
                    raise ValueError('cached sample has wrong behavior version')
                records.append({**row['record'], 'sample': sample})
        return records, metrics


class SequentialLoop:
    """Callbacks own the GPU; the state machine owns stage and coverage barriers."""
    def __init__(self, cfg, out, *, identity, collect, update, evaluate, checkpoint, may_start):
        self.cfg, self.out = cfg, Path(out)
        self.identity, self.collect, self.update = identity, collect, update
        self.evaluate, self.checkpoint, self.may_start = evaluate, checkpoint, may_start
        self.path = self.out / 'sequential-state.json'
        self.contract = cfg['sequential_contract']
        resume = cfg.get('sequential_resume_root')
        if resume:
            source = Path(resume)
            if self.path.exists():
                raise ValueError('resume target is not empty')
            if (source / 'round-buffers').exists():
                shutil.copytree(source / 'round-buffers', self.out / 'round-buffers', dirs_exist_ok=True)
            shutil.copyfile(source / 'sequential-state.json', self.path)
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding='utf-8'))
            if self.state['contract'] != self.contract or self.state['identity'] != identity():
                raise ValueError('resume weights/behavior contract differs from saved stage')
            if self.state['round'] > cfg['training_rounds']:
                raise ValueError('requested rounds precede saved progress')
        else:
            self.state = {'schema': 'gga-sequential-ppo-v1', 'contract': self.contract,
                          'identity': identity(), 'round': 0, 'stage': 'baseline',
                          'baseline': [], 'evaluation': [], 'round_reports': [], 'optimizer_steps': 0}
        self.state['status'] = 'running'
        if cfg.get('level_replay') and 'level_replay_state' not in self.state:
            from level_replay import initial
            self.state['level_replay_state']=__import__('copy').deepcopy(cfg.get('initial_level_replay_state') or initial(cfg))
        self.state.pop('collection_error', None)
        self.state.pop('pause_reason', None)
        self.save()

    def save(self):
        write_json(self.path, self.state)

    def persist_policy(self, label):
        self.state['identity'] = self.identity()
        self.state['checkpoint'] = self.checkpoint(label, self.state)
        self.save()

    def pause(self, reason):
        self.state.update(status='paused', pause_reason=reason)
        self.persist_policy('paused')
        return self.state

    def eval_stage(self, key):
        cases = self.cfg['sequential_eval_cases']
        while len(self.state[key]) < len(cases):
            index = len(self.state[key])
            case = cases[index]
            if not self.may_start(case['seconds'] + 45):
                return False
            before = self.identity()
            metric = self.evaluate(case, f'{key}-{index}-{case["game"]}-{case["seed"]}')
            if self.identity() != before:
                raise ValueError('evaluation changed the actor')
            if metric['status'] != 'complete' or not metric.get('reward_valid', True):
                raise ValueError('invalid evaluation case cannot be marked complete')
            self.state[key].append(metric)
            self.save()
        return True

    def run(self):
        if self.cfg.get('compress_completed_buffers',False):
            usage=shutil.disk_usage(self.out)
            print('CALL_PPO_STORAGE',json.dumps({'phase':'initial','free_bytes':usage.free,'total_bytes':usage.total}),flush=True)
        if 'checkpoint' not in self.state or self.cfg.get('sequential_resume_root'):
            self.persist_policy('initial')
        if self.state['stage'] == 'baseline':
            if not self.eval_stage('baseline'):
                return self.pause('session boundary during fixed-panel baseline')
            self.state['stage'] = 'collect'
            self.save()
        while self.state['round'] < self.cfg['training_rounds']:
            r = self.state['round']
            if self.cfg.get('level_replay'):
                from level_replay import plan
                if self.state.get('planned_round')!=r:
                    self.state['planned_cases']=plan(all_game_cases(self.cfg,r),self.cfg,self.state['level_replay_state'],r)
                    self.state['planned_round']=r;self.save()
                cases=self.state['planned_cases']
                print('CALL_PPO_LEVEL_PLAN',json.dumps({'round':r+1,'cases':len(cases),
                    'replay_cases':sum(c['level_source']=='replay' for c in cases)}),flush=True)
            else:cases = all_game_cases(self.cfg, r)
            buffer = RoundBuffer(self.out / 'round-buffers' / f'round-{r:04d}',
                                 self.identity(), self.contract, cases,
                                 min_free_bytes=self.cfg.get('buffer_min_free_bytes',0))
            if self.state['stage'] == 'collect':
                for i, case in enumerate(cases):
                    while not buffer.contains(i):
                        attempt = buffer.next_attempt(i)
                        candidate = retry_case(case, attempt)
                        if not self.may_start(candidate['seconds'] + 45):
                            return self.pause('session boundary; incomplete all-game collection retained')
                        before = self.identity()
                        records, metric = self.collect(candidate, f'round-{r}-{i}-{candidate["game"]}-{candidate["seed"]}')
                        if self.identity() != before:
                            raise ValueError('policy changed during synchronous collection')
                        try:
                            buffer.commit(i, records, metric, attempt=attempt,
                                          max_attempts=self.cfg.get('collection_max_attempts', 3))
                        except BufferStorageError as error:
                            self.state['storage_error']=error.report
                            write_json(self.out/'storage-failure.json',error.report)
                            return self.pause('storage reserve reached; committed on-policy calls retained')
                        except ValueError as error:
                            self.state['collection_error'] = str(error)
                            return self.pause('invalid episode; all-game update blocked')
                        print('CALL_PPO_COLLECTION', json.dumps({'round': r + 1, 'game': case['game'],
                            'completed_cases': len(buffer.entries), 'required_cases': len(cases),
                            'attempt': attempt + 1, 'seed': candidate['seed'],
                            'eligible_calls': sum(row['eligible'] for row in records),
                            'collection_disposition': 'eligible_calls' if any(row['eligible'] for row in records) else 'no_eligible_calls',
                            'retry_pending': not buffer.contains(i),
                            'policy': before['policy']}), flush=True)
                self.state['stage'] = 'update'
                self.save()
            if len(buffer.entries) != len(cases):
                raise ValueError('partial collection must never enter PPO')
            records, metrics = buffer.load()
            if self.cfg.get('advantage_mode')=='task-cost-state-value-v2':
                from guarded_outcome_reward import success_gate
                observed=success_gate(metrics,self.cfg)
                progress={'games':{g:{'successful_seeds':v['successful_seeds']} for g,v in observed['games'].items()},
                    'all_failed_trials_retained':True,'success_counts_block_updates':False}
                write_json(buffer.root/'success-progress.json',progress)
                print('CALL_PPO_SUCCESS_PROGRESS',json.dumps(progress),flush=True)
                # Success counts are descriptive, never an optimizer admission rule.
                self.state['success_progress']=progress
            report = coverage(records, self.cfg['train_games'], metrics)
            if self.cfg.get('require_all_game_gradients'):
                missing=[g for g,r in report.items() if not r['eligible_calls']]
                if missing:
                    self.state['missing_gradient_games']=missing;self.save()
                    return self.pause('no eligible policy calls for some games; partial-game update blocked')
            if self.cfg.get('advantage_mode')=='task-cost-state-value-v2':
                if self.cfg.get('signal_quality'):
                    from signal_quality import prepare
                    actor,signal_report=prepare(records,self.cfg)
                    write_json(buffer.root/'signal-quality.json',signal_report)
                    print('CALL_PPO_SIGNAL_QUALITY',json.dumps(signal_report),flush=True)
                else:
                    from guarded_outcome_reward import advantages
                    actor=advantages(records,self.cfg)
            elif self.cfg.get('advantage_mode')=='task-cost-state-value-v1':
                from outcome_cost_reward import advantages
                actor=advantages(records,self.cfg)
            else:actor = all_call_advantages(records)
            write_json(buffer.root / 'coverage.json', report)
            print('CALL_PPO_ROUND_READY', json.dumps({'round': r + 1, 'games': len(report),
                'attempted_cases': len(metrics),
                'no_eligible_call_games': [g for g, row in report.items() if not row['eligible_calls']],
                'eligible_calls': len(actor), 'zero_return_games': [g for g, row in report.items()
                if not row['nonzero_return_calls']]}), flush=True)
            if not self.may_start(0):
                return self.pause('session boundary before all-game update')
            before = self.identity()
            try:
                updated = self.update(actor) if actor else {
                    'optimizer_steps': 0, 'status': 'no_eligible_calls', 'calls_retained': 0}
            except InterruptedError:
                if self.identity() != before:
                    raise ValueError('interrupted PPO did not restore its original policy')
                return self.pause('PPO transaction rolled back; complete on-policy buffer retained')
            except __import__('clipped_call_ppo').BehaviorParityError as error:
                if self.identity() != before:
                    raise ValueError('probability audit changed the policy') from error
                self.state['parity_error'] = error.report
                write_json(self.out / 'parity-failure.json', error.report)
                return self.pause('behavior probability mismatch; complete on-policy buffer retained')
            self.state['optimizer_steps'] += updated.get('optimizer_steps', 0)
            if self.cfg.get('level_replay'):
                from level_replay import observe
                self.state['level_replay_state'],updated['level_replay']=observe(self.state['level_replay_state'],records,metrics,r)
            if 'cost_dual' in updated:self.state['cost_multiplier']=updated['cost_dual']['next']
            if 'cost_dual_by_game' in updated:self.state['cost_multipliers']=updated['cost_dual_by_game']['next_by_game']
            if 'signal_quality_state' in updated:
                self.state['signal_quality_state']=updated['signal_quality_state']
                self.cfg['signal_quality_state']=updated['signal_quality_state']
            self.state['round_reports'].append({'round': r, 'coverage': report,
                'episodes': len(metrics), 'eligible_calls': len(actor),
                'nonzero_advantage_calls': sum(abs(row['advantage']) > 1e-12 for row in actor), 'ppo': updated})
            self.state['round'] += 1
            self.state['stage'] = 'collect'
            self.persist_policy(f'round-{r + 1}')
            if self.cfg.get('compress_completed_buffers',False):
                try:
                    self.state['round_reports'][-1]['storage']=buffer.compact()
                    self.save()
                except OSError as error:
                    self.state['storage_error']={'error':str(error),'phase':'completed-buffer compression'}
                    return self.pause('completed buffer archive interrupted; learned checkpoint retained')
        self.state['stage'] = 'evaluation'
        self.save()
        if not self.eval_stage('evaluation'):
            return self.pause('session boundary during final fixed-panel evaluation')
        self.state.update(status='complete', stage='complete')
        self.persist_policy('final')
        return self.state
