"""Episode/seed-aware batch diagnostics, without an extra model forward or gate.

The gradient probe uses complete, unclipped actor gradients at one frozen policy.
Calls from the same game/seed form one cluster, including repeated replay trials.
Its noise estimate is a conditional heuristic, not a proof of PPO improvement.
"""
from collections import Counter,defaultdict
import math,random


def key(row):
    return row['game'],str(row.get('seed',row['episode']))


def ess(masses):
    total=sum(masses)
    return total*total/sum(x*x for x in masses) if total else 0.


def profile(rows):
    games=defaultdict(list)
    for row in rows:games[row['game']].append(row)
    report={}
    for game,rs in sorted(games.items()):
        episodes=Counter();seeds=Counter()
        for r in rs:
            episodes[r['episode']]+=r['weight'];seeds[key(r)[1]]+=r['weight']
        values=[r['advantage'] for r in rs];mean=sum(values)/len(values)
        report[game]={'calls':len(rs),'episodes':len(episodes),'unique_seeds':len(seeds),
            'weighted_call_ess':ess([r['weight'] for r in rs]),
            'weighted_episode_ess':ess(list(episodes.values())),
            'weighted_seed_ess':ess(list(seeds.values())),
            'nonzero_advantage_calls':sum(abs(x)>1e-12 for x in values),
            'advantage_mean':mean,'advantage_std':math.sqrt(sum((x-mean)**2 for x in values)/len(values)),
            'positive_advantage_calls':sum(x>1e-12 for x in values),
            'negative_advantage_calls':sum(x < -1e-12 for x in values)}
    return {'calls':len(rows),'games':len(games),'by_game':report,
        'scope':'ESS of weights only; serial dependence within a seed is not independent evidence',
        'success_count_blocks_updates':False}


class GradientProbe:
    def __init__(self,params,rows,seed=0):
        import torch
        self.params=params;self.rows=rows;self.games=sorted({r['game'] for r in rows});self.mass=Counter()
        for r in rows:self.mass[key(r)]+=r['weight']
        self.half={}
        for game in self.games:
            keys=sorted(k for k in self.mass if k[0]==game);random.Random(seed+len(self.half)).shuffle(keys)
            self.half.update({k:i%2 for i,k in enumerate(keys)})
        self.previous=self.vector();self.global_mean=torch.zeros_like(self.previous)
        self.global_halves=[torch.zeros_like(self.previous),torch.zeros_like(self.previous)]
        self.active=None;self.game=None;self.reports={};self.variance=0.;self.missing=[]
        self.game_sketches={}
        self.sketch_indices=torch.linspace(0,self.previous.numel()-1,min(4096,self.previous.numel()),device=self.previous.device).long()

    def vector(self):
        import torch
        return torch.cat([(p.grad.detach().float() if p.grad is not None else torch.zeros_like(p,dtype=torch.float32)).reshape(-1) for p in self.params])

    @staticmethod
    def square(v):return float(v.double().square().sum())

    def begin(self,row):
        k=key(row)
        if k==self.active:return
        self.flush_seed()
        if self.game!=k[0]:
            self.flush_game();self.game=k[0]
            import torch
            self.game_sum=torch.zeros_like(self.previous);self.half_sums=[torch.zeros_like(self.previous),torch.zeros_like(self.previous)]
            self.count=0;self.half_counts=[0,0];self.sum_square=0.
        self.active=k

    def flush_seed(self):
        if self.active is None:return
        current=self.vector();delta=(current-self.previous)/self.mass[self.active]
        self.previous=current
        if not __import__('torch').isfinite(delta).all():raise FloatingPointError('nonfinite diagnostic gradient')
        self.game_sum.add_(delta);h=self.half[self.active]
        self.half_sums[h].add_(delta);self.half_counts[h]+=1;self.count+=1;self.sum_square+=self.square(delta)
        self.active=None

    def flush_game(self):
        if self.game is None:return
        n=self.count;mean=self.game_sum/n
        self.game_sketches[self.game]=mean[self.sketch_indices].cpu().tolist()
        self.global_mean.add_(mean/len(self.games))
        variance=max(0.,(self.sum_square-self.square(self.game_sum)/n)/(n-1)) if n>1 else None
        if variance is None:self.missing.append(self.game)
        else:self.variance+=variance/n/len(self.games)**2
        for h in range(2):
            if self.half_counts[h]:self.global_halves[h].add_(self.half_sums[h]/self.half_counts[h]/len(self.games))
        self.reports[self.game]={'independent_seed_clusters':n,'mean_gradient_squared_norm':self.square(mean),
            'within_game_gradient_variance_trace':variance,'split_seed_counts':list(self.half_counts)}
        self.game=None

    def finish(self):
        import torch
        self.flush_seed();self.flush_game()
        norm=self.square(self.global_mean);valid=not self.missing
        signal=max(0.,norm-self.variance) if valid else None
        norms=[math.sqrt(self.square(v)) for v in self.global_halves]
        cosine=float(torch.dot(self.global_halves[0].double(),self.global_halves[1].double()))/(norms[0]*norms[1]) if valid and all(norms) else None
        candidates=[]
        if signal is not None:
            for factor in [.5,1.,2.,4.]:
                counts={g:max(2,math.ceil(r['independent_seed_clusters']*factor)) for g,r in self.reports.items()}
                variance=sum(self.reports[g]['within_game_gradient_variance_trace']/n for g,n in counts.items())/len(self.games)**2
                candidates.append({'independent_seed_scale':factor,'unique_seed_clusters':sum(counts.values()),
                    'per_game_unique_seeds':counts,'predicted_gradient_snr':signal/variance if variance>0 else None})
        sketches=torch.tensor([self.game_sketches[g] for g in self.games],dtype=torch.float64)
        lengths=sketches.norm(dim=1);conflicts=[]
        for i,g in enumerate(self.games):
            for j in range(i):
                if lengths[i]>0 and lengths[j]>0:
                    value=float(torch.dot(sketches[i],sketches[j])/(lengths[i]*lengths[j]))
                    if value<0:conflicts.append({'games':[g,self.games[j]],'cosine':value})
        return {'profile':profile(self.rows),'gradient_space':'all trainable actor parameters; raw before norm clipping; no extra forward',
            'cluster_unit':'game plus seed, averaging replay repeats; all calls from a seed remain together',
            'by_game':self.reports,'missing_independent_seed_replicates':self.missing,
            'macro_gradient_squared_norm':norm,'estimated_macro_gradient_variance':self.variance if valid else None,
            'noise_corrected_signal_squared':signal,'gradient_snr':signal/self.variance if valid and self.variance>0 else None,
            'disjoint_seed_half_gradient_cosine':cosine,'candidate_sizes':candidates,
            'game_conflicts':{'method':'deterministic4096-coordinate subsample, approximate cosine only',
                'coordinate_count':len(self.sketch_indices),'negative_pairs':len(conflicts),
                'most_negative_pairs':sorted(conflicts,key=lambda r:r['cosine'])[:10],
                'gradient_surgery_applied':False},
            'selection':'full collected round, one optimizer step; do not block on success or noise diagnostic',
            'limitations':'one round, correlated time-series, replay selection and Adam curvature; validate with later rounds and fixed game scores',
            'stable_batch_size_established':False}
