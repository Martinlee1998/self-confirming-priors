"""Fixed-width checks on the archived Study 1, 3 and 5 inputs (no fitting)."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import tarfile
import time

import five
from fixed import m, d, setup, np, torch
from selectors_r2 import initial

base_profile = five.profile


def profile(args):
    info = base_profile(args)
    info.update(schema='neucom-r2-historical-v1', draw='historical step-based',
                study1='v10 fixed orders, target age retained on timeout, stop on E',
                study3='v12 order-informed exposure X (archived E)',
                study5='v14 retained projection and original evaluation replacement')
    info['scripts']['historical.py']=m.sha(__file__)
    return info


def uniforms(suite,prior,actor,world,stream,phase):
    kind = 11 if phase=='acq' else 21
    a,b = [source._uniforms(actor,world,stream,k) for k in (kind,kind+1)]
    # Legacy ES takes its tie break from the ordinary step draw. No new draw.
    return a,b,a


def bank_for(args,pool):
    prior = 'P2' if args.suite=='study3' else 'L5'
    keys = [(prior,s) for s in (0,1)]
    path = args.root/'bank.json'
    ids = {k:list(source._worlds(label)) for k,label in [('acq','acquisition'),('eval','evaluation')]}
    if args.smoke:
        ids = {k:v[:1] for k,v in ids.items()}
    if path.exists():
        bank = m.read(path)
        for k in ids:
            assert [r['world'] for r in bank[f'{prior}_0'][k]]==ids[k]
        return keys,bank
    records = pool.admit_many(ids['acq']+ids['eval'])
    block = {k:[records[w] for w in ids[k]] for k in ids}
    bank = {f'{p}_{s}':block for p,s in keys}
    m.save(path,bank)
    return keys,bank


class ExposureLane(five.Lane):
    def reselect(self):
        if self.selector!='X':
            return super().reselect()
        draw = float(self.uniforms[0][self.step])
        self.target,forced = source._select_target(self.provider,self.achieved,0,draw,True)
        self.decisions.append([self.step,self.base._mask_key(self.achieved),self.target,None])
        self.audit.append(dict(ordinary_u=draw,challenge_u=float(self.uniforms[2][len(self.audit)]),
                               reason='forced' if forced else 'ordinary',
                               support=list(self.provider.distribution(self.achieved,0))))
        if self.target is None:
            self.done,self.stop=True,'ALL_TARGETS_COMPLETE'


class FixedOrderLane:
    inputs = m.Lane.inputs

    def __init__(self,base,handoff,arm,draws):
        self.base,self.handoff,self.arm,self.draws = base,handoff,arm,draws
        self.adapter = m.LiveObservableAdapter()
        self.achieved = base._achievement_state(handoff.achievements)
        self.sched = source.FixedContrastScheduler(arm).select(self.achieved)
        assert self.sched.target==source.ARM_ORDERS[arm][0]
        self.previous,self.step,self.done = -1,0,False
        self.hits = dict.fromkeys(base.TARGETS)
        self.actions = []
        self.decisions = [[0, self.sched.target, 0]]
        self.stop = 'HORIZON'

    @property
    def target(self):
        return self.sched.target

    @property
    def age(self):
        return self.sched.target_age_actions

    def advance(self,cdf):
        self.previous = min(int(np.searchsorted(cdf,self.draws[self.step],side='right')),16)
        self.actions.append(self.previous)
        _,_,done,_ = self.handoff.step(self.previous)
        self.step += 1
        self.achieved = self.base._achievement_state(self.handoff.achievements)
        for t in self.hits:
            if self.achieved[t] and self.hits[t] is None:
                self.hits[t]=self.step
        if self.achieved['E']:
            self.stop,self.done='E_HIT',True
        elif done or self.handoff.terminal:
            self.stop,self.done='TERMINAL',True
        else:
            self.sched = self.sched.after_action(self.achieved)
            if self.sched.window_actions==0:
                self.decisions.append([self.step,self.target,self.age])
            self.done = self.step==m.HORIZON


def fixed_prepare(job):
    actor,stream,record,arm = job
    w = record['world']
    hand = m.replay_prefix(w,record['prefix'],ordinal=0)
    try:
        assert m.start_digest(hand,record['prefix'])==record['digest']
        draws = source._paired_uniforms(controller_seed=actor,world_seed=w,stream=stream,horizon=m.HORIZON)
        return FixedOrderLane(m.BASE['P2'],hand,arm,draws)
    except BaseException:
        hand.close()
        raise


def fixed_finish(lane):
    assert lane.done and 0<lane.step==len(lane.actions)<=m.HORIZON
    n=lane.base._canonical_depth(lane.achieved)
    return dict(arm=lane.arm,step_count=lane.step,stop_reason=lane.stop,final_achievements=lane.achieved,
                canonical_prefix_depth=n,R=n/5,raw_E_hit=lane.achieved['E'],Y=int(n==5),
                first_hit_steps=lane.hits,actions=lane.actions,decisions=lane.decisions)


def fixed_admit(world):
    prefix = m.plan_prefix(world)
    hand = m.replay_prefix(world,prefix,ordinal=0)
    try:
        return dict(world=world,prefix=list(prefix),digest=m.start_digest(hand,prefix),
                    rejection='; '.join(qualification._mechanical_failure_reasons(hand)))
    finally:
        hand.close()


def fixed_run(args,pool):
    path=args.root/'protocol.json'
    settings=profile(args)
    if path.exists():
        assert m.read(path)==settings
    else:
        m.save(path,settings)
    with tarfile.open(args.release/'data/raw/study1.tar.gz','r:gz') as archive:
        raw=json.load(archive.extractfile('fixed_contrast_worlds/fixed_contrast_worlds_100.json'))
    ids=qualification._ordered_candidates()[:raw['examined']]
    excluded={x['world_seed']:x['reason'] for x in raw['mechanically_ineligible']}
    assert [w for w in ids if w not in excluded]==raw['worlds'] and len(raw['worlds'])==100
    if args.smoke:
        ids=raw['worlds'][:1]
    elif args.actor!=m.CONTROLLERS[0]:
        ids=raw['worlds']
    path=args.root/'bank.json'
    if path.exists():
        bank=m.read(path)
    else:
        records=pool.admit_many(ids)
        assert all(records[w]['rejection']==excluded.get(w,'') for w in ids)
        bank=[records[w] for w in ids if w not in excluded]
        m.save(path,bank)
        m.save(args.root/'exclusions.json',[r for r in records.values() if r['rejection']])
    assert [r['world'] for r in bank]==raw['worlds'][:(1 if args.smoke else 100)]
    model,identity=d.load_actor(args.actor)
    versions=tuple(p._version for p in model.parameters())
    m.save(args.root/'model.json',identity)
    for offset in range(0,len(bank),args.eval_width):
        t=time.monotonic()
        todo=[]
        for rec in bank[offset:offset+args.eval_width]:
            for stream in (0,1):
                path=args.root/f'stream_{stream}'/f'eval_{rec["world"]}.json'
                if path.exists():
                    row=m.read(path)
                    assert row['identity']==[args.actor,stream,rec['world']] and row['start_digest']==rec['digest']
                else:
                    todo.append((stream,rec,path))
        if not todo:
            continue
        jobs=[(args.actor,s,rec,a) for s,rec,_ in todo for a in source.ARMS]
        result=iter(pool.batch(model,jobs))
        actions=0
        for s,rec,path in todo:
            arms={a:next(result) for a in source.ARMS}
            assert all(arm['arm']==name for name,arm in arms.items())
            actions+=sum(arm['step_count'] for arm in arms.values())
            m.save(path,dict(identity=[args.actor,s,rec['world']],start_digest=rec['digest'],arms=arms))
        assert next(result,None) is None and versions==tuple(p._version for p in model.parameters())
        wall=time.monotonic()-t
        print(json.dumps(dict(offset=offset,actions=actions,wall=wall,aps=actions/wall)),flush=True)
    m.save(args.root/'complete.json',dict(actor=args.actor,suite=args.suite,smoke=args.smoke,
                                         acquisition=0,evaluation=len(bank)))


def main():
    global source,qualification
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actor',type=int,required=True,choices=m.CONTROLLERS)
    parser.add_argument('--suite',required=True,choices=['study1','study3','study5'])
    parser.add_argument('--workers',type=int,default=3,choices=range(25))
    parser.add_argument('--eval-width',type=int,default=3,choices=range(1,9))
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path('results'))
    args=parser.parse_args()
    if not __debug__:
        parser.error('Run with validation enabled')
    args.root=args.out.resolve()/('smoke' if args.smoke else 'formal')/args.suite/str(args.actor)
    args.root.mkdir(parents=True,exist_ok=True)
    args.release=args.release.resolve()
    src=args.release/'code/experiments/alpagd_rl/formal_20260810'
    setup()
    m.worker=five.worker
    m.CHALLENGE_ARMS=('LegacyES',)
    # These bindings apply only inside this standalone process; the production
    # sources and their Study 2/4 and matched-bank configurations are unchanged.
    five.profile=profile
    five.uniforms=uniforms
    five.bank_for=bank_for
    runner=five.run
    if args.suite=='study1':
        import four_controller_fixed_contrast as source
        import select_fixed_contrast_worlds as qualification
        five.admit_world=fixed_admit
        five.prepare=fixed_prepare
        five.finish=fixed_finish
        runner=fixed_run
    elif args.suite=='study3':
        source=m.load('historical_v12',src/'pc3_v12_evidence_availability/run_evidence_availability.py')
        five.specifications=lambda *_:('N','X')
        five.Lane=ExposureLane
    else:
        os.environ['PC3_L5_SOURCE_ROOT']=str(args.release)
        source=m.load('historical_v14',src/'pc3_v14_l5_bridge/run_l5_bridge.py')
        graph=source._l5_graph(m.BASE['P2']).to_json()
        five.specifications=lambda *_:('N','LegacyES')
        five.initial=lambda v,p,a:initial(v,'P2','O') if a=='O' else graph
    with (args.root/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pool=five.Pool(args.workers)
        try:
            runner(args,pool)
        finally:
            pool.close()


if __name__=='__main__':
    main()
