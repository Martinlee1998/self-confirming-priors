"""Post hoc deterministic no-policy replay, all frozen trajectories, with native resource/location observer."""
import collections as co, gzip, hashlib, json, os, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"native_types"))
import panel as p
from crafter import constants,objects
from itertools import chain
E=p.e
GOALS=("place_table","make_wood_pickaxe","make_wood_sword")
def snap(env):
    player=env._player
    dest=(player.pos[0]+player.facing[0],player.pos[1]+player.facing[1])
    mat,obj=player.world[dest];near,_=player.world.nearby(player.pos,1)
    return (int(player.inventory["wood"]),mat,obj is None,"table" in near,
             not player.sleeping or player.inventory["energy"]>=constants.items["energy"]["max"])
def ready(x,goal):
    wood,mat,empty,table,awake=x
    target=constants.place["table"] if goal=="place_table" else constants.make[goal[5:]]
    assert set(target["uses"])=={"wood"}
    if goal!="place_table":assert target["nearby"]==["table"]
    features={"stock":wood>=target["uses"]["wood"],"spatial":(empty and mat in target["where"] if goal=="place_table" else table),"awake":awake}
    return features,all(features.values())
def read_rows():
    for part in ("complex","complex_witness"):
        for fit in p.FIT:
            base=HERE/f"{part}_{fit}"
            assert (base/"complete.json").is_file()
            with gzip.open(base/"trajectories.jsonl.gz","rt") as f:
                for line in f:
                    r=json.loads(line)
                    if r["phase"]=="frozen":yield r
def work():
    started=time.time();obs={};starts={};cells=co.defaultdict(co.Counter);gcnt=co.Counter();paths={}
    def path(key):
        if key not in paths:paths[key]=co.Counter()
        return paths[key]
    outfile=HERE/"mechanics_observer.jsonl.gz"
    assert not outfile.exists() and not (HERE/"mechanics_replay.json").exists()
    with gzip.open(outfile,"xt",compresslevel=4) as of:
        for r in read_rows():
            gcnt["episodes"]+=1
            s=r["seed"];key=(s,bytes(r["actions"]))
            if key not in obs:
                env=E.StableEnv(seed=s);rgb=env.reset()
                reset=E.reset_fingerprint(env,rgb);zs=[];hits={}
                assert not any(env._player.achievements.values())
                for step,action in enumerate(key[1],1):
                    zs.append(snap(env))
                    _,_,done,info=env.step(action)
                    for n in E.TARGETS:
                        if info["achievements"][n] and n not in hits:hits[n]=step
                    assert not done or step==len(key[1])
                obs[key]=(reset,zs,hits)
                gcnt["replayed_native_actions"]+=len(key[1])
                if hasattr(env,"close"):env.close()
            reset,zs,hits=obs[key]
            assert r["first_hit_steps"]==hits and r["reset_state_sha256"]==reset
            starts[s]=reset;gcnt["matched_logged_actions"]+=r["native_steps"]
            for ix,d in enumerate(r["decisions"]):
                st,end=d["start_step"],d["end_step"];x=zs[st]
                for goal in GOALS:
                    eligible=goal in d["ordinary_support"];issued=goal==d["target"]
                    if not eligible and not issued:continue
                    feat,ok=ready(x,goal)
                    hit=bool(issued and d["target_hit"])
                    ever=next((k for k in range(st,end) if ready(zs[k],goal)[1]),None) if issued else None
                    assert not hit or ever is not None
                    rec={"fit":r["fit"],"stream":r["stream"],"seed":s,"condition":r["condition"],"arm":r["arm"],"decision":ix,"step":st,
                         "end_step":end,"target":goal,"selected":issued,"support":eligible,"wood":x[0],"front_terrain":x[1],
                         "front_empty":x[2],"nearby_table":x[3],"awake_for_action":x[4],"stock_ok":feat["stock"],"space_ok":feat["spatial"],
                         "ready_start":ok,"first_ready_state_step_within_issued":ever,"requested_hit":hit}
                    of.write(json.dumps(rec,separators=(",",":"))+"\n")
                    k="|".join(map(str,(r["fit"],r["stream"],r["condition"],r["arm"],goal)))
                    for c in (cells[k],path(goal)):
                        c["offered"]+=eligible;c["offered_ready"]+=eligible and ok;c["issued"]+=issued
                        c["issued_ready_start"]+=issued and ok;c["issued_start_short_stock"]+=issued and not feat["stock"]
                        c["issued_start_wrong_spatial"]+=issued and not feat["spatial"]
                        c["issued_start_short_stock_and_space"]+=issued and not feat["stock"] and not feat["spatial"]
                        c["issued_ready_somewhere"]+=issued and ever is not None;c["issued_hit"]+=hit
                        c["issued_not_ready_at_start_but_hit"]+=hit and not ok
                        c["offered_after_wood_achievement_but_short_stock"]+=eligible and d["mask"]["collect_wood"] and not feat["stock"]
                        c["offered_after_table_achievement_but_not_near_table"]+=eligible and d["mask"]["place_table"] and not x[3]
    assert gcnt["episodes"]==1440 and len(starts)==24
    import inspect
    def short_hash(s):return hashlib.sha256(s.encode()).hexdigest()
    receipt={"validated":True,**gcnt,"distinct_maps":len(starts),"unique_seed_action_sequences":len(obs),"seconds":time.time()-started,
             "traces_digest":E.sha(outfile),"observer_digest":E.sha(__file__),"plan_digest":E.sha(HERE/"REPLAY_PLAN.md"),
             "engine_digest":E.sha(E.__file__),"crafter_player_source_sha256":short_hash(inspect.getsource(objects.Player)),
             "all_source_action_sequences_reproduced":True,"optimizer_steps":0,"actor_calls":0,"summaries":paths,"per_cell":dict(cells)}
    p.emit(HERE/"mechanics_replay.json",receipt);print({k:receipt[k] for k in ("episodes","unique_seed_action_sequences","replayed_native_actions","summaries")},flush=True)
if __name__=="__main__":
    os.sched_setaffinity(0,{4,5});work()
