"""Lazy actor-only GRU adapter; exclusively called inside original update guard."""
import hashlib
import inspect
import json
import os
from pathlib import Path


def _require_owned_lock(path):
    st=Path(path).stat();expected=(os.major(st.st_dev),os.minor(st.st_dev),st.st_ino)
    for line in Path('/proc/locks').read_text().splitlines():
        fields=line.split()
        if len(fields)<6 or fields[1]!='FLOCK' or fields[3]!='WRITE':continue
        device=fields[5].split(':')
        if len(device)==3 and int(fields[4])==os.getpid():
            actual=(int(device[0],16),int(device[1],16),int(device[2]))
            if actual==expected:return
    raise RuntimeError('GRU update adapter requires this process to own the original full-update flock')


class UpdateAdapter:
    def __init__(self,row,lock):
        self.row=row;self.lock=Path(lock);self.models=None;self.actor=None;self.reference=None;self.state=None
        self.proof={'active':True,'variant':'actor_only_GRU_graph','first_active_cap':row['first_active_cap'],
            'completed_updates':0,'optimizer_microsteps':0,'lazy_initialized':False,'closed':False,
            'existing_full_update_mutex_owner_checks':0,'original_update_sha256':row['original_update_sha256'],
            'graph_proof':None,'active_logged':False,'collector_original_models_unchanged':True,
            'numeric_admission':row['numeric_admission']}

    def wrap(self,original):
        assert hashlib.sha256(inspect.getsource(original).encode()).hexdigest()==self.row['original_update_sha256']
        def update(model,reference,optimizer,rollout,**kwargs):
            if self.proof['closed']:raise RuntimeError('Closed GRU update adapter')
            _require_owned_lock(self.lock);self.proof['existing_full_update_mutex_owner_checks']+=1
            if self.state is None:
                from gru_graph_actor_runtime import build
                ids=tuple(id(p) for p in model.parameters())
                self.actor,self.reference,graph,self.state=build(model,reference)
                assert self.reference is reference and tuple(id(p) for p in model.parameters())==ids
                self.models=(model,reference);self.proof['graph_proof']=graph;self.proof['lazy_initialized']=True
            assert model is self.models[0] and reference is self.models[1]
            result=original(self.actor,self.reference,optimizer,rollout,**kwargs)
            assert result[0]==32
            self.proof['completed_updates']+=1;self.proof['optimizer_microsteps']+=result[0]
            if not self.proof['active_logged']:
                graph=self.proof['graph_proof']
                print(json.dumps({'event':'GRU_GRAPH_ACTIVE','pid':os.getpid(),
                    'first_active_cap':self.row['first_active_cap'],'completed_updates':1,
                    'graph_calls':graph['graph_calls'],'fallback_calls':graph['fallback_calls'],
                    'capture_resident_bytes':graph['resident_capture_bytes_conservative_sum'],
                    'graph_active':graph['graph_calls']['actor']>0}),flush=True)
                self.proof['active_logged']=True
            return result
        return update

    def close(self):
        if self.proof['closed']:return
        if self.state is not None:self.state.close()
        self.proof['closed']=True
        self.actor=None;self.reference=None;self.state=None;self.models=None
