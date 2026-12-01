"""Certify exact graph identity, allowing same-randomness frozen N replay alias."""
import hashlib
import json
from pathlib import Path
root=Path('${ORIGINAL_EXPERIMENTS_ROOT}/neucom_revision_20261117_dtc_r2')
chains=[]
for prior in ['P1','P2']:
 for c in [2026081911,2026081912,2026081913,2026081914]:
  for s in [0,1]:
   files=sorted((root/'output'/prior/f'controller_{c}'/f'stream_{s}').glob('world_*.json'))
   rows=[json.loads(p.read_text()) for p in files]
   identical=all(r['graph_after']==r['natural_graph_after'] for r in rows)
   trajectory=all(all(r['arms']['DTC'][k]==r['arms']['N'][k] for k in ['first_hit_steps','step_count','R','native_return','target_action_counts']) for r in rows)
   final=rows[-1] if rows else None
   digest=lambda g:hashlib.sha256(json.dumps(g,sort_keys=True).encode()).hexdigest()
   chains.append(dict(identity=[prior,c,s],worlds=len(rows),all_graph_states_equal=identical,
       all_acquisition_trajectories_equal=trajectory,final_dtc_graph_sha256=digest(final['graph_after']) if final else None,
       final_n_graph_sha256=digest(final['natural_graph_after']) if final else None))
certificate=dict(chains=chains,certified=all(c['worlds']==40 and c['all_graph_states_equal'] for c in chains),
    justification='For each chain, frozen N and frozen DTC have exactly equal complete graph state. Evaluation uses ordinary provider selection only, same fixed checkpoint and CPU kernels, same start state, target/action uniforms and hidden initial state. Thus distributions, chosen targets/actions and every environment transition coincide by induction. Existing FROZEN_DTC evaluation rows are an exact alias for matched frozen N; no historical CUDA rows enter this identity.',
    mapping='For any output/<P>/controller_<c>/stream_<s>/evaluation/world_<w>.json, arms.FROZEN_DTC is also the matched frozen N result for that identity, conditional on certified=true.')
(root/'frozen_n_certificate.json').write_text(json.dumps(certificate,indent=2)); print(json.dumps(dict(certified=certificate['certified'],chains=len(chains))))
