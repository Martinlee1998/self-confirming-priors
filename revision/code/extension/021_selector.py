"""Exact copied adaptive follow/instrument functions; only E/G requested."""
def follow(base, provider, mask, hist, world, used_masks, used_pairs):
    keymask = base._mask_key(mask)
    if keymask in used_masks or len(used_pairs) >= base.PROTOCOL['pair_memory']['max_challenges_per_world']:
        return []
    mass = provider.distribution(mask, 0)
    options=[]
    for k, r in sorted(hist.items()):
        a,b=r['pair']; i,j=base.TARGETS.index(a),base.TARGETS.index(b)
        if (k in used_pairs or r.get('attempts',0)==0 or r.get('extra_offers',0)>=3
            or r['cooldown_until_world']>=world or mask[a] or mask[b] or min(mass[i],mass[j])<=0):
            continue
        if provider.graph.probability(i,j)!=0.5 or provider.graph.probability(j,i)!=0.5:
            continue
        options.append(dict(pair=(a,b),pair_key=k,mask=keymask,probe_target=a,blocker=b,
            evidence_edge=[a,b],evidence_edge_probability_before=0.5,
            decision_impact=0.0,neutral_follow=True))
    return options

def instrument(base, arm):
    original=base._select_target
    calls=[]
    def choose(provider, mask, u, mode, hist, world, used_masks, used_pairs):
        first=not calls
        opts=follow(base,provider,mask,hist,world,used_masks,used_pairs)
        ordinary_first=first and arm in ('G','GF')
        if ordinary_first:
            choice=(provider.select(mask,0,u),None,False)
        elif opts and arm in ('F','GF'):
            pick=opts[min(int(u*len(opts)),len(opts)-1)]
            choice=(pick['probe_target'],pick,True)
        else:
            choice=original(provider,mask,u,mode,hist,world,used_masks,used_pairs)
        calls.append({'mask':base._mask_key(mask),'first':first,'ordinary_gate':ordinary_first,
                      'neutral_options':[item['pair_key'] for item in opts],
                      'chosen_pair':choice[1]['pair_key'] if choice[1] else None,
                      'target':choice[0]})
        return choice
    return original,choose,calls
