def ring_alerts(mol):
    rings=mol.GetRingInfo().AtomRings()
    unseen=set(range(len(rings)));hits=set()
    while unseen:
        group={unseen.pop()};front=list(group)
        while front:
            i=front.pop()
            linked={j for j in unseen if set(rings[i])&set(rings[j])}
            group.update(linked);unseen.difference_update(linked);front.extend(linked)
        for code,allowed in [('SA18_gen',1),('SA19_gen',0)]:
            aromatic=[rings[i] for i in group if sum(not mol.GetAtomWithIdx(a).GetIsAromatic() for a in rings[i])<=allowed]
            hetero=any(mol.GetAtomWithIdx(a).GetAtomicNum()!=6 for r in aromatic for a in r)
            if len(aromatic)>=3 and hetero==(code=='SA19_gen'):hits.add(code)
    return hits

