"""Offline reuse only for the same sample/version and identical labelled graphs.

No fuzzy match, gold inference, approximate graph similarity, or model names are
used. Different local IDs are allowed only with one verified graph isomorphism.
"""
import copy
from collections import Counter, defaultdict
from .syntax_v3 import require, canonical


def attrs(node):
    return tuple(node[k] for k in ('kind','label','actor'))


def graph_signature(graph):
    nodes={n['id']:n for n in graph['nodes']}
    return (tuple(sorted(Counter(attrs(n) for n in nodes.values()).items())),
            tuple(sorted(Counter((attrs(nodes[e['source']]),attrs(nodes[e['target']]),e['kind'],e['condition'])
                                 for e in graph['edges']).items())))


def labeled_identity(graph):
    return canonical({'nodes':sorted(graph['nodes'],key=lambda n:n['id']),
                      'edges':sorted(graph['edges'],key=canonical)})


def unique_isomorphism(target,source,max_states=20000):
    if graph_signature(target)!=graph_signature(source):return None,'different_labelled_graph'
    # Exact same representation is the unit already shared by the original judge.
    if labeled_identity(target)==labeled_identity(source):
        return {n['id']:n['id'] for n in target['nodes']},'same_graph_and_ids'
    tn={n['id']:n for n in target['nodes']};sn={n['id']:n for n in source['nodes']}
    def edge_maps(g):
        out=defaultdict(Counter)
        for e in g['edges']:out[(e['source'],e['target'])][(e['kind'],e['condition'])]+=1
        return out
    te,se=edge_maps(target),edge_maps(source)
    def neighborhood(n,nodes,edges):
        incoming=Counter();outgoing=Counter()
        for (a,b),labels in edges.items():
            if a==n:
                for label,count in labels.items():outgoing[(attrs(nodes[b]),label)]+=count
            if b==n:
                for label,count in labels.items():incoming[(attrs(nodes[a]),label)]+=count
        return attrs(nodes[n]),tuple(sorted(incoming.items())),tuple(sorted(outgoing.items()))
    candidate={t:[s for s in sn if neighborhood(t,tn,te)==neighborhood(s,sn,se)] for t in tn}
    if any(not x for x in candidate.values()):return None,'different_neighborhoods'
    found=[];visits=0;bounded=False
    def search(mapping,used):
        nonlocal visits,bounded
        visits+=1
        if visits>max_states:bounded=True;return
        if len(found)>=2:return
        if len(mapping)==len(tn):found.append(dict(mapping));return
        remaining=[t for t in tn if t not in mapping]
        t=min(remaining,key=lambda x:(len([s for s in candidate[x] if s not in used]),-sum(1 for u in mapping if te.get((u,x)) or te.get((x,u))),x))
        for s in candidate[t]:
            if s in used or te.get((t,t),Counter())!=se.get((s,s),Counter()):continue
            if any(te.get((t,u),Counter())!=se.get((s,v),Counter()) or te.get((u,t),Counter())!=se.get((v,s),Counter())
                   for u,v in mapping.items()):continue
            mapping[t]=s;used.add(s);search(mapping,used);used.remove(s);del mapping[t]
            if bounded or len(found)>=2:return
    search({},set())
    if bounded:return None,'isomorphism_search_bound'
    if len(found)!=1:return None,'ambiguous_isomorphism' if found else 'not_isomorphic'
    return found[0],'unique_labelled_graph_isomorphism'


def project_alignment(target,source,graph_answer,mapping):
    source_nodes={m['id']:m for m in graph_answer['nodes']}
    nodes={}
    for n in target['nodes']:
        a=source_nodes[mapping[n['id']]]
        record={'key':a['key'],'reason':a['reason']}
        if a['equivalent_label'] is not None:record['equivalent_label']=a['equivalent_label']
        nodes[n['id']]=record
    # Guard normalization is transferred only along an exactly matching edge.
    changes={}
    for c in graph_answer['conditions']:
        e=source['edges'][int(c['edge_id'][1:])-1]
        changes[(e['source'],e['target'],e['kind'],e['condition'])]=c
    conditions=[]
    for e in target['edges']:
        c=changes.get((mapping[e['source']],mapping[e['target']],e['kind'],e['condition']))
        if c is not None:
            conditions.append({'source':e['source'],'target':e['target'],'original':e['condition'],
                               'equivalent':c['equivalent'],'reason':c['reason']})
    return {'nodes':nodes,'conditions':conditions}


def alignment_effect(alignment):
    return canonical({'nodes':{k:{f:v[f] for f in ('key','equivalent_label') if f in v} for k,v in alignment['nodes'].items()},
                      'conditions':sorted([{k:c[k] for k in ('source','target','original','equivalent')}
                                           for c in alignment['conditions']],key=canonical)})


def choose(graph,version,bank,preferred=None):
    if preferred:
        source=next((x for x in bank if x['graph_id']==preferred and version in x['versions']),None)
        if source and source['status']=='reviewed':
            require(labeled_identity(graph)==labeled_identity(source['graph']),'Preferred graph differs from original judge input')
            mapping={n['id']:n['id'] for n in graph['nodes']}
            return project_alignment(graph,source['graph'],source['answer'],mapping),source,'original_judge_alignment'
        if source and source['status'] in {'needs_review','invalid_graph_judgment'}:
            return None,source,source['status']
    candidates=[]
    for source in bank:
        if source['status']!='reviewed' or version not in source['versions']:continue
        mapping,method=unique_isomorphism(graph,source['graph'])
        if mapping is not None:
            aligned=project_alignment(graph,source['graph'],source['answer'],mapping)
            candidates.append((aligned,source,method))
    if not candidates:return None,None,'alignment_required'
    effects={alignment_effect(x[0]) for x in candidates}
    if len(effects)!=1:return None,None,'conflicting_existing_alignments'
    return candidates[0]
