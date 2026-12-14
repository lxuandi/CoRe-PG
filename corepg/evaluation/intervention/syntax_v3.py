"""Representation-only recovery. Does not receive source, gold or another output.

The immutable v2 parser is tried first. Existing accepted graphs are never changed.
All fallback operations are logged, and missing/ambiguous graph content is rejected.
"""
import copy
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
from . import syntax_compat as v2
from .dvic_protocol import canonical, sha, check_graph, KINDS

POLICY = 'paged-independent-view-syntax/3.0-local'
require = v2.require


class PunctuationJSON:
    """Restricted JSON reader: never inserts/deletes string values or fields."""
    FIELDS = {'prg','nodes','edges','id','kind','label','actor','source','target','condition',
              'structure','loops','branches','parallel','branches_per_node','parallel_sections',
              'actorRef','actorRefType'}

    def __init__(self, text, changes):
        self.text, self.i, self.changes = text, 0, changes
        self.decoder = json.JSONDecoder()

    def ws(self):
        while self.i < len(self.text) and self.text[self.i].isspace(): self.i += 1

    def char(self):
        self.ws()
        return self.text[self.i:self.i+1]

    def mark(self, operation, **details):
        self.changes.append({'operation':operation, 'character_offset':self.i, **details})

    def key(self):
        self.ws()
        if self.char() == '"': return self.scalar()
        m = re.match(r'([A-Za-z_][A-Za-z0-9_]*)"?\s*:', self.text[self.i:])
        require(m and m[1] in self.FIELDS, 'unrecoverable_json_key_at:' + str(self.i))
        self.mark('restore_property_name_quotes', field=m[1])
        self.i += len(m[0])-1
        return m[1]

    def scalar(self):
        self.ws()
        try: value,end = self.decoder.raw_decode(self.text,self.i)
        except ValueError as exc: raise ValueError('unrecoverable_json_value_at:' + str(self.i)) from exc
        require(not isinstance(value,(list,dict)), 'unexpected_container_as_scalar')
        require(value is None or isinstance(value,(str,bool,int,float)), 'unexpected_json_scalar')
        if isinstance(value,float): require(value not in (float('inf'),float('-inf')) and value==value,'nonfinite_value')
        self.i=end
        return value

    def value(self):
        char=self.char()
        if char=='{': return self.obj()
        if char=='[': return self.array()
        require(bool(char),'missing_json_value')
        return self.scalar()

    def obj(self, implicit=False):
        if implicit: self.mark('restore_array_object_open_brace')
        else: self.i += 1
        obj={}
        if self.char()=='}': self.i+=1; return obj
        while True:
            key=self.key()
            require(isinstance(key,str),'invalid_json_property')
            require(self.char()==':','missing_json_colon_or_value_at:'+str(self.i))
            self.i+=1; value=self.value()
            if key in obj:
                require(canonical(obj[key])==canonical(value),'conflicting_duplicate_json_key:'+key)
                self.mark('identical_duplicate_json_field',field=key)
            obj[key]=value
            char=self.char()
            if char=='}': self.i+=1; return obj
            if not char: self.mark('close_terminal_json_object'); return obj
            require(char==',','unexpected_json_object_delimiter_at:'+str(self.i))
            self.i+=1
            if self.char()=='}': self.mark('remove_trailing_json_comma'); self.i+=1; return obj

    def array(self):
        self.i+=1; out=[]
        if self.char()==']': self.i+=1; return out
        while True:
            self.ws()
            # A quoted property followed by ':' inside an array is not a string value.
            implicit=bool(re.match(r'"(?:id|source)"\s*:',self.text[self.i:]))
            out.append(self.obj(True) if implicit else self.value())
            char=self.char()
            while char=='}' and isinstance(out[-1],dict):
                tail=self.text[self.i+1:].lstrip()
                require(tail.startswith((',',']','}')),'ambiguous_extra_json_closer')
                self.mark('remove_repeated_object_closer_inside_array');self.i+=1;char=self.char()
            if char==']': self.i+=1;return out
            if not char: self.mark('close_terminal_json_array');return out
            require(char==',','unexpected_json_array_delimiter_at:'+str(self.i))
            self.i+=1
            if self.char()==']':self.mark('remove_trailing_json_comma');self.i+=1;return out

    def parse(self):
        value=self.value()
        if self.char():
            require(all(c in '}] \r\n\t' for c in self.text[self.i:]),'unconsumed_json_content')
            self.mark('remove_extra_terminal_json_closers',suffix=self.text[self.i:])
        return value


def decode_id(value):
    if value.startswith('"') and value.endswith('"'):
        try:
            decoded=json.loads(value)
            if isinstance(decoded,str):return decoded
        except ValueError:pass
    return value


def aliases_for(nodes):
    """IDs are authoritative; alternative names must match a unique declaration."""
    table={}; ids={n['id'] for n in nodes}
    def add(alias,nid):
        if alias and alias.strip():table.setdefault(alias,set()).add(nid)
    for n in nodes:
        nid,kind,label,actor=n['id'],n['kind'],n['label'],n.get('actor','')
        add(nid,nid);add(json.dumps(nid,ensure_ascii=False),nid)
        if label.strip():add(label,nid);add(json.dumps(label,ensure_ascii=False),nid)
        add(nid+' '+kind,nid)
        if label.strip():
            add(nid+' '+kind+' '+label,nid)
            add(nid+' '+kind+' '+json.dumps(label,ensure_ascii=False),nid)
        add(nid+' '+kind+' '+json.dumps(label,ensure_ascii=False)+' | '+json.dumps(actor,ensure_ascii=False),nid)
    for nid in ids:table[nid]={nid}
    return {k:next(iter(v)) for k,v in table.items() if len(v)==1}


def normalize_graph(graph,changes):
    graph=copy.deepcopy(graph)
    require(isinstance(graph,dict),'graph_not_object')
    if 'structure' in graph:
        meta=graph['structure']
        allowed={'loops','branches','parallel','branches_per_node','parallel_sections'}
        require(isinstance(meta,dict) and set(meta)<=allowed and all(type(v) in (int,float) and v>=0 for v in meta.values()),
                'unknown_graph_metadata')
        changes.append({'operation':'retain_unscored_declared_structure_counts','value':graph.pop('structure')})
    require(set(graph)=={'nodes','edges'},'unexpected_graph_fields')
    require(isinstance(graph['nodes'],list) and isinstance(graph['edges'],list),'graph_arrays_required')
    for index,node in enumerate(graph['nodes']):
        require(isinstance(node,dict),'node_not_object')
        for field in ('actorRef','actorRefType'):
            if field in node:
                require(node[field]=='','nonempty_unsupported_actor_reference')
                changes.append({'operation':'retain_empty_actor_metadata','node_index':index,'field':field,'value':node.pop(field)})
        if isinstance(node.get('kind'),str) and node['kind'].lower() in KINDS|{'waiting'} and node['kind'] != node['kind'].lower():
            changes.append({'operation':'case_normalize_reserved_node_kind','node_index':index,'original':node['kind']})
            node['kind']=node['kind'].lower()
    # Validate node declarations using v2 before they can supply endpoint aliases.
    nodes=v2.normalize_graph({'nodes':copy.deepcopy(graph['nodes']),'edges':[]},[])
    # v2 may encode invalid local IDs; aliases must refer to original literal identities.
    del nodes
    table=aliases_for(graph['nodes']); ids={n['id'] for n in graph['nodes']}
    for index,edge in enumerate(graph['edges']):
        require(isinstance(edge,dict),'edge_not_object')
        require({'source','target'}<=set(edge),'missing_edge_endpoint_field')
        require(set(edge)<={'source','target','kind','condition'},'unexpected_edge_fields')
        if 'condition' not in edge:
            edge['condition']=''
            changes.append({'operation':'absent_edge_condition_is_empty','edge_index':index})
        if 'kind' not in edge:
            # This input protocol permits sequence edges only; no new relationship is inserted.
            edge['kind']='sequence'
            changes.append({'operation':'absent_control_edge_kind_is_sequence','edge_index':index})
        for field in ('source','target'):
            endpoint=edge[field]
            require(isinstance(endpoint,str) and endpoint.strip(),'empty_or_invalid_endpoint')
            if endpoint not in ids:
                require(endpoint in table,'undeclared_or_ambiguous_endpoint:'+endpoint)
                edge[field]=table[endpoint]
                changes.append({'operation':'unique_declared_endpoint_alias','edge_index':index,'field':field,
                                'original':endpoint,'declared_id':edge[field]})
    return v2.normalize_graph(graph,changes)


def split_actor(body,changes,line_number):
    try:return v2.split_actor(body)
    except ValueError:pass
    # Only an absent optional actor is assigned the protocol's empty default.
    if body.rstrip().endswith('|'):
        label,literal=v2.quoted_or_literal(body.rstrip()[:-1])
        changes.append({'operation':'absent_optional_actor','line':line_number})
        return label,'',literal
    dec=json.JSONDecoder()
    try:
        label,end=dec.raw_decode(body)
        rest=body[end:].strip()
        actor=json.loads(rest)
    except ValueError:raise ValueError('ambiguous_actor_separator')
    require(isinstance(label,str) and isinstance(actor,str),'nonstring_label_actor')
    changes.append({'operation':'restore_separator_between_two_explicit_strings','line':line_number})
    return label,actor,False


def org_node(line,changes,line_number):
    try:
        node,literal=v2.org_node(line)
        if literal:changes.append({'operation':'literal_org_string','line':line_number})
        return node
    except ValueError:pass
    candidates=[];body=line[5:]
    for match in re.finditer(r'\s+(action|start|end|xor|or|and|waiting)\s+',body,re.I):
        node_id=body[:match.start()].strip();local=[]
        try:label,actor,_=split_actor(body[match.end():],local,line_number)
        except ValueError:continue
        if node_id:
            candidates.append((dict(id=node_id,kind=match[1].lower(),label=label,actor=actor),local))
    require(len(candidates)==1,'ambiguous_or_invalid_node_line:'+line[:120])
    node,events=candidates[0];changes.extend(events)
    return node


def condition_value(text):
    text=text.strip()
    if not text:return ''
    if text.startswith('"'):
        value=json.loads(text);require(isinstance(value,str),'nonstring_guard');return value
    require(text not in {'END_ORG','ORG/1'} and not any(c in text for c in '\r\n"|') and '->' not in text,'ambiguous_guard_string')
    return text


def org_edge(line,nodes,changes,line_number):
    body=line[5:].strip(); table=aliases_for(nodes); possibilities=[]
    for alias,source in table.items():
        if not body.startswith(alias):continue
        tail=body[len(alias):].lstrip()
        if not tail.startswith('->'):continue
        rest=tail[2:].strip()
        try:prefix,rest=v2.prefix_guard(rest)
        except ValueError:continue
        for target_alias,target in table.items():
            if not rest.startswith(target_alias):continue
            suffix=rest[len(target_alias):]
            if suffix and not suffix[0].isspace():continue
            try:guard=condition_value(suffix)
            except ValueError:continue
            if prefix is not None and guard and guard!=prefix:continue
            condition=prefix or guard
            edge=dict(source=source,target=target,kind='sequence',condition=condition)
            direct=(alias==source and target_alias==target)
            possibilities.append((edge,alias,target_alias,direct,prefix,suffix))
    # Longest lexical endpoint is not assumed: conflicting decompositions remain invalid.
    chosen=possibilities
    by={canonical(x[0]):x for x in chosen}
    require(len(by)==1,'undeclared_or_ambiguous_edge:'+line[:180])
    edge,alias,target_alias,direct,prefix,suffix=next(iter(by.values()))
    if alias!=edge['source'] or target_alias!=edge['target']:
        changes.append({'operation':'unique_declared_endpoint_alias','line':line_number,
                        'source_expression':alias,'target_expression':target_alias,'source_id':edge['source'],'target_id':edge['target']})
    if suffix.strip() and not suffix.strip().startswith('"'):
        changes.append({'operation':'literal_explicit_guard','line':line_number,'value':suffix.strip()})
    if prefix is not None:changes.append({'operation':'explicit_inline_guard_to_condition','line':line_number})
    if not suffix.strip() and prefix is None:changes.append({'operation':'absent_edge_condition_is_empty','line':line_number})
    return edge


def parse_org(text,changes):
    lines=[line.strip() for line in text.splitlines() if line.strip()]
    require(lines,'empty_org')
    if lines[0]=='ORG/1':lines=lines[1:]
    else:changes.append({'operation':'absent_org_header'})
    if lines and lines[-1]=='END_ORG':lines=lines[:-1]
    elif lines and lines[-1].endswith(' END_ORG'):
        prefix=lines[-1][:-len(' END_ORG')]
        quoted=False;escaped=False
        for char in prefix:
            if escaped:escaped=False
            elif quoted and char=='\\':escaped=True
            elif char=='"':quoted=not quoted
        require(not quoted,'terminator_inside_unclosed_string')
        lines[-1]=prefix.rstrip()
        changes.append({'operation':'separate_explicit_final_org_terminator','line':len(lines)})
    else:changes.append({'operation':'absent_org_terminator_at_eos'})
    nodes=[];edge_lines=[]
    for i,line in enumerate(lines,1):
        if line.startswith('NODE '):nodes.append(org_node(line,changes,i))
        elif line.startswith('EDGE '):edge_lines.append((i,line))
        else:raise ValueError('unconsumed_org_line:'+line[:120])
    v2.normalize_graph({'nodes':copy.deepcopy(nodes),'edges':[]},[])
    edges=[org_edge(line,nodes,changes,i) for i,line in edge_lines]
    return normalize_graph({'nodes':nodes,'edges':edges},changes)


def interpret(raw,view,*,finish_reason,hit_output_limit):
    old=v2.interpret(raw,view,finish_reason=finish_reason,hit_output_limit=hit_output_limit)
    if old['ready_for_alignment']:
        return dict(old,policy=POLICY,accepted_by='frozen_v2_unchanged')
    result={'policy':POLICY,'status':old['status'],'ready_for_alignment':False,
            'raw_completion_sha256':sha(raw),'v2_error':old.get('error'),'changes':[]}
    if hit_output_limit or finish_reason!='eos':return dict(result,error=old.get('error'))
    try:
        require(isinstance(raw,str) and 0<len(raw.encode('utf-8'))<=2_000_000,'invalid_output_size')
        text=v2.outer_text(raw,result['changes'])
        if view=='prg':
            obj=PunctuationJSON(text,result['changes']).parse()
            require(isinstance(obj,dict) and set(obj)=={'prg'},'exactly_one_requested_view_required')
            graph=normalize_graph(obj['prg'],result['changes'])
        else:
            require(view=='org','unknown_view');graph=parse_org(text,result['changes'])
        return dict(result,status='recovered_v3',ready_for_alignment=True,graph=graph,
                    graph_sha256=sha(canonical(graph)),interpretation_is_not_a_semantic_score=True)
    except (ValueError,TypeError,KeyError,RecursionError) as exc:
        return dict(result,error=str(exc),changes_are_unaccepted_candidates=True)
