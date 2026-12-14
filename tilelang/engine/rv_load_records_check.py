# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Finite evidence reader. No file, runtime, SDK, selector or trace producer."""
from .rv_contracts import digest
from .rv_counter_period import u32
from .rv_mapping_types import wire_equal
from .rv_native_facts import need

VERSION = 'rv-load-instances-v1'
STRINGS = ('build','module','run','dispatch','tls','F','submit_object','completion_object',
           'engine','arithmetic_object','vsdma_object')
NUMBERS = ('process','worker','core','tls_generation','lifetime','submission_generation',
           'completion_generation','port','epoch','arithmetic_generation','vsdma_generation')
RIGHTS = ('last_read','source_release','target_reuse','device_visible','configuration_return',
          'credit_return','host_visible')
# A strict finite, one-copy normal path. The ordering certificate is synthetic.
# Issue return and the device path are separate successors of acceptance.
ORDER = (('issue','encode','store','queue','issue_return','snapshot','compare','wait_return'),
         ('queue','dequeue','execute','publish','compare'))
FIELDS = {
    'issue': dict(before='pair',after='pair',threshold='int',temporary='pair',
                  configuration='hash',mode='str',reset='bool',other_writers='bool'),
    'encode': dict(preserved='bool',children='int',payload='hash'),
    'store': dict(checker='bool',storer='str',context='str',child='str',registration='int',
                  write_set='str',borrowed='bool'),
    'queue': dict(atomic='bool',accepted='bool',order='int',late='bool'),
    'issue_return': dict(normal='bool'),
    'dequeue': dict(order='int'), 'execute': dict(path='str',success='bool'),
    'publish': dict(producer='str',previous='pair',completion='pair',epoch='int'),
    'snapshot': dict(origin='str',target='pair',generation='int',tag='int',engine='int'),
    'compare': dict(target='pair',completion='pair',arithmetic='bool',dma='bool',vsdma='bool'),
    'wait_return': dict(normal='bool',joined='bool',error='bool',outstanding='bool',
                        residual_observer='bool',**{k:'bool' for k in RIGHTS}),
}
CLOSED = dict(real='UNKNOWN',SDK_wait_binding='UNBOUND',execution_allowed=False)


def typed(value, kind):
    if value is None:
        return
    if kind=='int':
        u32(value)
    elif kind=='pair':
        need(type(value) is list and len(value)==2,'counter pair')
        for v in value:
            u32(v)
    elif kind=='bool':
        need(type(value) is bool, 'flag')
    else:
        need(type(value) is str and 0<len(value)<=256,'identity')
        if kind=='hash':
            need(len(value)==64 and not set(value)-set('0123456789abcdef'),'digest')


def subject(view):
    """Bind a position correspondence after validating both assignments upstream."""
    from .rv_load_reference_check import VERSION as SOURCE
    need(view['version']==SOURCE and view['execution_allowed'] is False
         and view['SDK_wait_binding']=='UNBOUND' and view['real']=='UNKNOWN'
         and len(view['roles'])==3, 'unverified reference')
    a,b,c = view['roles']
    need(len({v['source'] for v in (a,b,c)})==3, 'duplicate role')
    rows = []
    for pos,v in enumerate((a,b)):
        s = v['serial']
        need(wire_equal(s['rank'],pos) and [c['source'],pos] in v['consumers']
             and s['call']['name']=='rvt_dma_ld' and s['issue']<s['wait']<c['serial']['issue'],
             'not a serial load')
        rows.append(dict(definition=digest([v['source'],v['value'],v['iteration'],v['consumers']]),
                         configuration=digest([s['generations'],s['descriptors']]),
                         payload=digest([s['address'],s['end'],s['accesses'],s['call']]),
                         needs=dict(configuration=s['wait'],ordered_read=[c['source'],pos],
                                    serial_issue=c['serial']['issue'])))
    return dict(version=VERSION, scope='serial_pair_only', reference=digest(view),loads=rows)


def unpack(root, trace, host_pin):
    """Validate types and split by role. Never sort timestamps into a causal trace."""
    need(type(trace) is dict and trace['version']==VERSION and trace['subject']==digest(root),
         'foreign program or reference')
    domain = trace['domain']
    keys = {'version','subject','domain'}
    if domain=='missing':
        need(set(trace)==keys,'unexpected data')
        return None
    if domain=='historical_host_only':
        host = trace['host']
        need(set(trace)==keys|{'host'} and host_pin==digest(host)
             and set(host)=={'run','record','source','kernel','runtime','inputs','calls','numeric'}
             and type(host['calls']) is list and all(type(t) is list and len(t)==2
             and type(t[0]) is str and type(t[1]) is bool for t in host['calls'])
             and type(host['numeric']) is dict,'unbound host projection')
        for k in ('run','record','source','kernel','runtime'):
            typed(host[k],'hash')
            need(host[k] is not None,'missing host binding')
        return None
    need(domain=='synthetic_test' and host_pin is None and set(trace)==keys|{
        'identity','submitted','completed','prefix','provenance','complete','loss','events'},
        'untrusted instance domain')
    ident = trace['identity']
    need(type(ident) is dict and set(ident)==set(STRINGS+NUMBERS), 'composite identity')
    for k in ident:
        typed(ident[k],'str' if k in STRINGS else 'int')
    need(ident['engine'] in (None,'dma'), 'not a DMA load')
    for k in ('submitted','completed'):
        typed(trace[k],'pair')
    for k in ('complete','loss'):
        typed(trace[k],'bool')
    for k in ('prefix','provenance'):
        typed(trace[k],'str')
    events = trace['events']
    need(type(events) is list, 'event list')
    if len(events)>64:
        raise OverflowError('trace bound')
    by_role = {row['definition']:{} for row in root['loads']}
    previous = -1
    for e in events:
        need(type(e) is dict and set(e)=={'seq','identity','role','copy','kind','fields'}
             and type(e['identity']) is dict and set(e['identity'])==set(ident),'subject schema')
        for k,value in e['identity'].items():
            typed(value,'str' if k in STRINGS else 'int')
            need(value is None or ident[k] is None or wire_equal(value,ident[k]),
                 'subject or generation change')
        kind, fields = e['kind'],e['fields']
        row = by_role[e['role']]
        need(type(e['seq']) is int and previous<e['seq']<2**32 and kind not in row,
             'unordered or repeated observation')
        previous = e['seq']
        typed(e['copy'],'str')
        need(e['copy'] is not None and type(fields) is dict and set(fields)<=set(FIELDS[kind]),
             'command or field shape')
        for name, value in fields.items():
            typed(value,FIELDS[kind][name])
        # Missing rights do not erase a separately established publication.
        if kind=='wait_return':
            e = dict(e, fields={**dict.fromkeys(RIGHTS), **fields})
        row[kind] = e
    return list(by_role.values())


def envelope(root,trace,rows):
    return dict(CLOSED,version=VERSION,subject=digest(root),records=digest(trace),
                domain=trace['domain'], observed='host_API_only' if trace['domain']=='historical_host_only'
                else 'none', chains=rows)


def empty(root):
    return [dict(role=x['definition'],status='UNKNOWN',reason='no_command_instances',
                 rights=dict.fromkeys(RIGHTS,'UNKNOWN')) for x in root['loads']]


def _reference(root,t,parts):
    """Backward proof from each wait comparison to a unique accepted copy."""
    initial = t['submitted']
    anchored = (all(x is not None for x in t['identity'].values()) and
                t['identity']['engine']=='dma' and initial is not None and t['completed']==initial
                and t['prefix']=='drained_same_epoch' and t['provenance']=='synthetic_total_order'
                and t['loss'] is False)
    seen = set()
    rows = []
    for i,row in enumerate(parts):
        role = root['loads'][i]
        out = dict(role=role['definition'],status='UNKNOWN',reason='missing_events',
                   rights=dict.fromkeys(RIGHTS,'UNKNOWN'))
        rows.append(out)
        ids = {e['copy'] for e in row.values()}
        need(len(ids)<=1 and not seen.intersection(ids),'crossed copies')
        seen.update(ids)
        if t['complete'] is True and t['loss'] is False:
            need(row.keys()==FIELDS.keys(),'missing complete events')
        if t['provenance']!='synthetic_total_order':
            out['reason']='no_causal_order'
            continue
        if parts[0] and i and 'wait_return' in parts[0] and 'issue' in row:
            need(parts[0]['wait_return']['seq']<row['issue']['seq'],'overlap in serial control')
        for lane in ORDER:
            marks = [row[k]['seq'] for k in lane if k in row]
            need(marks==sorted(marks),'inverted causality')
        if row.keys()!=FIELDS.keys() or any(row[k]['fields'].get(f) is None
                                           for k in row for f in FIELDS[k] if f not in RIGHTS):
            anchored = False
            continue
        fields = {k:e['fields'] for k,e in row.items()}
        q = fields['issue']
        snap = fields['snapshot']
        store = fields['store']
        enc = fields['encode']
        queue = fields['queue']
        end = fields['wait_return']
        pub = fields['publish']
        comp = fields['compare']
        need(q['configuration']==role['configuration'] and enc['payload']==role['payload']
             and queue['order']==fields['dequeue']['order'] and
             snap['target']==comp['target'] and snap['origin']=='current'
             and queue['accepted'] and queue['atomic'] and store['checker']
             and fields['issue_return']['normal'] and fields['execute']['success']
             and end['normal'] and not end['error'] and snap['engine']==0,
             'contradictory normal trace')
        low = q['before']
        high = [low[0],low[1]+1]
        regular = not (q['other_writers'] or q['reset'] or q['threshold'] in high or high[1]>=2**32)
        if regular:
            need(high==q['temporary'] and high==q['after']==comp['target'], 'wrong counter lineage')
        if i:
            prev = parts[0]
            for k,name in [('snapshot','generation'),('queue','order')]:
                if k in prev and prev[k]['fields'].get(name) is not None:
                    need(fields[k][name]>prev[k]['fields'][name], 'reused order')
        continuous = all(wire_equal(event['identity'],t['identity']) for event in row.values())
        linked = (continuous and anchored and regular and low==[initial[0],initial[1]+i] and
                  q['mode'] in ('current','snapshot','history') and store['write_set']=='preserved'
                  and not store['borrowed'] and enc['preserved'] and enc['children']==1 and
                  not queue['late'] and fields['execute']['path']=='normal_data'
                  and pub['producer'] in ids and pub['epoch']==t['identity']['epoch'] and
                  end['joined'] and not end['outstanding'] and not end['residual_observer'] and
                  all(comp[k] for k in ('arithmetic','dma','vsdma')))
        if linked:
            need(pub['previous']==low and pub['completion']==high==comp['completion'],
                 'publication mismatch')
        anchored = linked
        if linked:
            out.update(status='MATCHED_UNDER_CONTRACT',reason='single_copy',
                       rights={k:('RECORDED' if end[k] else 'UNKNOWN') for k in RIGHTS})
        else:
            out['reason']='open_lineage'
    return rows


def rejected(view, trace, host_pin):
    """A later contradiction cannot by itself invalidate an isolated earlier cut.

    Keep the enclosing verdict INVALID. Never split an ambiguous copy or a
    reused role to manufacture a partial observation.
    """
    result = dict(CLOSED,version=VERSION,status='INVALID')
    try:
        root = subject(view)
        events = trace['events']
        if trace['domain']!='synthetic_test' or type(events) is not list or len(events)>64:
            return result
        first, second = (r['definition'] for r in root['loads'])
        stop = next(i for i,e in enumerate(events) if e['kind']=='wait_return')+1
        if (not all(e['role']==first for e in events[:stop]) or
                not all(e['role']==second and e['copy']!=events[0]['copy']
                        and type(e['seq']) is int and e['seq']>events[stop-1]['seq']
                        for e in events[stop:])):
            return result
        partial = dict(trace,complete=False,events=events[:stop])
        parts = unpack(root,partial,host_pin)
        row = _reference(root,partial,parts)[0]
        if row['status']=='MATCHED_UNDER_CONTRACT':
            result['first_prefix'] = dict(subject=digest(root), records=digest(partial), chain=row)
    except (AttributeError,LookupError,TypeError,ValueError,StopIteration,RecursionError,OverflowError):
        pass
    return result


def independent(view,trace,*,host_pin=None):
    """Recover coverage and failure status without the forward adapter."""
    try:
        root = subject(view)
        parts = unpack(root,trace,host_pin)
        return envelope(root,trace,empty(root) if parts is None else _reference(root,trace,parts))
    except OverflowError:
        return dict(CLOSED,version=VERSION,status='BOUNDED')
    except (TypeError,KeyError,IndexError,ValueError,AttributeError,RecursionError):
        return rejected(view,trace,host_pin)


def verify(view,trace,result,*,host_pin=None):
    """Independently re-establish both chains, including partial coverage."""
    try:
        root = subject(view)
        parts = unpack(root,trace,host_pin)
        rows = empty(root) if parts is None else _reference(root,trace,parts)
        need(wire_equal(envelope(root,trace,rows),result),'incorrect evidence summary')
        return 'MATCHED'
    except (TypeError,KeyError,IndexError,ValueError,AttributeError,RecursionError,OverflowError):
        return 'INVALID'
