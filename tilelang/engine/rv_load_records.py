# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Read a pinned host projection or synthetic events. No source of real credentials."""
from .rv_counter_period import threshold_branch
from .rv_load_records_check import (CLOSED, FIELDS, RIGHTS, VERSION, empty, envelope, rejected, subject,
                                    unpack, verify)
from .rv_native_facts import need


def _forward(root,trace,observations):
    current = trace['submitted']
    stable = (trace['provenance']=='synthetic_total_order' and trace['loss'] is False
              and trace['prefix']=='drained_same_epoch' and current is not None
              and current==trace['completed'] and trace['identity']['engine']=='dma'
              and None not in trace['identity'].values())
    rows = []
    consumed = set()
    last_wait = last_snapshot = last_entry = -1
    for role,events in zip(root['loads'],observations):
        row = dict(role=role['definition'],status='UNKNOWN',reason='missing_events',
                   rights=dict.fromkeys(RIGHTS,'UNKNOWN'))
        rows.append(row)
        if trace['provenance']!='synthetic_total_order':
            row['reason']='no_causal_order'
            continue
        if len(events)!=len(FIELDS) or any(None is e['fields'].get(k)
                for e in events.values() for k in FIELDS[e['kind']] if k not in RIGHTS):
            stable = False
            continue
        # Queue acceptance forks into the host return and worker paths.
        host = iter(('issue','encode','store','queue','issue_return','snapshot','compare','wait_return'))
        device = iter(('dequeue','execute','publish'))
        accepted = published = False
        cmd = events['issue']['copy']
        need(cmd not in consumed,'copy consumed twice')
        consumed.add(cmd)
        for kind,event in events.items():
            stable &= None not in event['identity'].values()
            f = event['fields']
            need(event['copy']==cmd and event['seq']>last_wait,'command link')
            if kind in ('dequeue','execute','publish'):
                need(accepted and next(device)==kind,'execution without queue')
            else:
                need(next(host)==kind,'host order')
            if kind=='issue':
                low = f['before']
                high = [low[0],low[1]+1]
                need(f['configuration']==role['configuration'],'configuration')
                regular = (not f['reset'] and not f['other_writers'] and high[1]<2**32
                           and not threshold_branch(*high,f['threshold']))
                if regular:
                    need(f['temporary']==high and f['after']==high,'increment')
                stable &= regular and current==low and f['mode'] in ('current','history','snapshot')
                current = f['after']
            elif kind=='encode':
                need(f['payload']==role['payload'],'encoded route')
                stable &= f['preserved'] and f['children']==1
            elif kind=='store':
                need(f['checker'],'failed check before accepted command')
                stable &= f['write_set']=='preserved' and not f['borrowed']
            elif kind=='queue':
                need(f['order']>last_entry and f['accepted'] and f['atomic'],'acceptance')
                accepted = True
                last_entry = f['order']
                stable &= not f['late']
            elif kind=='issue_return':
                need(f['normal'],'abnormal issue')
            elif kind=='dequeue':
                need(f['order']==last_entry,'queue order')
            elif kind=='execute':
                need(f['success'],'execution failure')
                stable &= f['path']=='normal_data'
            elif kind=='publish':
                published = True
                stable &= f['producer']==cmd and f['epoch']==trace['identity']['epoch']
                publication = f
            elif kind=='snapshot':
                need(f['generation']>last_snapshot and f['origin']=='current'
                     and f['engine']==0 and (not regular or f['target']==current),'synchronization copy')
                last_snapshot = f['generation']
                target = f['target']
            elif kind=='compare':
                need(published and f['target']==target,'return barrier')
                stable &= f['arithmetic'] and f['dma'] and f['vsdma']
                matched = publication['previous']==low and publication['completion']==f['completion']==target
            else:
                need(f['normal'] and not f['error'],'failed return')
                last_wait = event['seq']
                stable &= f['joined'] and not f['outstanding'] and not f['residual_observer']
                if stable:
                    need(matched,'incorrect publication')
                    row.update(status='MATCHED_UNDER_CONTRACT',reason='single_copy',
                               rights={k:'RECORDED' if f[k] else 'UNKNOWN' for k in RIGHTS})
                else:
                    row['reason']='open_lineage'
    return rows


def read(view, trace, *, host_pin=None):
    """The caller supplies the independently verified reference, never a file name.

    A host digest only identifies historical material. No domain here can
    establish a real dispatch, model wait, V3 command or host permission.
    """
    try:
        root = subject(view)
        parts = unpack(root,trace,host_pin)
        rows = empty(root) if parts is None else _forward(root,trace,parts)
        result = envelope(root,trace,rows)
        need(verify(view,trace,result,host_pin=host_pin)=='MATCHED','independent trace mismatch')
        return result
    except OverflowError:
        return dict(CLOSED,version=VERSION,status='BOUNDED')
    except (AttributeError,KeyError,IndexError,ValueError,TypeError,RecursionError,StopIteration) as exc:
        return dict(rejected(view,trace,host_pin),reason=str(exc)[:120])
