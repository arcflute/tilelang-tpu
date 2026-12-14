# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent, explicit finite event fixtures. No historical or actual dispatch."""
from copy import deepcopy
import importlib
import unittest

from test_rv_mixed import pkg

V = importlib.import_module(pkg.__name__+'.rv_load_records_check')
R = importlib.import_module(pkg.__name__+'.rv_load_records')


def reference():
    roles = []
    for i in range(3):
        row = dict(rank=i, address=64*i, end=64*i+64, generations={'tr':i+1}, descriptors=[i],
                   issue=3*i+1,wait=3*i+2,call=dict(name='rvt_dma_ld' if i<2 else 'rvt_fadd'),
                   accesses=[i])
        roles.append(dict(source=i,value='value'+str(i),consumers=[[2,i]],iteration=[0],
                          serial=row))
    return dict(version='rv-load-reference-v1',roles=roles,**V.CLOSED)


def specimen(view):
    root = V.subject(view)
    obj = dict(build='synthetic',module='serial',run='fixture',dispatch='add',process=21,
               worker=0,core=0,tls='t',tls_generation=5,F='f',lifetime=3,port=0,epoch=2,
               submit_object='sub',submission_generation=7,completion_object='dma-complete',
               completion_generation=6,engine='dma',arithmetic_object='arith',
               arithmetic_generation=4,vsdma_object='v',vsdma_generation=1)
    events = []
    trace = dict(version=V.VERSION,domain='synthetic_test',subject=V.digest(root),
                 identity=obj,submitted=[12,37],completed=[12,37],prefix='drained_same_epoch',
                 provenance='synthetic_total_order',complete=True,loss=False,events=events)
    for i,definition in enumerate(root['loads']):
        copy = 'own-'+str(i)
        low,high = [12,37+i],[12,38+i]

        def add(kind,**fields):
            events.append(dict(seq=len(events),role=definition['definition'],copy=copy,
                               identity=obj.copy(),kind=kind,fields=deepcopy(fields)))

        add('issue',before=low,after=high,temporary=high,threshold=100,
            configuration=definition['configuration'],mode='current',reset=False,other_writers=False)
        add('encode',children=1,preserved=True,payload=definition['payload'])
        add('store',checker=True,context='ctx',child='data',registration=2,storer='s',
            borrowed=False,write_set='preserved')
        add('queue',atomic=True,order=i,accepted=True,late=False)
        if i:
            add('issue_return',normal=True)
        add('dequeue',order=i)
        add('execute',path='normal_data',success=True)
        add('publish',producer=copy,previous=low,completion=high,epoch=2)
        if not i:
            add('issue_return',normal=True)
        add('snapshot',origin='current',generation=i,target=high,tag=1,engine=0)
        add('compare',target=high,completion=high,dma=True,arithmetic=True,vsdma=True)
        add('wait_return',normal=True,joined=True,error=False,outstanding=False,
            residual_observer=False,last_read=True,source_release=True,target_reuse=True,
            device_visible=True,configuration_return=True,credit_return=True,host_visible=False)
    return trace


def event(t,kind,i=1):
    return [e for e in t['events'] if e['kind']==kind][i]


def cases(view):
    for label,k,fields,verdict in [
        ('foreign','publish',dict(producer='other'),'UNKNOWN'),
        ('other_epoch','publish',dict(epoch=3),'UNKNOWN'),
        ('equal_threshold','issue',dict(threshold=39),'UNKNOWN'),
        ('other_threshold','issue',dict(threshold=12),'UNKNOWN'),
        ('reset','issue',dict(after=[0,0],reset=True),'UNKNOWN'),
        ('missing_increment','issue',dict(after=[12,38]),'INVALID'),
        ('borrow','store',dict(borrowed=True),'UNKNOWN'),
        ('split','encode',dict(children=2),'UNKNOWN'),
        ('missed_queue','queue',dict(accepted=False),'INVALID'),
        ('extra','issue',dict(other_writers=True),'UNKNOWN'),
        ('late','queue',dict(late=True),'UNKNOWN'),
        ('stale','snapshot',dict(target=[12,38]),'INVALID'),
        ('wrapper','snapshot',dict(origin='wrapper'),'INVALID'),
        ('missing_vsdma','compare',dict(vsdma=False),'UNKNOWN'),
        ('residual','wait_return',dict(residual_observer=True),'UNKNOWN'),
        ('configuration','issue',dict(configuration='3'*64),'INVALID'),
        ('payload','encode',dict(payload='5'*64),'INVALID'),
        ('bool','issue',dict(threshold=False),'INVALID'),
        ('queue_pair','dequeue',dict(order=0),'INVALID'),
        ('publish_early','publish',dict(completion=[12,38]),'INVALID'),
        ('counter_only','wait_return',dict(device_visible=False),'MATCHED_UNDER_CONTRACT'),
        ('reader','wait_return',dict(source_release=False),'MATCHED_UNDER_CONTRACT')]:
        t = specimen(view)
        event(t,k)['fields'].update(fields)
        yield label,t,verdict
    for name in ('core','lifetime','port','completion_generation','epoch','tls_generation'):
        t = specimen(view)
        event(t,'compare')['identity'][name] += 1
        yield name,t,'INVALID'
    for label,fn,verdict in [
        ('lost',lambda t:t['events'].pop(),'INVALID'),
        ('duplicate',lambda t:t['events'].append(deepcopy(t['events'][-1])),'INVALID'),
        ('cut',lambda t:(t.update(complete=False),t['events'].pop()),'UNKNOWN'),
        ('no_total_order',lambda t:t.update(provenance='timestamps'),'UNKNOWN'),
        ('foreign_copy',lambda t:event(t,'dequeue').update(copy='own-0'),'INVALID'),
        ('foreign_role',lambda t:event(t,'queue').update(role='external'),'INVALID'),
        ('build',lambda t:event(t,'compare')['identity'].update(build='different'),'INVALID'),
        ('premature',lambda t:t['events'].insert(2,t['events'].pop(8)),'INVALID'),
        ('fake_real',lambda t:t.update(domain='real'),'INVALID'),
        ('proof',lambda t:t.update(proven=True),'INVALID'),
        ('program',lambda t:t.update(subject='0'*64),'INVALID'),
        ('oversize',lambda t:t.update(events=t['events']*4),'BOUNDED')]:
        t = specimen(view)
        fn(t)
        if label=='premature':
            for n,e in enumerate(t['events']):
                e['seq'] = n
        yield label,t,verdict


class InstanceReader(unittest.TestCase):
    def test_worker_may_publish_before_return(self):
        view = reference()
        t = specimen(view)
        result = R.read(view,t)
        self.assertEqual([r['status'] for r in result['chains']],['MATCHED_UNDER_CONTRACT']*2)
        self.assertEqual(result['chains'][0]['rights']['host_visible'],'UNKNOWN')
        self.assertEqual(V.verify(view,t,result),'MATCHED')
        self.assertFalse(result['execution_allowed'])

    def test_failures(self):
        view = reference()
        for key,t,status in cases(view):
            with self.subTest(key):
                r = R.read(view,t)
                self.assertIs(r['execution_allowed'],False)
                if 'chains' in r:
                    self.assertEqual(status,r['chains'][1]['status'])
                    if key=='counter_only':
                        self.assertEqual(r['chains'][1]['rights']['device_visible'],'UNKNOWN')
                    if key=='reader':
                        self.assertEqual(r['chains'][1]['rights']['source_release'],'UNKNOWN')
                    if key!='no_total_order':
                        self.assertEqual(r['chains'][0]['status'],'MATCHED_UNDER_CONTRACT')
                else:
                    self.assertEqual(r['status'],status)

    def test_absence_is_not_an_observed_order_or_subject_conflict(self):
        v = reference()
        t = specimen(v)
        event(t,'compare')['identity']['worker'] = None
        self.assertEqual(R.read(v,t)['chains'][1]['status'],'UNKNOWN')
        t = specimen(v)
        del event(t,'wait_return')['fields']['device_visible']
        result = R.read(v,t)['chains'][1]
        self.assertEqual(result['status'],'MATCHED_UNDER_CONTRACT')
        self.assertEqual(result['rights']['device_visible'],'UNKNOWN')
        t = specimen(v)
        t['provenance'] = 'timestamp'
        t['events'].insert(4,t['events'].pop(8))
        for i,e in enumerate(t['events']):
            e['seq'] = i
        self.assertEqual(R.read(v,t)['chains'][0]['reason'],'no_causal_order')

    def test_wrong_engine_even_with_agreement(self):
        v = reference()
        t = specimen(v)
        for entry in [t]+t['events']:
            entry['identity']['engine'] = 'arithmetic'
        self.assertEqual(R.read(v,t)['status'],'INVALID')

    def test_invalid_second_does_not_erase_isolated_first_cut(self):
        v = reference()
        t = specimen(v)
        event(t,'compare')['fields']['target'] = [12,38]
        bad = R.read(v,t)
        self.assertEqual(bad['status'],'INVALID')
        self.assertEqual(bad['first_prefix']['chain']['role'],V.subject(v)['loads'][0]['definition'])
        event(t,'queue')['copy'] = 'own-0'
        self.assertNotIn('first_prefix',R.read(v,t))

    def test_relabel_and_resign(self):
        view = reference()
        trace = specimen(view)
        result = R.read(view,trace)
        event(trace,'publish')['fields']['producer']='other'
        result['records'] = V.digest(trace)
        self.assertEqual(V.verify(view,trace,result),'INVALID')
        view['roles'][1]['serial']['address'] += 64
        self.assertEqual(R.read(view,trace)['status'],'INVALID')

    def test_host_cannot_supply_commands(self):
        view = reference()
        host = dict.fromkeys(('run','record','source','kernel','runtime'),'0'*64)
        host.update(inputs={},calls=[['wait',True]],numeric={})
        r = dict(domain='historical_host_only',version=V.VERSION,host=host,
                 subject=V.digest(V.subject(view)))
        self.assertEqual(R.read(view,r)['status'],'INVALID')
        result = R.read(view,r,host_pin=V.digest(host))
        self.assertEqual(result['chains'],V.empty(V.subject(view)))
        self.assertEqual(R.read(view,dict(r,events=[]),host_pin=V.digest(host))['status'],'INVALID')
