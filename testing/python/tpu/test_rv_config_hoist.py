# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Finite synthetic commutation counterexamples; stdlib, no SDK imports."""
from test_rv_plan_verify import prepare, task, access, A, C
from copy import deepcopy
import importlib
import unittest

H=importlib.import_module('_rv_plan_unit.rv_config_hoist')
K=importlib.import_module('_rv_plan_unit.rv_config_hoist_check')
W=importlib.import_module('_rv_plan_unit.rv_wait_constraints')
E=importlib.import_module('_rv_plan_unit.rv_evidence')


def fixture(n=1):
    tasks=[]
    for i in range(n):
        states=lambda tr:(A('state:'+tr,3,'configuration'),A('state:GR32',3,'configuration'))
        tasks += [task(f'load{i}',[A('a',1,'GMEM',((i*32,(i+1)*32),)),access(f'x{i}',2)],states=states('TR9'),iteration=(('i',i),)),
                  task(f'store{i}',[access(f'x{i}',1),A('z',2,'GMEM',((i*32,(i+1)*32),))],states=states('TR8'),iteration=(('i',i),))]
    p,_,c,ctx=prepare(tasks)
    c['facts']['configuration_read_complete_on_issue_return']=C.fact(['state:TR9','state:TR8','state:GR32'],'SYNTHETIC',['finite fixture'])
    ctx['synthetic_config_wait']={k:True for k in H.FACTS}
    ctx['synthetic_wait_effects']='rights_only'
    b=W.serial_analysis_plan(p)
    ref={'source':'synthetic effects only, no C claim','producer':{'fixture':True}}
    ctx=W.analysis_context(p,b,ctx,ref)
    ev=E.collect_evidence(p,c,ctx,code=ref).as_dict()
    q=H.propose_config_hoist(p,b)
    return [p,b,q,c,ctx,ref,ev,H.commutation_basis(p,c,ctx),None]


def refresh(a):
    a[6]=E.collect_evidence(a[0],a[3],a[4],code=a[5]).as_dict()
    a[7]=H.commutation_basis(a[0],a[3],a[4])


def check(a):return K.check_config_hoist(*a).as_dict()
def rules(r):return {x['rule'] for x in r['violations']+r['obligations']}


class HoistTests(unittest.TestCase):
    def test_automatic_proposal_finite_prefix_and_identity(self):
        for n in (1,2,5,8):
            a=fixture(n);r=K.check_config_hoist(*a);d=r.as_dict()
            self.assertEqual(d['status'],'PROVED_RELATIVE_SYNTHETIC',d)
            self.assertEqual(sum(e['kind']=='wait' for e in a[2]['events']),2*n+1)
            self.assertEqual(d['prefix_validation']['candidate_validation']['structural_metrics']['peak_in_flight_tasks'],1)
            self.assertFalse(d['execution_allowed']);self.assertFalse(d['native_lowering_admitted'])
            self.assertIsNone(d['candidate_source']);self.assertTrue(r.is_current(*a))
            for index in range(8):
                b=deepcopy(a);b[index]['changed']='stale';self.assertFalse(r.is_current(*b))

    def test_checker_never_calls_proposer(self):
        a=fixture();old=H.propose_config_hoist
        def fail(*_):raise AssertionError('producer called')
        H.propose_config_hoist=fail
        try:self.assertEqual(check(a)['status'],'PROVED_RELATIVE_SYNTHETIC')
        finally:H.propose_config_hoist=old

    def test_overwriting_load_GR_before_issue(self):
        a=fixture();a[2]['events'][1:3]=reversed(a[2]['events'][1:3])
        r=check(a);self.assertEqual(r['status'],'INVALID')
        self.assertIn('wrong_reaching_configuration',rules(r))

    def test_wrong_iteration_or_intervening_config(self):
        for config in ({'kind':'configure','task':'store0'}, {'kind':'configure','task':'load1'}):
            a=fixture(2);a[2]['events'][8]=config
            self.assertEqual(check(a)['status'],'INVALID')
        a=fixture();a[2]['events'].insert(4,{'kind':'configure','task':'load0'})
        self.assertIn('wrong_reaching_configuration',rules(check(a)))

    def test_required_data_waits_and_serial_issue_kept(self):
        for index in (3,5,6):
            a=fixture();a[2]['events'].pop(index)
            self.assertEqual(check(a)['status'],'INVALID')
        a=fixture();a[2]['events'][3:5]=reversed(a[2]['events'][3:5])
        self.assertIn('read_before_target_visible',rules(check(a)))
        a=fixture(2);a[2]['events'].pop(5)
        self.assertIn('source_overwrite_before_release',rules(check(a)))

    def test_known_conflicting_wait_and_unknown_auxiliary(self):
        for key in H.FACTS:
            a=fixture();a[4]['synthetic_config_wait'][key]=False;refresh(a)
            self.assertIn('commutation_conflict:'+key,rules(check(a)))
        a=fixture();a[4]['synthetic_config_wait']['auxiliary_wait_configuration_disjoint']=None;refresh(a)
        self.assertEqual(check(a)['status'],'UNKNOWN')
        a[2]['events'].pop(3)
        self.assertEqual(check(a)['status'],'INVALID')

    def test_capture_is_not_source_release(self):
        a=fixture(2);a[2]['events'].pop(5)
        r=check(a);self.assertIn('source_overwrite_before_release',rules(r))
        self.assertNotIn('configuration_overwritten_in_flight',rules(r))

    def test_configuration_read_unknown_and_unmodelled_effect(self):
        a=fixture();a[3]['facts']['configuration_read_complete_on_issue_return']=C.fact(None)
        a[3]['facts']['configuration_capture_at_issue']=C.fact(None);refresh(a)
        self.assertEqual(check(a)['status'],'UNKNOWN')
        a=fixture();a[0]['tasks'][0]['unknown']=['unmodelled scratch'];refresh(a)
        # Rebinding evidence cannot conceal the original-domain program change.
        self.assertNotEqual(check(a)['status'],'PROVED_RELATIVE_SYNTHETIC')

    def test_non_event_changes_and_stale_semantics(self):
        for key,value in [('final_consumers',[]),('dependencies',[]),('new_resource_budget',999)]:
            a=fixture();a[2][key]=value
            self.assertEqual(check(a)['status'],'INVALID')
        a=fixture();a[7]['facts']['auxiliary_wait_configuration_disjoint']=None
        self.assertIn('commutation_basis_not_applicable',rules(check(a)))
        a=fixture();a[4]['resources']['reserved_per_lane']['value']=[[0,64]];refresh(a)
        self.assertEqual(check(a)['status'],'INVALID')

    def test_synthetic_not_real_and_no_permission(self):
        a=fixture();a[4]['domain']='real';self.assertEqual(check(a)['status'],'INVALID')
        a=fixture();p=check(a)
        X=importlib.import_module('_rv_plan_unit.rv_model_experiment')
        for fn,kw in [(X.authorize_model_experiment,dict(inspected_candidate={},inspection_args=(p,))),
                      (X.authorize_model_case,dict(batch=None,inspected={},inspection_args=(p,))),
                      (X.authorize_wait_comparison,dict(batch=None,inspected={},inspection_args=(p,)))]:
            with self.assertRaises(PermissionError):fn({},**kw)

    def test_independent_atomic_completion_reference(self):
        # Independent small interpreter: DMA can complete before configuration,
        # or is completed by the retained wait. It reads the snapshot only if
        # that assumption is explicit. No SDK, latency or hardware assertion.
        def execute(order,captured,wait_observes,early_completion):
            reg='input';snapshot=reg;output=None;wait_log=[]
            def finish():return snapshot if captured else reg
            if early_completion:output=finish()
            for event in order:
                if event=='configure':reg='output'
                else:
                    if output is None:output=finish()
                    if wait_observes:wait_log.append(reg)
            return output,reg,wait_log
        for captured in (False,True):
            for observes in (False,True):
                equal=all(execute(('wait','configure'),captured,observes,early)==
                          execute(('configure','wait'),captured,observes,early)
                          for early in (False,True))
                self.assertEqual(equal,captured and not observes)

    def test_returned_registration_and_retained_observer_are_distinct(self):
        # A tiny independent synthetic trace model. Registration has returned
        # before this window; a retained observer may still execute during it.
        # Enumerate the completion position, rather than serializing it behind
        # the wait. No SDK object layout or reachability is asserted here.
        def traces(order, retained, aliases_configuration):
            outcomes = set()
            for completion in range(3):
                configuration = 'load'
                observations = []
                finished = False
                def observe():
                    if retained:
                        observations.append(configuration if aliases_configuration else 'snapshot')
                for position, event in enumerate(order):
                    if completion == position and not finished:
                        observe(); finished = True
                    if event == 'configure':
                        configuration = 'store'
                    elif not finished:
                        observe(); finished = True
                if not finished: observe()
                outcomes.add((configuration, tuple(observations)))
            return outcomes

        for retained, aliases in ((False, True), (True, False), (True, True)):
            equivalent = traces(('wait', 'configure'), retained, aliases) == traces(
                ('configure', 'wait'), retained, aliases)
            self.assertEqual(equivalent, not (retained and aliases))
            a = fixture()
            a[4]['synthetic_config_wait']['auxiliary_wait_configuration_disjoint'] = equivalent
            refresh(a)
            result = check(a)
            self.assertEqual(result['status'], 'PROVED_RELATIVE_SYNTHETIC' if equivalent else 'INVALID')
            self.assertFalse(result['native_lowering_admitted'])

    def test_unproved_observer_footprint_is_not_a_pure_read(self):
        # A known overlapping write and an incomplete auxiliary footprint
        # remain separate. Refresh all evidence, so INVALID is semantic.
        a = fixture()
        a[4]['synthetic_config_wait']['auxiliary_wait_configuration_disjoint'] = None
        a[4]['synthetic_config_wait']['automatic_dependency_inputs_preserved'] = False
        refresh(a)
        result = check(a)
        self.assertEqual(result['status'], 'INVALID')
        self.assertIn('commutation_conflict:automatic_dependency_inputs_preserved', rules(result))
        self.assertIn('commutation_unknown:auxiliary_wait_configuration_disjoint', rules(result))
        self.assertFalse(result['execution_allowed'])

    def test_configuration_epoch_is_not_engine_completion_epoch(self):
        # Independent finite counterexample, NOT an emulation of an SDK. Two
        # histories have identical new configuration/counter observations but
        # different queued work. Enumerate queue and execution separately;
        # resetting a counter or returning from wait(0) proves neither empty.
        observations = {}
        for reused_engine in (False, True):
            for worker_progress in ('queued', 'running', 'completed'):
                history = ['old_command'] if reused_engine else []
                queued = history[:] if worker_progress == 'queued' else []
                running = history[:] if worker_progress == 'running' else []
                completed = len(history) if worker_progress == 'completed' else 0
                # Allocating a configuration changes its local snapshot only.
                configuration_snapshot = 0
                returned = completed >= configuration_snapshot
                key = (configuration_snapshot, completed, returned)
                observations.setdefault(key, set()).add(bool(queued or running))
        self.assertEqual(observations[(0, 0, True)], {False, True})
        # The real checker must retain uncertainty; this counterexample cannot
        # be converted into a factual assertion that any SDK queue is nonempty.
        a=fixture()
        a[4]['synthetic_config_wait']['auxiliary_wait_configuration_disjoint']=None
        refresh(a)
        self.assertEqual(check(a)['status'],'UNKNOWN')

    def test_configuration_rmw_does_not_commute_with_preserved_bit_writer(self):
        # Synthetic bit-level witness: configure keeps the high bits while a
        # wait-side observer derives the high byte from the current low byte.
        # Read-complete of a prior command does not eliminate this observer.
        def execute(order):
            word=0x1201
            for event in order:
                if event=='configure': word=(word & 0xff00) | 2
                else: word=(word & 0xff) | ((word & 0xff) << 8)
            return word
        self.assertNotEqual(execute(('wait','configure')),execute(('configure','wait')))
        a=fixture()
        a[4]['synthetic_config_wait']['automatic_dependency_inputs_preserved']=False
        a[4]['synthetic_config_wait']['configuration_ownership_stable']=None
        refresh(a)
        r=check(a)
        self.assertEqual(r['status'],'INVALID')
        self.assertIn('commutation_conflict:automatic_dependency_inputs_preserved',rules(r))
        self.assertIn('commutation_unknown:configuration_ownership_stable',rules(r))
        self.assertFalse(r['native_lowering_admitted'])

    def test_poll_reply_is_not_a_completion_certificate(self):
        # Independent synthetic histories. A message handler can acknowledge
        # a missing callback, a bypassed callback, or a completed wait. Neither
        # invocation nor reply alone identifies which work was completed.
        histories = []
        for slot_present in (False, True):
            for bypass in (False, True):
                pending = ['load']
                invoked = slot_present
                if invoked and not bypass:
                    pending.clear()
                histories.append((invoked, True, not pending))
        self.assertEqual({done for invoked, reply, done in histories if reply}, {False, True})
        self.assertEqual({done for invoked, reply, done in histories if invoked and reply}, {False, True})
        self.assertTrue(all(not done for invoked, _, done in histories if not invoked))

    def test_positive_completion_count_needs_matching_epoch_and_producers(self):
        # A finite reference relation, not an SDK simulator or admission rule.
        # Equal positive counters can refer to a different epoch, module, or
        # core; even a matching snapshot can omit a later producer. This is
        # distinct from the zero-counter example above.
        identity = ('module', 'core', 'epoch')
        target = (*identity, 1)
        for mismatch in (None, 'module', 'core', 'epoch', 'later_producer'):
            completed = target
            pending = []
            if mismatch in identity:
                changed = list(target)
                changed[identity.index(mismatch)] += '_other'
                completed = tuple(changed)
                pending.append(target)
            elif mismatch == 'later_producer':
                pending.append((*identity, 2))
            numeric_wait_returns = completed[-1] >= target[-1]
            identity_matches = completed[:-1] == target[:-1]
            covered = identity_matches and not pending
            self.assertTrue(numeric_wait_returns)
            self.assertEqual(covered, mismatch is None)


if __name__=='__main__':unittest.main()
