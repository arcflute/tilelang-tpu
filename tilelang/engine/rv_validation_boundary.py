# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent validation goal and immutable kernel-to-host obligations.

An omitted goal is the legacy full execution chain. Plans cannot choose a
weaker goal through final_consumers. No result from this module permits execution.
"""
from copy import deepcopy
from .rv_contracts import digest


def validation_goal(context):
    g=context.get('verification_goal')
    if g is None:
        return {'scope':'full_chain','serial_original_storage':False,'code_identity':None}
    if (not isinstance(g,dict) or set(g)!={'scope','serial_original_storage','code_identity'} or
            g['scope'] not in ('full_chain','kernel') or type(g['serial_original_storage']) is not bool or
            not isinstance(g['code_identity'],dict)):
        raise ValueError('invalid_independent_verification_goal')
    return deepcopy(g)


def kernel_context(context, *, code_identity, serial_original_storage=False):
    ctx=deepcopy(context)
    ctx['verification_goal']={'scope':'kernel','serial_original_storage':serial_original_storage,
                              'code_identity':deepcopy(code_identity)}
    validation_goal(ctx)
    return ctx


def check_handoff(program,plan,contract,context,validation,handoff):
    """Recompute expected outputs/rights; removing obligations is not approval."""
    from .rv_plan_verify import verify_plan
    try:
        fresh=verify_plan(program,plan,contract,context).as_dict()
        valid=(validation.is_current(program,plan,contract,context) and
               digest(validation.as_dict())==digest(fresh) and
               fresh.get('validation_goal',{}).get('scope')=='kernel' and fresh.get('status')!='INVALID' and
               digest(handoff)==digest(fresh.get('host_handoff')))
    except (TypeError,ValueError,AttributeError): valid=False
    return {'status':'BOUND_HANDOFF' if valid else 'INVALID', 'execution_allowed':False,
            'full_chain_ready':False,'reason':'host proof is separate and has not been supplied'}
