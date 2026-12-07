# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Immutable serialization and rule vocabulary; no mapping admission logic."""
from dataclasses import dataclass
import json
from .rv_contracts import digest


def plain(x):
    return x.as_dict() if hasattr(x, 'as_dict') else x


def wire_equal(a, b):
    """Canonical JSON equality; in particular bool is not an integer address."""
    return digest(a) == digest(b)


def mapping_rules(domain, coverage=None):
    if domain == 'synthetic' and coverage in ('explicit_prior_tasks', 'all_prior_tasks'):
        return {'version': 'synthetic-events-v1', 'domain': domain, 'coverage': coverage,
                'issue': 'synthetic.issue', 'configure': 'synthetic.configure',
                'wait': 'synthetic.wait_all' if coverage == 'all_prior_tasks' else 'synthetic.wait_set',
                'executable': False}
    if domain == 'real' and coverage is None:
        return {'version': 'rv-observed-copy-add-v1', 'domain': domain, 'coverage': None,
                'issue': ['rvt_dma_ld', 'rvt_dma_st', 'rvt_dma_cp', 'rvt_fadd'],
                'configure': ['rvt_tr', 'rvt_gr', 'rvt_cfg_satu', 'rvt_cfg_round_mode'],
                'wait': 'rvt_sync_i', 'executable': False}
    raise ValueError('unsupported mapping rules; no executable mode')


@dataclass(frozen=True)
class MappingDescription:
    payload: str

    def as_dict(self): return json.loads(self.payload)


def fingerprints(program, plan, contract, context, validation, evidence, rules, code):
    return tuple(digest(plain(x)) for x in (program, plan, contract, context, validation, evidence, rules, code))


@dataclass(frozen=True)
class MappingResult:
    payload: str
    inputs: tuple
    mapping_digest: str

    def as_dict(self): return json.loads(self.payload)

    def is_current(self, program, plan, contract, context, validation, evidence, rules, mapping, code=None):
        try:
            return self.inputs == fingerprints(program, plan, contract, context, validation, evidence, rules, code) and self.mapping_digest == digest(plain(mapping))
        except (TypeError, ValueError): return False
