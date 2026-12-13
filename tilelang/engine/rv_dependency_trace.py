# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Conditional inter-engine fields on observed mixed V2 operations.

Real entry mode, actual counts, acceptance and epoch are not inputs to
the experiment. Numeric examples below are deliberately nonzero fixtures.
"""
from .rv_contracts import digest
from .rv_mapping_types import wire_equal

VERSION = 'mixed-prefix-fields-v1'
PAGE = 8192
BITS = 20
MOD = 1 << BITS
MAX = (1 << 32)-1
# Index zero is arithmetic, index one DMA. Keep counter units separate
# from task ordinals, issue ranks, abstract event ids and register epochs.
ASSUMPTIONS = ('synthetic_test', 'one_normal_command_per_issue', 'same_live_context',
               'stable_mode', 'accepted_in_order', 'no_reset_or_wrap', 'no_other_producers',
               'lane_zero_unit_width_fp16', 'store_reads_local_table', 'initial_tables_zero',
               'illustrative_counts_12_37', 'illustrative_snapshots_10_34')
UNRESOLVED = ('entry_and_period', 'prior_producers', 'mode_at_each_issue',
              'snapshot_generation', 'accepted_intact_command', 'completion_reference',
              'consumer_and_visibility', 'physical_overlap')


def mask(start, size):
    if type(start) is not int or type(size) is not int or start < 0 or size < 1 or start+size > 32*PAGE:
        raise ValueError('unsupported lane interval')
    return (1 << ((start+size+PAGE-1)//PAGE)) - (1 << (start//PAGE))


def recover_target(low, reference):
    """Only a conditional decode. Zero is a field value, not a bypass."""
    if not (type(low) is type(reference) is int and 0 <= low < MOD and 0 <= reference <= MAX):
        raise ValueError('dependency width')
    value = reference + ((low-reference+MOD//2) % MOD) - MOD//2
    return value if 0 <= value <= MAX else None


def sample_pair(before, after, threshold):
    """Negative control on two synthetic samples. Never admits a real period."""
    try:
        if not all(type(x) is int and 0 <= x <= MAX for x in (before['dma'],before['arithmetic'],threshold)):
            return 'INVALID'
        if (before['accepted'] is not True or before['dma']==MAX or
                threshold in (before['dma']+1,before['arithmetic'])):
            return 'UNKNOWN'
        if any(before[k] is None or not wire_equal(before[k], after[k]) for k in
               ('object','worker','epoch','mode','snapshot_generation')):
            return 'UNKNOWN'
        if before['mode'] not in ('current','snapshot','history'):
            return 'UNKNOWN'
        if not wire_equal([before['dma']+1,before['arithmetic']], [after['dma'],after['arithmetic']]):
            return 'INVALID'
        return 'RELATIVE_ONLY'
    except (KeyError,TypeError):
        return 'UNKNOWN'


def supported(s):
    facts = s['allocated_facts']
    native = s['native_problem']
    return (native['capacity']==32*PAGE and all(b['size']==64 for b in native['buffers'])
            and all(a['dtype']=='float16' and a['shape']==[4,32] and a['region']==[[0,4],[0,32]]
                    for op in facts['operations'] for a in op['accesses'] if a['space']=='LMEM')
            and all(n['lanes']==64 and n['bytes_per_lane']==64 and
                    n['layout']=='native_shape4_hw_aligned_per_lane'
                    for n in s['actual_native_by_binding'].values()))


def _header(s, ledger):
    return dict(version=VERSION, entity=digest([ledger,s['actual_addresses'],s['native_problem']]),
                status='UNKNOWN', assumptions=list(ASSUMPTIONS), remaining=list(UNRESOLVED),
                mode='UNKNOWN', consumption='UNKNOWN', execution_allowed=False)


def analyze(s, ledger, case):
    """Forward transfer. All issues contribute, including those outside pairs."""
    out = _header(s,ledger)
    if not supported(s):
        return dict(out, reason='outside_tile_projection')
    counters, snapshot, floors = [12,37], [10,34], [0,0]
    history = {}
    rows = []
    for group, members in enumerate(case['groups']):
        for ordinal in members:
            op = case['issued'][ordinal]
            engine = int(op['kind'] != 'add')
            other = 1-engine
            read = write = 0
            for d in op['descriptors']:
                if d['space'] != 'LMEM':
                    continue
                pages = mask(d['native_address'],64)
                if (op['kind']=='add' and d['index']==0) or op['kind']=='load':
                    write |= pages
                else:
                    read |= pages
            # Last opposite writer for reads. Both kinds for writes.
            hits = []
            for bit in range(32):
                for access, active in [('R',read),('W',write)]:
                    if active & (1<<bit):
                        for previous in ('W',) if access=='R' else ('R','W'):
                            prior = history.get((other,bit,previous))
                            if prior is not None:
                                hits.append([bit,previous+access,*prior])
                        history[engine,bit,access] = (len(rows),counters[engine])
            prior_floor = floors[engine]
            floors[engine] = max(prior_floor, max((hit[-1] for hit in hits),default=0) % MOD)
            rows.append(dict(task=op['name'], source=ordinal, group=group, engine=engine,
                read=read, write=write, hits=hits, before=counters[:],
                current=counters[other]%MOD, snapshot=snapshot[other]%MOD,
                history=floors[engine]%MOD, floor_before=prior_floor, floor_after=floors[engine],
                after=[v+int(k==engine) for k,v in enumerate(counters)]))
            counters[engine] += 1
    return dict(out, issues=rows)


def check(real, spec, s, cfg, ledger, record):
    """Backward scan of actual IR operands. No forward table or mask helper."""
    from .rv_mixed_completion import decode
    try:
        from .rv_physical_leases import check as check_leases
        if check_leases(real, spec, s, cfg, s['source_identity'], ledger)['status']!='MATCHED':
            raise ValueError('unbound physical definitions')
        case = decode(real, spec, s, cfg)
        header = _header(s,ledger)
        if not supported(s):
            if not wire_equal(record,dict(header,reason='outside_tile_projection')):
                raise ValueError('unsupported history evidence')
            return 'UNKNOWN'
        if not wire_equal({k:v for k,v in record.items() if k!='issues'}, header):
            raise ValueError('branch scope')
        rows = record['issues']
        facts = s['allocated_facts']
        ops = facts['operations']
        if len(rows) != len(ops):
            raise ValueError('incomplete trace')
        index = {i:g for g,group in enumerate(case['groups']) for i in group}
        ids = {op['name']:i for i,op in enumerate(case['source'])}
        prior = []
        for i,op in enumerate(ops):
            name = facts['source_tasks'][i]
            ordinal = ids[name]
            side = 0 if op['operation']=='tl.tpu.add' else 1
            sets = {'R':set(), 'W':set()}
            for arg in op['accesses']:
                if arg['space']=='LMEM':
                    address = s['actual_addresses'][arg['owner']]
                    mode = {1:'R',2:'W'}[arg['mode']]
                    sets[mode].update(x//8192 for x in range(address,address+2*arg['shape'][1]))
            hits = []
            for page in sorted(sets['R']|sets['W']):
                for use in ('R','W'):
                    if page not in sets[use]:
                        continue
                    for last in ('R','W'):
                        if last==use=='R':
                            continue
                        for j in reversed(range(i)):
                            engine,touched,number,_ = prior[j]
                            if engine!=side and page in touched[last]:
                                hits.append([page,last+use,j,number])
                                break
            base = [12+sum(x[0]==0 for x in prior),37+sum(x[0]==1 for x in prior)]
            post = list(base)
            post[side] += 1
            floor = max([0]+[x[3] for x in prior if x[0]==side])
            bound = max(floor,max([0]+[h[3] for h in hits]) & 0xfffff)
            expected = dict(task=name,source=ordinal,group=index[ordinal],engine=side,
                read=sum(2**x for x in sets['R']),write=sum(2**x for x in sets['W']),
                hits=hits,before=base,after=post,current=base[1-side] & 0xfffff,
                snapshot=(34,10)[side],floor_before=floor,floor_after=bound,history=bound & 0xfffff)
            if not wire_equal(rows[i],expected):
                raise ValueError('field, counter or history mismatch')
            prior.append((side,sets,base[side],bound))
        return 'MATCHED'
    except (KeyError, TypeError, ValueError, LookupError, AttributeError, RecursionError):
        return 'INVALID'
