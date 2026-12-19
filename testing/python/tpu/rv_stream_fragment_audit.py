# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Trace assigned fragments into recovered RV operands without generator imports."""
from rv_stream_decode import decode, require


def audit(image, record, actions):
    trace = decode(image, record)
    slots = record['addresses']
    problem = record['problem']
    plan = record['plan']
    width, cols = record['width'], record['cols']
    require(len(trace) == len(actions) and record['rows']*cols == 1<<22,
            'extent')
    memory = {}
    stored = set()
    consumers = []
    step = width//record['regions']['pieces']
    for i, ((t,c,n),insn) in enumerate(zip(trace,actions)):
        row,k = divmod(t,4)
        keys = ('A','B','ABC','C')[k]
        require(insn[:2] == [k,n] and c%step == n%step == 0,
                'fragment coordinates')
        require(len(insn)==2+len(keys)+(k!=2), 'arity')
        y,x = divmod(row*width,cols)
        if k!=2:
            require(insn[-1]==2*(64*y*cols+x+c), 'incorrect GMEM origin')
        for key,ptr in zip(keys,insn[2:]):
            r = 'ABC'.index(key)
            version = row%plan['window']%plan['versions'][r]
            require(ptr==slots[key+str(version)]+2*c and 0<=ptr and
                    ptr+2*n<=problem['capacity'], 'local byte window')
            for j in range(0,n,step):
                loc = ptr+2*j
                value = (key,row,c+j)
                if r==k:
                    require(loc not in memory,'unreleased overwrite')
                    memory[loc] = (i,value)
                else:
                    require(loc in memory and memory[loc][1]==value,'wrong generation')
                    prev,_ = memory.pop(loc)
                    consumers.append((prev,i))
                    if k==3:
                        index = 64*y*cols+x+c+j
                        require(index not in stored and x+c+j+step<=cols, 'duplicate or wrapped store')
                        stored.add(index)
    require(not memory and len(stored)*64*step==record['rows']*cols, 'drain')
    return consumers
