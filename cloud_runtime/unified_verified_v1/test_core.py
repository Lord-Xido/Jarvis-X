"""Bounded synthetic smoke; not the original package regression."""
import os, tempfile
from pathlib import Path
from unified import Geometry,execute,Store
g=Geometry((4,3,2));raw=bytes(range(24))
for k in (0,1,7,10**18-1,10**18):
    a,r=execute(raw,g,k);b,s=execute(raw,g,k,backend='numpy')
    assert a==b and r['verified'] and s['verified']
    assert execute(a,g,k,True)[0]==raw
with tempfile.TemporaryDirectory() as d:
    st=Store(Path(d)/'test.sqlite',os.urandom(32),2)
    raw=(Path(__file__).parent.parent.parent/'experimental/symbol_rom_80k/generated.cpp').read_bytes()
    receipt=st.ingest(raw); assert receipt['exact'] and receipt['analysis_complete']
    assert st.restore(receipt['job'])==raw
    try:st.ingest(raw,fail=True)
    except RuntimeError:pass
    else:raise AssertionError('failure not injected')
    assert st.count()==1
print('typed cross-backend, symbol-ROM source ingestion and rollback smoke passed')
