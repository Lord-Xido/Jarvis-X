#!/usr/bin/env python3
"""Proposed bounded one-task generator; no official grading in generation."""
import argparse, ast, difflib, hashlib, json, os, pathlib, re, secrets, shlex, subprocess, tarfile, tempfile, textwrap, time, urllib.request
from collections import Counter
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import pyarrow.parquet as pq
DATA_HASH="030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25"
SET_HASH="9bd5af7f2c09f259ae2c6eee14bef32a9307113aeb8c5326b9f572203dfc6182"
MODEL="qx-coder-7b"; PORT=18091; ATTEMPTS=4; MAX_OUT=1024; ARM_SECONDS=1200
ARMS=("A_conventional","B_ctr","C_aead_ctr")
SAFE=re.compile(r'^[A-Za-z0-9_./-]+\.py$')
def sha(b):return hashlib.sha256(b).hexdigest()
def load_case(selection,dataset,instance,calibration=False):
    assert sha(selection.read_bytes())==SET_HASH
    assert sha(dataset.read_bytes())==DATA_HASH
    cases=json.loads(selection.read_text())["tasks"]
    if calibration:
        # Excluded historical pilot ONLY. No replacement of frozen 50.
        assert instance=="sympy__sympy-11618"
        assert instance in json.loads(selection.read_text())["excluded_prior_pilot"]
        meta={"repo":"sympy/sympy","base_commit":"360290c4c401e386db60723ddb0109ed499c9f6e"}
    else:
        meta=next(x for x in cases if x["instance_id"]==instance)
    # Do not expose forbidden columns to generator.
    tbl=pq.read_table(dataset,columns=["instance_id","repo","base_commit","image","problem_statement"])
    row=next(x for x in tbl.to_pylist() if x["instance_id"]==instance)
    assert row["repo"]==meta["repo"] and row["base_commit"]==meta["base_commit"]
    assert re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',row["repo"])
    assert re.fullmatch(r'[0-9a-f]{40}',row["base_commit"])
    assert re.fullmatch(r'[A-Za-z0-9_./:-]+',row["image"])
    return row
def docker_command(image,name,patch=None,base=None):
    cmd=["docker","run","--rm","--name",name,"--network","none","--pids-limit","256","--memory","2g","--cpus","2","--cap-drop","ALL","--security-opt","no-new-privileges","--entrypoint","/bin/bash"]
    if patch is not None:cmd += ["--mount",f"type=bind,source={patch.resolve()},target=/tmp/jx.patch,readonly"]
    if base is not None:cmd += ["--mount",f"type=bind,source={base.resolve()},target=/tmp/jx-base.tar,readonly"]
    return cmd+[image,"-lc"]
def run_container(image,script,timeout,patch=None,stdout=None,base=None):
    name="jx-blind50-"+secrets.token_hex(8)
    try:
        return subprocess.run(docker_command(image,name,patch,base)+[script],stdout=stdout or subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker","rm","-f",name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=15)
        return None
def extract(case,root):
    # Docker image may use a synthetic snapshot commit. Fetch only the exact
    # public upstream base commit separately; no future refs, issue comments,
    # gold patch or official test patch are exposed to the model.
    repo=root/"upstream";repo.mkdir()
    env={k:v for k,v in os.environ.items() if k not in ("GITHUB_TOKEN","GH_TOKEN","GIT_ASKPASS","SSH_ASKPASS")}
    env.update({"GIT_TERMINAL_PROMPT":"0","GIT_CONFIG_NOSYSTEM":"1","GIT_CONFIG_GLOBAL":"/dev/null"})
    subprocess.run(["git","init","-q",str(repo)],check=True,timeout=15,env=env)
    subprocess.run(["git","-C",str(repo),"-c","protocol.file.allow=never","fetch","--depth=1","--no-tags","https://github.com/"+case["repo"]+".git",case["base_commit"]],check=True,timeout=180,env=env)
    actual=subprocess.check_output(["git","-C",str(repo),"rev-parse","FETCH_HEAD"],text=True,timeout=15,env=env).strip()
    if actual!=case["base_commit"]:raise RuntimeError("upstream base commit mismatch")
    tree=subprocess.check_output(["git","-C",str(repo),"rev-parse","FETCH_HEAD^{tree}"],text=True,timeout=15,env=env).strip()
    (root/"base_tree.txt").write_text(tree+"\n")
    tar=root/"base.tar"
    with tar.open("wb") as f:
        subprocess.run(["git","-C",str(repo),"archive","--format=tar","FETCH_HEAD"],stdout=f,check=True,timeout=90,env=env)
    subprocess.run(["docker","pull",case["image"]],check=True,timeout=180)
    dst=root/"source";dst.mkdir()
    with tarfile.open(tar) as tf:
        ms=tf.getmembers()
        if sum(m.size for m in ms)>1024**3:raise RuntimeError("archive size exceeds 1 GiB")
        if any(not (m.isfile() or m.isdir() or m.issym()) for m in ms):raise RuntimeError("unexpected archive entry")
        # Skip links; never follow them for retrieval.
        tf.extractall(dst,members=[m for m in ms if not m.issym()],filter="data")
    return dst
STOP=set("the and for this that with from into when should would have has are was not you your python error code function class file".split())
def keywords(s):
    return Counter(w for w in re.findall(r'[A-Za-z_][A-Za-z_0-9]{2,}',s.lower()) if w not in STOP)
def is_test(path):
    return path.name.startswith(("test_","conftest")) or path.name.endswith("_test.py") or any(x in ("tests","test") for x in path.parts)
def retrieve(root,issue):
    words=keywords(issue); code=[]; tests=[]
    for p in sorted(root.rglob("*.py")):
        if p.is_symlink() or not p.is_file() or p.stat().st_size>300000:continue
        rel=p.relative_to(root); name=rel.as_posix()
        if not SAFE.fullmatch(name):continue
        try:s=p.read_text(encoding="utf-8")
        except UnicodeError:continue
        kw=keywords(name+" "+s)
        score=sum(min(n,4)*min(kw.get(w,0),8) for w,n in words.items())
        stem=p.stem.lower().removeprefix("test_")
        score+=40*sum(min(n,3) for w,n in words.items() if len(stem)>=4 and (w==stem or w.startswith(stem)))
        if is_test(rel):
            if p.name.startswith("test_") or p.name.endswith("_test.py"):tests.append((score,name))
        else:
            lines=s.splitlines(keepends=True)
            if not lines:continue
            # Best contiguous 72-line window, deterministic score.
            ranks=[sum(words.get(w,0) for w in keywords(line)) for line in lines]
            best=max(range(len(lines)),key=lambda i:sum(ranks[i:i+72]))
            window=[]
            for line in lines[best:best+72]:
                if not line.endswith("\n") or sum(map(len,window))+len(line)>3500:break
                window.append(line)
            chunk="".join(window)
            if chunk:code.append((score,name,chunk))
    code.sort(key=lambda x:(-x[0],x[1]));tests.sort(key=lambda x:(-x[0],x[1]))
    return {n:c for _,n,c in code[:4]},[n for _,n in tests[:1]]
def patch_from_edit(root,contexts,reply):
    reply=reply.strip()
    if reply.startswith("```"):
        reply=re.sub(r"^\s*```(?:json)?\s*\n","",reply);reply=re.sub(r"\n```\s*$","",reply)
    x=json.loads(reply)
    if not isinstance(x,dict) or set(x)!={"file","start","end","replacement"}:raise ValueError("schema")
    n,first,last,z=x["file"],x["start"],x["end"],x["replacement"]
    if not isinstance(n,str) or not isinstance(z,str) or type(first)!=int or type(last)!=int:raise ValueError("types")
    if n not in contexts or len(z)>600 or not (1<=first<=last<=72 and last-first<4):raise ValueError("edit scope")
    path=root/n
    if path.is_symlink() or not path.is_file() or not SAFE.fullmatch(n) or is_test(pathlib.Path(n)):raise ValueError("path")
    s=path.read_text(encoding="utf-8");chunk=contexts[n];lines=chunk.splitlines(keepends=True)
    if last>len(lines) or s.count(chunk)!=1:raise ValueError("excerpt not unique or line outside excerpt")
    start=s.index(chunk)+sum(map(len,lines[:first-1]));finish=start+sum(map(len,lines[first-1:last]))
    if z and not z.endswith("\n"):z+="\n"
    if len(z.splitlines())>8 or s[start:finish]==z:raise ValueError("replacement size or no-op")
    t=s[:start]+z+s[finish:]
    if not s.endswith("\n") or not t.endswith("\n"):raise ValueError("newline")
    ast.parse(t)
    patch="".join(difflib.unified_diff(s.splitlines(True),t.splitlines(True),"a/"+n,"b/"+n,n=3))
    if not patch or len(patch.encode())>16384:raise ValueError("patch limit")
    return patch.encode()
def structural_targets(root,contexts,issue):
    """Locate complete AST statements in the retrieved, immutable base excerpts."""
    result={}
    words=keywords(issue)
    for name,chunk in contexts.items():
        path=root/name
        if path.is_symlink() or not path.is_file() or not SAFE.fullmatch(name) or is_test(pathlib.Path(name)):continue
        source=path.read_text(encoding="utf-8")
        if not chunk or source.count(chunk)!=1:continue
        offset=source.index(chunk)
        if offset and source[offset-1]!="\n":continue
        first=source[:offset].count("\n")+1
        last=first+len(chunk.splitlines())-1
        lines=source.splitlines(keepends=True)
        try:tree=ast.parse(source)
        except SyntaxError:continue
        candidates=[]
        for node in ast.walk(tree):
            if not isinstance(node,(ast.Assign,ast.AnnAssign,ast.AugAssign,ast.Return,ast.Raise,ast.Expr,ast.Assert,ast.If,ast.For,ast.While)):continue
            a,b=node.lineno,node.end_lineno
            if not(first<=a<=b<=last and b-a<4):continue
            selected="".join(lines[a-1:b])
            prefix=lines[a-1][:len(lines[a-1])-len(lines[a-1].lstrip(" \t"))]
            # Refuse inline statements, tabs, and trailing sibling statements.
            if "\t" in prefix or node.col_offset!=len(prefix):continue
            tail=lines[b-1].encode("utf-8")[node.end_col_offset:].decode("utf-8").strip()
            if tail and not tail.startswith("#"):continue
            if not selected.endswith("\n"):continue
            score=sum(words.get(w,0)*min(n,3) for w,n in keywords(selected).items())
            ident=sha((name+"|"+str(a)+"|"+str(b)+"|"+sha(selected.encode())).encode())[:16]
            candidates.append((score,a,b,ident,selected,prefix,type(node).__name__))
        # Stable local IDs, at most 12 complete statements per retrieved file.
        for _,a,b,ident,selected,prefix,kind in sorted(candidates,key=lambda v:(-v[0],v[1],v[2],v[3]))[:12]:
            result[f"T{len(result)+1:03d}"]={"node_sha256":ident,"file":name,"first":a,"last":b,"old":selected,"indent":prefix,"kind":kind,"local_start":a-first+1,"local_end":b-first+1,"source_sha256":sha(source.encode())}
    return result

def patch_from_structural_edit(root,targets,reply):
    reply=reply.strip()
    if reply.startswith("```"):
        reply=re.sub(r"^\s*```(?:json)?\s*\n","",reply);reply=re.sub(r"\n```\s*$","",reply)
    x=json.loads(reply)
    if not isinstance(x,dict) or set(x)!={"target","replacement"}:raise ValueError("structural schema")
    ident,z=x["target"],x["replacement"]
    if not isinstance(ident,str) or ident not in targets or not isinstance(z,str) or len(z)>600:raise ValueError("structural scope")
    t=targets[ident];n=t["file"];path=root/n
    if not SAFE.fullmatch(n) or path.is_symlink() or not path.is_file() or is_test(pathlib.Path(n)):raise ValueError("path")
    s=path.read_text(encoding="utf-8")
    if sha(s.encode())!=t["source_sha256"]:raise ValueError("stale AST target")
    lines=s.splitlines(keepends=True);a,b=t["first"],t["last"]
    if "".join(lines[a-1:b])!=t["old"]:raise ValueError("stale statement")
    # The model writes relative indentation. Only the trusted adapter supplies the base indent.
    z=textwrap.dedent(z).strip("\n")
    if not z or "\t" in z or "\r" in z or len(z.splitlines())>8:raise ValueError("replacement size or whitespace")
    parsed=ast.parse(z)
    if not parsed.body or any(isinstance(n,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal)) for n in ast.walk(parsed)):raise ValueError("unsupported statement")
    # Prefix every line, retaining indentation within a multi-line block.
    repl="".join((t["indent"]+line if line.strip() else "")+"\n" for line in z.splitlines())
    if repl==t["old"]:raise ValueError("no-op")
    changed="".join(lines[:a-1])+repl+"".join(lines[b:])
    if not s.endswith("\n") or not changed.endswith("\n"):raise ValueError("newline")
    ast.parse(changed);compile(changed,n,"exec")
    patch="".join(difflib.unified_diff(s.splitlines(True),changed.splitlines(True),"a/"+n,"b/"+n,n=3))
    if not patch or len(patch.encode())>16384:raise ValueError("patch limit")
    return patch.encode()

def public_test_command(case,root,tests):
    # Historical SymPy images intentionally omit pytest and provide bin/test.
    # Pick from base checkout, never from a grader script or future patch.
    if case.get("repo")=="sympy/sympy" and (root/"source"/"bin"/"test").is_file():
        runner="python bin/test --no-colors --seed 20261229 "
    else:
        runner="python -m pytest -q --disable-warnings "
    return runner+" ".join(shlex.quote(t) for t in tests)
def validate(case,tests,root,patch):
    if not tests:return False,"NO_PUBLIC_TEST"
    path=None
    if patch:
        path=root/"candidate.diff";path.write_bytes(patch)
    activate="if [ -f /opt/miniconda3/etc/profile.d/conda.sh ]; then source /opt/miniconda3/etc/profile.d/conda.sh; conda activate testbed; fi; "
    cmd="set -eu; mkdir -p /tmp/jx-source; tar -xf /tmp/jx-base.tar -C /tmp/jx-source; cd /tmp/jx-source; "+activate
    if patch:cmd+="git apply --check /tmp/jx.patch; git apply /tmp/jx.patch; "
    # Ensure imports target the exact fetched source, not the image's own repo.
    cmd+="PYTHONPATH=/tmp/jx-source PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 "+public_test_command(case,root,tests)
    p=run_container(case["image"],cmd,120,patch=path,base=root/"base.tar")
    if p is None:return False,"PUBLIC_TEST_TIMEOUT"
    output=(p.stdout+p.stderr).decode(errors="replace")
    counts=[int(n) for n in re.findall(r"\b(\d+)\s+passed\b",output)]
    return p.returncode==0 and any(n>0 for n in counts),("exit="+str(p.returncode)+" "+output[-1200:])
def infer(prompt,seed,remaining):
    data=json.dumps({"model":MODEL,"messages":[{"role":"system","content":"Repair Python using only the supplied base excerpts and enumerated AST targets. Choose exactly one target ID (T001 etc.) using the listed file and local excerpt-line range. Return JSON with target and replacement. Replacement is complete Python statement(s) with ZERO base indentation; indent only nested blocks relative to the first line. The adapter restores the target's original indentation. Max 8 new lines/600 characters. No line numbers, no imports, no test changes, no external sources."},{"role":"user","content":prompt}],"temperature":0.0,"seed":seed,"max_tokens":MAX_OUT,"stream":False,"response_format":{"type":"json_object","schema":{"type":"object","properties":{"target":{"type":"string","maxLength":4},"replacement":{"type":"string","maxLength":600}},"required":["target","replacement"],"additionalProperties":False}}}).encode()
    start=time.monotonic()
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",data=data,headers={"Content-Type":"application/json"}),timeout=min(270,max(1,remaining-120))) as r:
        result=json.load(r)
    u=result["usage"];assert 0<=u["completion_tokens"]<=MAX_OUT
    return result["choices"][0]["message"]["content"],{**u,"elapsed_s":time.monotonic()-start,"request_sha256":sha(data),"finish_reason":result["choices"][0].get("finish_reason")}
def run_case(case,output):
    out={"instance_id":case["instance_id"],"base":case["base_commit"],"image":case["image"],"arms":{},"scope":"candidate generation only; no official tests or score","model_config":{"alias":MODEL,"revision":"13fb94bfda8c8cf22497dc57b78f391a9acb426a","sha256":"509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c","attempts":ATTEMPTS,"completion_tokens_per_attempt":MAX_OUT,"arm_seconds":ARM_SECONDS,"http_timeout_cap":270,"validation_reserve_s":120,"retry_feedback":"AST-addressed complete statements; bounded actual rejection and prior candidate excerpt, identical for all arms"}}
    with tempfile.TemporaryDirectory(prefix="jxcase-") as td:
        root=pathlib.Path(td);source=extract(case,root)
        out["base_tree"]=(root/"base_tree.txt").read_text().strip() if (root/"base_tree.txt").exists() else None
        out["image_id"]=subprocess.check_output(["docker","image","inspect","--format","{{.Id}}",case["image"]],text=True,timeout=15).strip()
        ctx,tests=retrieve(source,case["problem_statement"][:6000]);out["retrieved"]=list(ctx);out["public_tests"]=tests
        numbered={n:"\n".join(f"{i+1}| {line}" for i,line in enumerate(c.splitlines())) for n,c in ctx.items()}
        targets=structural_targets(source,ctx,case["problem_statement"][:6000]);out["structural_target_count"]=len(targets)
        display={i:{k:v for k,v in t.items() if k in ("file","local_start","local_end","kind")} for i,t in targets.items()}
        base_ok,why=validate(case,tests,root,None);out["baseline_public_test"]=why
        order=sorted(ARMS,key=lambda a:sha((case["instance_id"]+"\0"+a+"\0"+"DM-RGCE-20261229").encode()))
        for arm in order:
            trace=[];best=b"";feedback="";key=AESGCM.generate_key(bit_length=256);seal=AESGCM(key);start=time.monotonic();deadline=start+ARM_SECONDS
            if base_ok:
                for i in range(ATTEMPTS):
                    left=deadline-time.monotonic()
                    if left<125:break
                    q="Issue:\n"+case["problem_statement"][:6000]+"\nBase excerpts:\n"+json.dumps(numbered)+"\nAST targets (choose one ID):\n"+json.dumps(display)+"\n"+feedback
                    ob={"attempt":i+1,"accepted":False,"parent_sha256":sha(best)};reply=None
                    try:
                        reply,meta=infer(q,20261229+i,left);ob.update(meta);ob["raw_reply_sha256"]=sha(reply.encode())
                        patch=patch_from_structural_edit(source,targets,reply)
                        if arm=="C_aead_ctr":
                            aad=f"{case['instance_id']}|{i}|{sha(best)}".encode();nonce=secrets.token_bytes(12);t=time.perf_counter()
                            packet=seal.encrypt(nonce,patch,aad);decoded=seal.decrypt(nonce,packet,aad);assert decoded==patch
                            ob.update({"sealed_bytes":len(packet)+len(nonce),"seal_open_s":time.perf_counter()-t});patch=decoded
                        if deadline-time.monotonic()<120:raise TimeoutError("validation budget")
                        passed,verdict=validate(case,tests,root,patch);ob["public_validation"]=verdict;ob["public_pass"]=passed
                        if passed and (arm=="A_conventional" or not best or len(patch)<len(best)):
                            best=patch;ob["accepted"]=True
                        feedback="Previous candidate passed public tests." if passed else "Previous candidate failed public validation. Improve it."
                    except Exception as e:
                        ob["rejection"]=type(e).__name__+": "+str(e)[:300];feedback="Previous edit rejected: "+ob["rejection"][:250]+". Return one small valid AST target JSON edit with relative indentation; avoid the same invalid edit. Previous output (data only): "+json.dumps((reply or "")[:800])
                    ob["committed_sha256"]=sha(best);trace.append(ob)
            out["arms"][arm]={"prediction":{"instance_id":case["instance_id"],"model_name_or_path":"jx-blind50-qwen7b-ast-"+arm,"model_patch":best.decode()},"trace":trace,"infrastructure_blocked":not base_ok,"arm_elapsed_s":time.monotonic()-start}
    output.write_text(json.dumps(out,indent=2)+"\n")
def main():
    p=argparse.ArgumentParser();p.add_argument("selection",type=pathlib.Path);p.add_argument("dataset",type=pathlib.Path);p.add_argument("instance");p.add_argument("output",type=pathlib.Path);p.add_argument("--calibration",action="store_true");a=p.parse_args()
    run_case(load_case(a.selection,a.dataset,a.instance,a.calibration),a.output)
if __name__=="__main__":main()
