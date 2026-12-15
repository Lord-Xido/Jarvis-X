import base64, concurrent.futures, hashlib, json, math, os, pathlib, struct, subprocess, sys, time, urllib.request, urllib.error
from PIL import Image, ImageDraw, ImageFont
ROOT=pathlib.Path(__file__).resolve().parent
D=ROOT/'demo';D.mkdir(exist_ok=True)
text='Generate a synthetic multimodal 3D world from text, RGB and PCM.'
rgb=bytes(v for y in range(32) for x in range(32) for v in (x*8,y*8,(x^y)*8))
pcm=b''.join(struct.pack('<h',int(12000*math.sin(2*math.pi*440*k/16000))) for k in range(16000))
for name,data in [('input.txt',text.encode()),('rgb.raw',rgb),('pcm.raw',pcm)]: (D/name).write_bytes(data)
def run(d,workers):
    d.mkdir(exist_ok=True);a=time.perf_counter();p=subprocess.run([str(ROOT/'vm'),str(D/'input.txt'),str(D/'rgb.raw'),str(D/'pcm.raw'),'20261215','16',str(workers)],cwd=d,check=True,capture_output=True);return json.loads(p.stdout),time.perf_counter()-a
r,t=run(D,4); replay,rt=run(ROOT/'replay',1)
assert r['state_sha256']==replay['state_sha256'] and r['feedback_sha256']==replay['feedback_sha256'];assert (D/'state.3d').read_bytes()==(ROOT/'replay/state.3d').read_bytes(); assert (D/'trace.jsonl').read_bytes()==(ROOT/'replay/trace.jsonl').read_bytes();assert r['commits']==14 and r['rejected']==2 and r['weights_changed']
subprocess.run(['g++','-std=c++17','-O2','kernel_tests.cpp','-o','kernel_tests'],cwd=D,check=True);subprocess.run([str(D/'kernel_tests')],cwd=D,check=True)
port='18765';server=subprocess.Popen([sys.executable,str(ROOT/'service.py')],env=dict(os.environ,PORT=port,HOST='127.0.0.1'),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
url='http://127.0.0.1:'+port
try:
    for _ in range(100):
        try:
            urllib.request.urlopen(url+'/health',timeout=1).read();break
        except OSError:time.sleep(.05)
    def request(tx,im=rgb,au=pcm):
        q={'text':tx,'rgb_b64':base64.b64encode(im).decode(),'pcm_b64':base64.b64encode(au).decode(),'seed':20261215,'steps':16,'workers':4}
        req=urllib.request.Request(url+'/run',json.dumps(q).encode(),{'Content-Type':'application/json'});return json.load(urllib.request.urlopen(req,timeout=60))
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        a=ex.submit(request,text);b=ex.submit(request,text+' New context.');a,b=a.result(),b.result()
    assert a['state_sha256']==r['state_sha256'] and b['state_sha256']!=a['state_sha256']
    c=request(text,bytes(x^255 for x in rgb));d=request(text,rgb,bytes(len(pcm)))
    assert len({x['state_sha256'] for x in (a,b,c,d)})==4
    assert len({x['feedback_sha256'] for x in (a,b,c,d)})==4
    for n,v in a['outputs'].items():assert base64.b64decode(v)==(D/n).read_bytes()
    try:request(text,b'bad');raise AssertionError('accepted invalid RGB')
    except urllib.error.HTTPError as e:assert e.code==400
finally:server.terminate();server.wait(timeout=5)
trace=[json.loads(l) for l in (D/'trace.jsonl').read_text().splitlines()]
assert trace[0]['feedback_in']=='0'*64
for prev,cur in zip(trace,trace[1:]):
    assert cur['feedback_in']==prev['feedback'] and cur['prior_state']==prev['state']
    if not cur['commit']:assert cur['feedback']==prev['feedback'] and cur['state']==prev['state']
# Display actual frames; rejected epochs retain preceding image.
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18);small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',12)
frames=[];last=None
for row in trace:
    i=row['epoch'];p=D/f'frame_{i}.ppm'
    if row['commit']:last=Image.open(p).convert('RGB')
    out=Image.new('RGB',(640,500),'#101a2d');out.paste(last.resize((640,384)),(0,44));dr=ImageDraw.Draw(out);dr.text((14,9),'DR MOAGI  /  MULTIMODAL SYNTHETIC VM',font=font,fill='#dce9fa');dr.text((14,436),f"Epoch {i+1:02}/16  |  {'COMMIT' if row['commit'] else 'ROLLBACK'}  |  {row['words']} -> {row['optimized_words']} words",font=small,fill='#7ce8cb' if row['commit'] else '#ffb39e');dr.text((14,458),'80,000 x 80,000 virtual panel | 320 x 240 actual samples',font=small,fill='#dce9fa');dr.text((14,478),'Committed media SHA256: '+row['feedback'][:24]+'...',font=small,fill='#dce9fa');frames.append(out)
frames[0].save(ROOT.parent/'DM_MMSC_SIVM_feedback.gif',save_all=True,append_images=frames[1:],duration=650,loop=0,optimize=True)
Image.open(D/'panel.ppm').save(ROOT.parent/'DM_MMSC_SIVM_panel.png');Image.open(D/'tile.ppm').save(ROOT.parent/'DM_MMSC_SIVM_tile.png')
receipt=dict(r,vm_executable_bytes=(ROOT/'vm').stat().st_size,wall_seconds_4_workers=t,wall_seconds_1_worker=rt,replay_exact=True,feedback_chain_verified=True,generated_cpp_compile_tests='16/16',local_http_concurrent_jobs=2,http_replay_exact=True,modality_perturbation_tests='3/3 distinct states and media',http_invalid_rgb='400',sampled_pixels_per_path=16*(320*240+256*256),gif_frames=16,gif_duration_seconds=10.4)
(ROOT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
