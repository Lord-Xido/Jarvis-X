import os, secrets, threading, json
from pathlib import Path
from fastapi import FastAPI, Request, HTTPException, Header, Depends
from fastapi.responses import HTMLResponse, Response, JSONResponse
from starlette.concurrency import run_in_threadpool
from engine import Engine, LIMIT, pixel_address
KEY=bytes.fromhex(os.environ['JX_KEY']); TOKEN=os.environ['JX_TOKEN']
if len(TOKEN)<24: raise RuntimeError('JX_TOKEN must be at least 24 characters')
engine=Engine(os.environ.get('JX_STORE','store'),KEY,int(os.environ.get('JX_WORKERS','4')))
app=FastAPI(title='JARVIS-X cloud visual runtime',docs_url=None,redoc_url=None,openapi_url=None)
slots=threading.BoundedSemaphore(2)
def auth(authorization:str=Header(default='')):
 if not secrets.compare_digest(authorization,'Bearer '+TOKEN): raise HTTPException(401,'Unauthorized')
def call(fn,*args):
 if not slots.acquire(blocking=False): raise HTTPException(503,'Busy; retry')
 try: return fn(*args)
 except (ValueError,KeyError,StopIteration,FileNotFoundError): raise HTTPException(400,'Invalid input or unavailable object')
 except Exception: raise HTTPException(422,'Processing or integrity verification failed')
 finally: slots.release()
@app.get('/')
def home(): return HTMLResponse(Path(__file__).with_name('index.html').read_text(),headers={'Cache-Control':'no-store'})
@app.get('/health')
def health(): return {'status':'ok'}
@app.post('/jobs',dependencies=[Depends(auth)])
async def ingest(request:Request,modality:str,name:str='upload.bin'):
 # bounded streaming reads; no multipart spool
 data=bytearray()
 async for chunk in request.stream():
  if len(data)+len(chunk)>LIMIT: raise HTTPException(413,'Input exceeds 32 MiB')
  data.extend(chunk)
 m=await run_in_threadpool(call,engine.ingest,bytes(data),name,modality)
 return m
@app.get('/jobs/{job}',dependencies=[Depends(auth)])
def manifest(job:str): return call(engine.manifest,job)
@app.get('/jobs/{job}/restore',dependencies=[Depends(auth)])
def restore(job:str): return Response(call(engine.restore,job),media_type='application/octet-stream',headers={'Cache-Control':'no-store','Content-Disposition':'attachment; filename="restored.bin"'})
@app.get('/jobs/{job}/preview',dependencies=[Depends(auth)])
def preview(job:str): return Response(call(engine.preview_png,job),media_type='image/png',headers={'Cache-Control':'no-store'})
@app.get('/jobs/{job}/tile/{tx}/{ty}',dependencies=[Depends(auth)])
def tile(job:str,tx:int,ty:int):
 png,r=call(engine.virtual_tile,job,tx,ty); return Response(png,media_type='image/png',headers={'X-JX-Receipt':json.dumps(r,separators=(',',':')),'Cache-Control':'no-store'})
@app.get('/address',dependencies=[Depends(auth)])
def address(x:int,y:int,c:int=0,b:int=0): return {'bit_address':call(pixel_address,x,y,c,b),'tile':[x//1024,y//1024],'local':[x%1024,y%1024]}

@app.get('/jobs/{job}/tile/{tx}/{ty}/power',dependencies=[Depends(auth)])
def tile_power(job:str,tx:int,ty:int,steps:int=10**18):
 png,r=call(engine.virtual_tile_power,job,tx,ty,steps)
 return Response(png,media_type='image/png',headers={'X-JX-Receipt':json.dumps(r,separators=(',',':')),'Cache-Control':'no-store'})
