"""Recreated bounded worker adapter; not an OS sandbox."""
import json, pathlib, resource, sys
resource.setrlimit(resource.RLIMIT_CPU,(30,30))
resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
import swarm
def main():
    agent,kind,path=sys.argv[1:]
    raw=swarm.read_input(path)
    tasks={'binary':lambda:swarm.binary(raw),'container':lambda:swarm.structure(raw,kind),'vision':lambda:swarm.visual(raw,kind),'media':lambda:swarm.media(raw,kind),'document':lambda:swarm.pdf(raw,kind),'text':lambda:swarm.text_probe(raw,kind)}
    try:
        value=tasks[agent]()
        print(json.dumps({'status':value.get('status','ok'),'result':value},allow_nan=False))
    except Exception as exc:
        print(json.dumps({'status':'error','error':type(exc).__name__}))
if __name__=='__main__':main()
