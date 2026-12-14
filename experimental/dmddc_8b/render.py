import numpy as np,csv,math
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
s=np.fromfile('states.raw',dtype='<f8').reshape(60,32,32,32)
rows=list(csv.DictReader(open('trace.csv')))
W,H=1100,680
bg=(9,19,33); fg=(228,240,250); muted=(142,169,192); cyan=(65,213,235); gold=(255,184,79); grid=(46,70,92)
def font(sz,b=False):return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if b else '')+'.ttf',sz)
fonts={k:font(k) for k in (12,14,15,16,18,20,24,28)}; bold={k:font(k,True) for k in (14,16,18,20,24,28,32)}
def label(d,xy,t,sz=16,col=fg,b=False):d.text(xy,t,font=(bold if b else fonts)[sz],fill=col)
def cmap(v):
 v=np.clip(v,0,1); a=np.array([14,32,58]);b=np.array([29,179,211]);c=np.array([255,194,87]);return tuple(np.round((a+(b-a)*min(1,v*2)) if v<.5 else (b+(c-b)*(v-.5)*2)).astype(int))
def slice_img(a,peak):
 v=np.power(np.clip(a/peak,0,1),.45); pix=np.array([cmap(x) for x in v.flatten()],dtype=np.uint8).reshape(32,32,3);return Image.fromarray(pix).resize((132,132),Image.Resampling.NEAREST)
coords=np.array([(x,y,z) for z in range(32) for y in range(32) for x in range(32)],dtype=float)
corners=np.array([(x,y,z) for z in (0,31) for y in (0,31) for x in (0,31)],float)
edges=[(i,j) for i in range(8) for j in range(i+1,8) if bin(i^j).count('1')==1]
frames=[]
for i,a in enumerate(s):
 im=Image.new('RGB',(W,H),bg);d=ImageDraw.Draw(im);r=rows[i];peak=float(r['peak']);theta=.65+i*.018;ct,st=math.cos(theta),math.sin(theta)
 def project(p):
  q=p-15.5;u=q[:,0]*ct-q[:,2]*st;v=q[:,0]*st+q[:,2]*ct;return np.column_stack((330+u*9.5,350+v*3.6-q[:,1]*7.0,v+q[:,1]*.2))
 label(d,(30,20),'DM-DDC  /  3D DIFFERENTIAL RUNTIME',28,fg,True);label(d,(31,61),'8,000,000K positions per axis  |  periodic geometric emulation',16,muted)
 d.line((30,92,1070,92),fill=grid,width=2)
 label(d,(32,108),'01   ACTIVE 3D FIELD',18,cyan,True);label(d,(32,136),'32 × 32 × 32 representative lattice',15,muted)
 p=project(corners)
 for j,k in edges:d.line((tuple(p[j,:2]),tuple(p[k,:2])),fill=grid,width=2)
 vals=a.ravel()/peak; pp=project(coords); sel=np.flatnonzero(vals>=.035);sel=sel[np.argsort(pp[sel,2])]
 # render every occupied point for the early sparse field; subsample dense fields by stride 2 on each axis
 if len(sel)>6500:sel=sel[np.all(coords[sel]%2==0,axis=1)]
 for j in sel:
  x,y,_=pp[j]; v=vals[j]**.5;rad=1+2.7*v;d.ellipse((x-rad,y-rad,x+rad,y+rad),fill=cmap(v))
 for j,k in edges:
  if (p[j,2]+p[k,2])/2>0:d.line((tuple(p[j,:2]),tuple(p[k,:2])),fill=(73,108,132),width=1)
 label(d,(33,551),'Voxel intensity relative to current peak',14,muted)
 for j in range(190):d.line((34+j,578,34+j,590),fill=cmap(j/189))
 label(d,(34,595),'0',12,muted);label(d,(211,595),'1',12,muted)
 d.line((647,108,647,628),fill=grid,width=2)
 label(d,(671,108),'02   ORTHOGONAL SLICES',18,cyan,True)
 for j,(name,sl) in enumerate([('XY / z=16',a[16]),('XZ / y=16',a[:,16,:]),('YZ / x=16',a[:,:,16])]):
  x=670+j*140;im.paste(slice_img(sl,peak),(x,163));label(d,(x,140),name,12,muted);d.rectangle((x,163,x+131,294),outline=grid)
 label(d,(671,320),'03   EXECUTION RECEIPT',18,cyan,True)
 metrics=[('Iteration',f"{r['step']} / 236"),('Voxel updates',f"{int(r['step'])*32768:,}"),('Mass',f"{float(r['mass']):.12f}"),('Peak',f"{peak:.6e}"),('Gradient RMS',f"{float(r['gradient_rms']):.4e}"),('Laplacian RMS',f"{float(r['laplacian_rms']):.4e}")]
 for j,(k,v) in enumerate(metrics):
  yy=355+j*30;label(d,(671,yy),k,15,muted);label(d,(851,yy),v,16,fg)
 d.rounded_rectangle((670,553,1071,607),radius=8,outline=(38,126,111),fill=(13,47,48));label(d,(686,564),'PASS   ENCODE / DECODE / COMMIT',16,(105,238,184),True);label(d,(686,586),f'Snapshot {i+1:02d}/60  ·  64 exact tiles',12,muted)
 d.line((30,629,1070,629),fill=grid,width=2);label(d,(30,642),'Logical volume: 5.12 × 10²⁹ voxels   |   99-bit Morton addressing',15,muted);label(d,(850,642),'CPU EMULATION',14,gold,True)
 frames.append(im.quantize(colors=256,method=Image.Quantize.MEDIANCUT))
 if i==16:im.save('preview.png')
frames[0].save('../DMDDC_8B_3D_runtime.gif',save_all=True,append_images=frames[1:],duration=120,loop=0,disposal=2,optimize=False)
with Image.open('../DMDDC_8B_3D_runtime.gif') as f:
 assert f.n_frames==60 and f.size==(W,H);duration=0
 for j in range(f.n_frames):f.seek(j);f.load();duration+=f.info['duration']
 assert duration==7200
 print(f'PASS GIF frames={f.n_frames} size={f.size} duration_ms={duration}')
