// JARVIS-X Symbol-ROM/1. Pure procedural ASCII C++ field; no arbitrary input execution.
const W=80000n,H=45000n,FPS=240n,LINE=64n,MAX_FRAMES=1000000n,MAX_READ=1048576;
function layout(glyph=1){if(glyph!==1&&glyph!==8)throw new RangeError("glyph must be 1 or 8");const w=W/BigInt(glyph),h=H/BigInt(glyph);return {w,h,capacity:w*h};}

function line(i){if(typeof i!=="bigint"||i<0n||i>0xffffffffffffffffn)throw new RangeError("line index");const hex=x=>x.toString(16).padStart(16,"0");return ("constexpr auto jx_"+hex(i)+" = 0x"+hex(i^0x9e3779b97f4a7c15n)+"ULL;").padEnd(63," ")+"\n";}

function address(x,y,t,glyph=1){const {w,h,capacity}=layout(glyph);if([x,y,t].some(v=>typeof v!=="bigint")||x<0n||x>=w||y<0n||y>=h||t<0n||t>=MAX_FRAMES)throw new RangeError("coordinate");return t*capacity+y*w+x;}

function coordinate(i,glyph=1){const {w,capacity}=layout(glyph);if(typeof i!=="bigint"||i<0n||i>=capacity*MAX_FRAMES)throw new RangeError("address");return {x:i%capacity%w,y:i%capacity/w,t:i/capacity};}

function read(start,n,glyph=1){const {capacity}=layout(glyph);if(typeof start!=="bigint"||start<0n||!Number.isSafeInteger(n)||n<0||n>MAX_READ||start+BigInt(n)>capacity*MAX_FRAMES)throw new RangeError("read budget");let out="",p=start,left=n;while(left){const s=line(p/LINE),off=Number(p%LINE),take=Math.min(left,64-off);out+=s.slice(off,off+take);p+=BigInt(take);left-=take;}return out;}

function tile(x,y,t,w,h,glyph=1){const g=layout(glyph);address(x,y,t,glyph);if(!Number.isSafeInteger(w)||!Number.isSafeInteger(h)||w<1||h<1||w*h>MAX_READ||x+BigInt(w)>g.w||y+BigInt(h)>g.h)throw new RangeError("tile budget");let out="";for(let row=0;row<h;row++)out+=read(address(x,y+BigInt(row),t,glyph),w,glyph);return out;}

function capacity(glyph=1){const g=layout(glyph);return {symbolsPerFrame:String(g.capacity),symbolsPerSecond:String(g.capacity*FPS),complete64ByteLinesPerSecond:String(g.capacity*FPS/LINE),logicalFrames:String(MAX_FRAMES)};}

function selftest(){let n=0;const check=(v)=>{if(!v)throw Error("assertion "+n);n++;};const reject=f=>{let ok=false;try{f()}catch{ok=true}check(ok);};for(const g of [1,8]){const a=layout(g);for(const t of [0n,1n,999999n])for(const x of [0n,a.w-1n])for(const y of [0n,a.h-1n]){const i=address(x,y,t,g),c=coordinate(i,g);check(c.x===x&&c.y===y&&c.t===t);check(read(i,1,g)===line(i/64n)[Number(i%64n)]);}const i=a.capacity-17n;check(read(i,41,g)===read(i,17,g)+read(a.capacity,24,g));check(tile(3n,4n,2n,17,3,g)===Array.from({length:3},(_,j)=>read(address(3n,4n+BigInt(j),2n,g),17,g)).join(""));reject(()=>address(a.w,0n,0n,g));reject(()=>read(a.capacity*MAX_FRAMES-1n,2,g));}for(const i of [0n,1n,100000000000000n,0xffffffffffffffffn])check(line(i).length===64&&line(i).endsWith("\n"));check(capacity(1).symbolsPerSecond==="864000000000");check(capacity(8).complete64ByteLinesPerSecond==="210937500");check(read(0n,128)===line(0n)+line(1n));reject(()=>read(0n,MAX_READ+1));return {assertions:n,all_pass:true,capacity:[capacity(1),capacity(8)]};}
export {layout,line,address,coordinate,read,tile,capacity,selftest};
