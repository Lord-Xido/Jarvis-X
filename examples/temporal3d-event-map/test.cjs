const assert = require('node:assert/strict');
const html = require('node:fs').readFileSync(__dirname+'/index.html','utf8');
const code = html.split('<script>')[1].split('</script>')[0];
const elements = {};
const element = () => ({querySelector:()=>({append(){}}),querySelectorAll:()=>[]});
const document = {
  createElement:element,
  querySelectorAll:name=>name==='section'?[element(),element()]:[],
  getElementById:id=>elements[id]??={}
};
new Function('document','addEventListener','assert',code+`
function draw(){} 
for(let i=0;i<1000;i++){
  const a=initial.map((_,j)=>(i+137*j)%1000);
  assert.deepEqual(inverse(morton(a)),a);
  assert.deepEqual(unpack(pack(a)),a);
}
$('next').onclick();
assert.deepEqual(state.slice(3),[500,0,0]);
const before=state.slice();
$('fault').onclick();
assert.deepEqual(state,before);
assert.match($('status').textContent,/Rollback/);
$('prev').onclick();
assert.deepEqual(state,initial);
commit(Array(6).fill(999));
assert.equal(pack(state),10n**18n-1n);
assert.ok($('next').disabled);
assert.throws(()=>inverse((1n<<60n)-1n));
console.log('PASS');
`)(document,()=>{},assert);
