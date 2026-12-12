import test from 'node:test';
import assert from 'node:assert/strict';
import {randomBytes} from 'node:crypto';
import {encodeCube,decodeCube,run,setEnabled} from '../engine.mjs';
import {VIRTUAL_EXPONENT,ORBIT_STATISTICS,permute3D,transition,jump,
 virtualFoldVolume} from '../virtual-iterations.mjs';

test('1000^1000 has exact arithmetic representation',()=>{
 assert.equal(VIRTUAL_EXPONENT.toString().length,3001);
 assert.equal(VIRTUAL_EXPONENT.toString(2).length,9966);
 assert.ok(ORBIT_STATISTICS.orbits>0);
 assert.ok(ORBIT_STATISTICS.maxCycle<=24);
});
test('3D permutation is bijective on all 512 voxels',()=>{
 assert.equal(new Set(Array.from({length:512},(_,i)=>permute3D(i))).size,512);
});
test('exact jump equals explicit evolution for small N',()=>{
 const v=Uint8Array.from(randomBytes(512));
 let expected=Uint8Array.from(v);
 for(let n=0;n<=72;n++){
   assert.deepEqual(jump(v,BigInt(n)),expected,'count='+n);
   expected=transition(expected);
 }
});
test('huge powers compose algebraically and invert exactly',()=>{
 const v=Uint8Array.from(randomBytes(512));
 const a=jump(v,VIRTUAL_EXPONENT);
 assert.deepEqual(jump(a,VIRTUAL_EXPONENT,true),v);
 assert.deepEqual(jump(v,VIRTUAL_EXPONENT),jump(v,VIRTUAL_EXPONENT%48n));
 assert.notDeepEqual(a,v,'virtual transform should be nontrivial for this 3D operator');
});
test('forward and inverse hold for random small counts',()=>{
 const v=Uint8Array.from(randomBytes(512));
 for(const n of [0n,1n,2n,3n,7n,8n,16n,24n,48n,1234n,999999n]){
   assert.deepEqual(jump(jump(v,n),n,true),v);
 }
});
test('E/D conjugate compression proof is exact',()=>{
 const v=Uint8Array.from(randomBytes(512)),proof=virtualFoldVolume(v,encodeCube,decodeCube);
 assert.equal(proof.roundTripVerified,true);
 assert.equal(proof.beforeSHA256,proof.recoveredSHA256);
 assert.equal(proof.virtualIterations,'1000^1000');
 assert.equal(proof.actualEnumeratedIterations,0);
});
test('reject invalid counts and malformed inputs',()=>{
 const v=Uint8Array.from(randomBytes(512));
 assert.throws(()=>jump(v,-1n),RangeError);
 assert.throws(()=>jump(v,VIRTUAL_EXPONENT+1n),RangeError);
 assert.throws(()=>jump(v,1),RangeError);
 assert.throws(()=>jump(v.subarray(0,511),3n),RangeError);
});
test('full clinic pipeline keeps three authentication gates and no orders',()=>{
 setEnabled(true);
 const r=run({text:'jaw swelling and trouble swallowing',flags:[],language:'en'});
 assert.equal(r.stageProofs.length,3);
 assert.equal(r.orders.length,0);
 assert.equal(r.classification,'SIMULATION_RED_FLAG');
 assert.equal(r.virtualIterations.roundTripVerified,true);
 assert.equal(r.virtualIterations.decimalDigits,3001);
 assert.equal(r.bytecode.instructionCount,15);
 assert.equal(r.bytecode.wordBits,32);
});
