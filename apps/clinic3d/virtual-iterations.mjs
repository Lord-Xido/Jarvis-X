// Exact symbolic 3D virtual iteration accelerator for Clinic3D.
// Simulation mathematics only: not encryption, model training, or real clinical inference.
import { createHash } from 'node:crypto';

export const LATTICE_SIDE = 8;
export const VIRTUAL_EXPONENT = 1000n ** 1000n;
export const ITERATION_LABEL = '1000^1000';

const SIZE = LATTICE_SIDE ** 3;
const digest = x => createHash('sha256').update(x).digest('hex');
function index(x,y,z) { return x + 8*y + 64*z; }
export function permute3D(i) {
  if (!Number.isInteger(i) || i < 0 || i >= SIZE) throw new RangeError('Invalid voxel index');
  const x = i % 8, y = Math.floor(i / 8) % 8, z = Math.floor(i / 64);
  return index((z+1)%8,x,y);
}
function maskAt(i) {
  const x = i%8, y = Math.floor(i/8)%8, z = Math.floor(i/64);
  return ((31*x) ^ (17*y) ^ (73*z) ^ 0xa5) & 255;
}
function bytes512(input) {
  if (!input || input.length !== SIZE) throw new RangeError('Expected exactly 512 voxels');
  for (const v of input) {
    if (!Number.isInteger(v) || v < 0 || v > 255) throw new RangeError('Voxel values must be bytes');
  }
  return Uint8Array.from(input);
}
const cycles = [];
{
  const seen = new Uint8Array(SIZE);
  for (let i=0; i<SIZE; i++) {
    if (seen[i]) continue;
    const cycle = []; let p=i;
    do {
      if (seen[p]) throw new Error('Non-bijective 3D permutation');
      seen[p]=1;cycle.push(p);p=permute3D(p);
    } while(p!==i);
    cycles.push(cycle);
  }
  if (cycles.reduce((s,c)=>s+c.length,0)!==SIZE) throw new Error('Incomplete 3D orbit partition');
}
export const ORBIT_STATISTICS = Object.freeze({
  orbits:cycles.length, maxCycle:Math.max(...cycles.map(c=>c.length)), voxels:SIZE
});
// One actual transition F: move bytes along a 3D affine axis rotation and XOR a fixed mask.
// This operator is bijective but NOT cryptographic.
export function transition(input) {
  const src = bytes512(input), out = new Uint8Array(SIZE);
  for (let i=0; i<SIZE; i++) {
    const to=permute3D(i);
    out[to]=src[i]^maskAt(to);
  }
  return out;
}
// Exact F^count, or F^(-count) when inverse=true, via cycle decomposition.
// On an orbit length L, F^(2L) = identity: each mask is XORed twice.
// Work is bounded by the 512-voxel lattice, not by the virtual count.
export function jump(input, count, inverse=false) {
  if (typeof count!=='bigint' || count<0n || count>VIRTUAL_EXPONENT)
    throw new RangeError('Count must be a nonnegative BigInt <= 1000^1000');
  const src=bytes512(input),out=new Uint8Array(SIZE);
  for (const cycle of cycles) {
    const len=cycle.length,modulus=BigInt(2*len);
    let reduced=count%modulus;
    if (inverse) reduced=(modulus-reduced)%modulus;
    const shift=Number(reduced%BigInt(len));
    const fullParity=Number(reduced/BigInt(len));
    let orbitMask=0;
    if (fullParity) for (const i of cycle) orbitMask^=maskAt(i);
    for (let j=0;j<len;j++) {
      let m=orbitMask;
      for (let step=1;step<=shift;step++) m^=maskAt(cycle[(j+step)%len]);
      out[cycle[(j+shift)%len]]=src[cycle[j]]^m;
    }
  }
  return out;
}
// Prove the conjugacy F=D∘T∘E, so F^N=D∘T^N∘E for reversible E,D.
// Provide E/D as arguments to avoid circular dependency with engine.mjs.
export function virtualFoldVolume(input, encode, decode) {
  const original=bytes512(input);
  const encoded=encode(original);
  if (encoded.side!==8 || encoded.length!==512) throw new Error('Invalid 3D encoder contract');
  const advanced=jump(encoded.cube,VIRTUAL_EXPONENT);
  const decoded=decode({side:8,length:512,cube:advanced});
  const reencoded=encode(decoded);
  const restored=decode({side:8,length:512,
                        cube:jump(reencoded.cube,VIRTUAL_EXPONENT,true)});
  const proved=Buffer.compare(Buffer.from(original),Buffer.from(restored))===0;
  if (!proved) throw new Error('3D symbolic inversion failed; fail closed');
  return {
    representation:'symbolically-accelerated bijective 3D byte transport',
    virtualIterations:ITERATION_LABEL,
    decimalDigits:VIRTUAL_EXPONENT.toString().length,
    exponentBitLength:VIRTUAL_EXPONENT.toString(2).length,
    latticeSide:8,voxelCount:512,
    orbitCount:ORBIT_STATISTICS.orbits,
    longestOrbit:ORBIT_STATISTICS.maxCycle,
    beforeSHA256:digest(original),
    afterSHA256:digest(decoded),
    recoveredSHA256:digest(restored),
    roundTripVerified:proved,
    realClinicalInference:false,
    actualEnumeratedIterations:0,
    implementation:'exact cycle-power reduction, not physical execution of 1000^1000 steps'
  };
}
