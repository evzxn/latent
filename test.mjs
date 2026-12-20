import fs from 'node:fs';
import assert from 'node:assert/strict';
import {decode,blend,meshFrom} from './geometry.mjs';
const m=JSON.parse(fs.readFileSync('model.json')),ref=JSON.parse(fs.readFileSync('training/parity.json'));
assert.equal(m.metrics.train+m.metrics.validation+m.metrics.test,6000);assert.equal(m.items.length,600);assert.equal(m.latent_dim,8);
let worst=0;
for(let j=0;j<ref.ids.length;j++){const z=m.items[ref.ids[j]].z,result=decode(z,m);assert.equal(result.length,32*16*3);for(let i=0;i<result.length;i++)worst=Math.max(worst,Math.abs(result[i]-ref.expected[j][i]));const mesh=meshFrom(result,...m.grid);assert.equal(mesh.indices.length,64*32*6);assert.ok(mesh.indices.every(x=>x<mesh.verts.length/3));assert.ok(mesh.verts.every(Number.isFinite));assert.ok(mesh.normals.every(Number.isFinite));for(let i=0;i<mesh.normals.length;i+=3)assert.ok(Math.abs(Math.hypot(...mesh.normals.slice(i,i+3))-1)<.001)}
assert.ok(worst<.0001,'Python/JS parity '+worst);
const a=m.items[0].z,b=m.items[52].z;for(const t of [0,.1,.5,.9,1])assert.ok(decode(blend(a,b,t),m).every(Number.isFinite));
for(let d=0;d<8;d++)for(const sign of [-2,2]){const z=Float32Array.from(a);z[d]+=sign*m.zstd[d];assert.ok(decode(z,m).every(Number.isFinite))}
assert.ok(m.metrics.ae_rmse<m.metrics.pca_rmse);console.log('PASS: dataset counts, mesh topology and normals, decoder Python/JS parity (max abs error '+worst.toExponential(3)+'), interpolation and all dimension traversals.');

const {nearest,sequenceCode,traversal}=await import('./studies.mjs');
const codes=[m.items[0].z,m.items[52].z,m.items[123].z];
for(const [t,i] of [[0,0],[.5,1],[1,2]])assert.deepEqual(sequenceCode(codes,t),Float32Array.from(codes[i]));
for(let t=0;t<=1;t+=.025)assert.ok(decode(sequenceCode(codes,t),m).every(Number.isFinite));
const neighbors=nearest(m.items,0,m.zstd);assert.equal(neighbors.length,6);assert.equal(new Set(neighbors).size,6);assert.ok(!neighbors.includes(0));
const distances=m.items.map((it,i)=>({i,d:it.z.reduce((sum,v,j)=>sum+((v-m.items[0].z[j])/m.zstd[j])**2,0)})).filter(x=>x.i!==0).sort((a,b)=>a.d-b.d);
assert.deepEqual(neighbors,distances.slice(0,6).map(x=>x.i));
for(let i=0;i<8;i++){const t=traversal(codes[0],m.zstd,i,2);for(let j=0;j<8;j++)if(i!==j)assert.equal(t[j],Math.fround(codes[0][j]));assert.ok(decode(t,m).every(Number.isFinite))}
console.log('PASS: sequence endpoints, intermediate finite geometry, full-dimensional nearest neighbors, isolated variation studies.');

const {pingPong}=await import('./studies.mjs');
assert.equal(pingPong(0),0);assert.equal(pingPong(1),1);assert.equal(pingPong(2),0);
for(const t of [.1,.25,.5,.75,.9]){assert.ok(Math.abs(pingPong(t)-pingPong(2-t))<1e-12);assert.ok(Math.abs(pingPong(t)-pingPong(t+2))<1e-12)}
for(let i=0;i<100;i++)assert.ok(pingPong(i/100)<pingPong((i+1)/100));
console.log('PASS: continuous reversible playback, exact endpoints and repeat cycles.');

for(const it of m.items){
  assert.equal(it.z.length,8);assert.ok(it.z.every(Number.isFinite));
  const raw=decode(it.z,m);assert.ok(raw.every(Number.isFinite));
  const mesh=meshFrom(raw,...m.grid,2);
  assert.ok(mesh.verts.every(Number.isFinite));assert.ok(mesh.normals.every(Number.isFinite));
  assert.ok(mesh.indices.every(i=>i<mesh.verts.length/3));
}
const plates=JSON.parse(fs.readFileSync('plates.json'));
assert.equal(plates.length,24);assert.equal(new Set(plates).size,24);
assert.ok(plates.every(i=>i>=0&&i<m.items.length&&fs.existsSync('plates/'+i+'.webp')));
console.log('PASS: all 600 held-out codes generate finite geometry; 24 distinct curated plate assets present.');
