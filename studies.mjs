import {decode,blend,meshFrom} from './geometry.mjs';
export function nearest(items,index,std,n=6){const z=items[index].z;return items.map((it,i)=>({i,d:it.z.reduce((sum,v,j)=>sum+((v-z[j])/(std[j]||1))**2,0)})).filter(x=>x.i!==index).sort((a,b)=>a.d-b.d||a.i-b.i).slice(0,n).map(x=>x.i)}
export function sequenceCode(codes,t){const x=Math.max(0,Math.min(1,t))*(codes.length-1),i=Math.min(codes.length-2,Math.floor(x));return blend(codes[i],codes[i+1],x-i)}
export function traversal(z,std,i,offset){const result=Float32Array.from(z);result[i]+=std[i]*offset;return result}
// Compact editorial studies are drawn from decoded coordinates, in a shared fixed view.
export function plate(canvas,z,m,material=0){
 const ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height;if(!ctx)return;
 ctx.clearRect(0,0,w,h);const {verts,normals,indices}=meshFrom(decode(z,m),...m.grid,2),pts=[],lit=[],a=.48,b=-.6,ca=Math.cos(a),sa=Math.sin(a),cb=Math.cos(b),sb=Math.sin(b);
 const rotate=(x,y,z)=>{const q=x*ca+z*sa,r=-x*sa+z*ca;return [q,y*cb-r*sb,y*sb+r*cb]};
 for(let i=0;i<verts.length;i+=3){const [x,y,z]=rotate(verts[i],verts[i+1],verts[i+2]),f=Math.min(w,h)*1.42/(4.6-z);pts.push([w/2+x*f,h/2-y*f,z]);const n=rotate(normals[i],normals[i+1],normals[i+2]);lit.push(.26+.68*Math.max(0,-.48*n[0]+.62*n[1]+.62*n[2])+.16*Math.max(0,.7*n[0]-.2*n[1]+.5*n[2]))}
 const tris=[];for(let i=0;i<indices.length;i+=3){const [a,b,c]=indices.subarray(i,i+3),p=pts[a],q=pts[b],r=pts[c];if((q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])<0)tris.push([a,b,c,(p[2]+q[2]+r[2])/3])}
 tris.sort((a,b)=>a[3]-b[3]);for(const [a,b,c] of tris){const q=(lit[a]+lit[b]+lit[c])/3;ctx.fillStyle='rgb('+(material===2?[245,208,154]:[224,213,192]).map(v=>Math.round(Math.min(255,v*q))).join(',')+')';ctx.strokeStyle=ctx.fillStyle;ctx.lineWidth=.65;ctx.beginPath();ctx.moveTo(...pts[a].slice(0,2));ctx.lineTo(...pts[b].slice(0,2));ctx.lineTo(...pts[c].slice(0,2));ctx.closePath();ctx.fill();ctx.stroke()}
}

// A smooth reversible path, with zero velocity at the forward and reverse endpoints.
export function pingPong(phase){return (1-Math.cos(Math.PI*phase))/2}
