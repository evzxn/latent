// Exported network inference (same affine/tanh layers as training/train.py).
export function dense(x,w,b,activation=false){const out=Float32Array.from(b);for(let i=0;i<x.length;i++)for(let j=0;j<out.length;j++)out[j]+=x[i]*w[i][j];if(activation)for(let j=0;j<out.length;j++)out[j]=Math.tanh(out[j]);return out}
export function decode(z,m){const [w0,b0,w1,b1]=m.decoder;const scores=dense(dense(z,w0,b0,true),w1,b1);const out=Float32Array.from(m.center);for(let i=0;i<scores.length;i++){const s=scores[i]*m.scale,row=m.basis[i];for(let j=0;j<out.length;j++)out[j]+=s*row[j]}return out}
export function blend(a,b,t){return Float32Array.from(a,(v,i)=>v+(b[i]-v)*t)}
function cat(a,b,c,d,t){return .5*((2*b)+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t*t*t)}
export function meshFrom(raw,U,V,mult=2){const R=U*mult,C=V*mult,verts=new Float32Array(R*C*3),normals=new Float32Array(verts.length),indices=new Uint16Array(R*C*6);const sample=(i,j,k)=>raw[((i+U)%U*V+(j+V)%V)*3+k];
 for(let i=0;i<R;i++)for(let j=0;j<C;j++){let a=Math.floor(i/mult),b=Math.floor(j/mult),s=i/mult-a,t=j/mult-b,p=(i*C+j)*3;for(let k=0;k<3;k++){const row=n=>cat(sample(n,b-1,k),sample(n,b,k),sample(n,b+1,k),sample(n,b+2,k),t);verts[p+k]=cat(row(a-1),row(a),row(a+1),row(a+2),s)}}
 const at=(i,j)=>(((i+R)%R)*C+(j+C)%C)*3;let q=0;
 for(let i=0;i<R;i++)for(let j=0;j<C;j++){let a=at(i,j),l=at(i,j-1),r=at(i,j+1),u=at(i-1,j),d=at(i+1,j);let vx=verts[r]-verts[l],vy=verts[r+1]-verts[l+1],vz=verts[r+2]-verts[l+2],ux=verts[d]-verts[u],uy=verts[d+1]-verts[u+1],uz=verts[d+2]-verts[u+2];let x=vy*uz-vz*uy,y=vz*ux-vx*uz,z=vx*uy-vy*ux,n=Math.hypot(x,y,z)||1;normals[a]=x/n;normals[a+1]=y/n;normals[a+2]=z/n;let k=a/3,b=at(i,j+1)/3,c=at(i+1,j)/3,e=at(i+1,j+1)/3;indices.set([k,b,c,b,e,c],q);q+=6}
 return {verts,normals,indices};
}
const vertex=`#version 300 es
in vec3 pos;in vec3 normal;
uniform vec2 rotation;uniform float aspect;uniform float zoom;
out vec3 N;out vec3 P;
void main(){float c=cos(rotation.x),s=sin(rotation.x),d=cos(rotation.y),e=sin(rotation.y);mat3 ry=mat3(c,0.,-s,0.,1.,0.,s,0.,c);mat3 rx=mat3(1.,0.,0.,0.,d,e,0.,-e,d);mat3 R=rx*ry;P=R*pos;N=R*normal;float depth=4.6-P.z;float focal=2.25*zoom;gl_Position=vec4(P.x*focal/aspect,P.y*focal,(depth-1.)*.75,depth);}`;
const fragment=`#version 300 es
precision highp float;in vec3 N;in vec3 P;out vec4 frag;
uniform int material;
float lobe(vec3 r,vec3 dir,float width){return exp((dot(r,normalize(dir))-1.)*width);}
void main(){
 vec3 n=normalize(N),v=normalize(vec3(0.,0.,4.6)-P),r=reflect(-v,n);
 float key=max(dot(n,normalize(vec3(-.68,.88,.72))),0.);
 float fill=max(dot(n,normalize(vec3(.76,-.26,.55))),0.);
 float rim=max(dot(n,normalize(vec3(.35,.8,-.85))),0.);
 float fres=pow(1.-max(dot(n,v),0.),3.);
 vec3 base=material==1?vec3(.38,.20,.095):material==2?vec3(.90,.73,.48):vec3(.79,.76,.69);
 vec3 c=base*(.24+key*.85+fill*.23)+vec3(1.,.88,.72)*rim*.13;
 float spec=material==1? .58:material==2?.19:.10;
 c+=vec3(1.,.89,.72)*lobe(r,vec3(-.7,.65,.75),material==1?17.:8.)*spec;
 c+=vec3(.71,.80,.93)*lobe(r,vec3(.85,.35,-.1),22.)*spec*.65;
 c+=base*fres*(material==2?.35:.13);
 float grain=fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453)-.5;
 c+=grain*.018;c=pow(clamp(c,0.,1.),vec3(.92));frag=vec4(c,1.);
}`;
function shader(gl,type,source){const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s}
export class Sculpture {
 constructor(canvas,{hero=false,material=0,scale=1.12}={}){this.canvas=canvas;this.hero=hero;this.yaw=hero?-.4:.5;this.pitch=hero?-.65:-.6;this.material=material;this.defaultZoom=scale;this.zoom=scale;this.orbit=!matchMedia('(prefers-reduced-motion: reduce)').matches;this.visible=true;this.drag=null;
  this.gl=canvas.getContext('webgl2',{alpha:true,antialias:true,premultipliedAlpha:false,preserveDrawingBuffer:false});
  if(this.gl){let g=this.gl;this.program=g.createProgram();g.attachShader(this.program,shader(g,g.VERTEX_SHADER,vertex));g.attachShader(this.program,shader(g,g.FRAGMENT_SHADER,fragment));g.linkProgram(this.program);if(!g.getProgramParameter(this.program,g.LINK_STATUS))throw Error(g.getProgramInfoLog(this.program));this.pbuf=g.createBuffer();this.nbuf=g.createBuffer();this.ibuf=g.createBuffer();this.attr=[g.getAttribLocation(this.program,'pos'),g.getAttribLocation(this.program,'normal')];this.uni={rotation:g.getUniformLocation(this.program,'rotation'),aspect:g.getUniformLocation(this.program,'aspect'),zoom:g.getUniformLocation(this.program,'zoom'),material:g.getUniformLocation(this.program,'material')};g.enable(g.DEPTH_TEST);g.clearColor(0,0,0,0);}
  else this.ctx=canvas.getContext('2d');
  new IntersectionObserver(entries=>this.visible=entries[0].isIntersecting).observe(canvas);
  if(!hero){canvas.addEventListener('pointerdown',e=>{this.drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)});canvas.addEventListener('pointermove',e=>{if(!this.drag)return;this.yaw+=(e.clientX-this.drag[0])*.008;this.pitch=Math.max(-1.45,Math.min(1.45,this.pitch+(e.clientY-this.drag[1])*.008));this.drag=[e.clientX,e.clientY]});for(const type of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(type,()=>this.drag=null);canvas.addEventListener('wheel',e=>{if(!e.ctrlKey&&!e.metaKey)return;e.preventDefault();this.zoom=Math.max(.7,Math.min(1.75,this.zoom-e.deltaY*.001));},{passive:false})}
 }
 setMesh(raw,m){this.mesh=meshFrom(raw,...m.grid,this.gl?4:2);this.dirty=true;if(this.gl){const g=this.gl;g.bindBuffer(g.ARRAY_BUFFER,this.pbuf);g.bufferData(g.ARRAY_BUFFER,this.mesh.verts,g.DYNAMIC_DRAW);g.bindBuffer(g.ARRAY_BUFFER,this.nbuf);g.bufferData(g.ARRAY_BUFFER,this.mesh.normals,g.DYNAMIC_DRAW);g.bindBuffer(g.ELEMENT_ARRAY_BUFFER,this.ibuf);g.bufferData(g.ELEMENT_ARRAY_BUFFER,this.mesh.indices,g.STATIC_DRAW)}}
 reset(){this.yaw=.5;this.pitch=-.6;this.zoom=this.defaultZoom}
 draw(dt){if(!this.mesh||!this.visible)return;if(this.orbit&&!this.drag)this.yaw+=dt*.085;const c=this.canvas,r=c.getBoundingClientRect(),dpr=Math.min(devicePixelRatio,1.7);if(!r.width||!r.height)return;const w=Math.round(r.width*dpr),h=Math.round(r.height*dpr);if(c.width!==w||c.height!==h){c.width=w;c.height=h;this.dirty=true}const pose=[this.yaw,this.pitch,this.zoom,this.material].join(',');if(!this.dirty&&this.lastPose===pose)return;this.lastPose=pose;this.dirty=false;
  // Keep sculpture scale balanced on narrow viewport.
  const aspect=w/h,zoom=this.zoom*Math.min(1,aspect*1.33);
  if(this.gl){let g=this.gl;g.viewport(0,0,w,h);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);g.useProgram(this.program);g.uniform2f(this.uni.rotation,this.yaw,this.pitch);g.uniform1f(this.uni.aspect,aspect);g.uniform1f(this.uni.zoom,zoom);g.uniform1i(this.uni.material,this.material);for(let i=0;i<2;i++){g.bindBuffer(g.ARRAY_BUFFER,i===0?this.pbuf:this.nbuf);g.enableVertexAttribArray(this.attr[i]);g.vertexAttribPointer(this.attr[i],3,g.FLOAT,false,0,0)}g.bindBuffer(g.ELEMENT_ARRAY_BUFFER,this.ibuf);g.drawElements(g.TRIANGLES,this.mesh.indices.length,g.UNSIGNED_SHORT,0)}
  else if(this.ctx){const ctx=this.ctx;ctx.clearRect(0,0,w,h);const points=[],v=this.mesh.verts;const ca=Math.cos(this.yaw),sa=Math.sin(this.yaw),cb=Math.cos(this.pitch),sb=Math.sin(this.pitch);for(let i=0;i<v.length;i+=3){let x=v[i]*ca+v[i+2]*sa,z=-v[i]*sa+v[i+2]*ca,y=v[i+1]*cb-z*sb;z=v[i+1]*sb+z*cb;const f=h*.5*2.25*zoom/(4.6-z);points.push([w/2+x*f,h/2-y*f,z])}const tri=[];for(let i=0;i<this.mesh.indices.length;i+=3){let a=points[this.mesh.indices[i]],b=points[this.mesh.indices[i+1]],c=points[this.mesh.indices[i+2]],area=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);if(area<0)tri.push([a,b,c,(a[2]+b[2]+c[2])/3,Math.min(1,Math.abs(area)/80)])}tri.sort((a,b)=>a[3]-b[3]);for(const [a,b,c,z,f] of tri){let l=.32+.45*f+.16*z;const rgb=this.material===1?[190,125,75]:this.material===2?[250,221,170]:[235,225,203];ctx.fillStyle='rgb('+rgb.map(v=>Math.round(Math.max(0,Math.min(255,v*l)))).join(',')+')';ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.lineTo(c[0],c[1]);ctx.closePath();ctx.fill();ctx.strokeStyle=ctx.fillStyle;ctx.stroke()}}
 }
}
