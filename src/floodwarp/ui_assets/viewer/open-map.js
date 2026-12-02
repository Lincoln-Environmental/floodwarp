import * as THREE from './vendor/three.module.js';

const WORLD = 2 * Math.PI * 6378137;
const TILE_SIZE = 256;
const MAX_TILES = 64;
const MAX_SIDE = 8;

export function tileWindow(bounds, width, height) {
  const [west, south, east, north] = bounds;
  const metresPerPixel = Math.max((east-west)/width, (north-south)/height, .01);
  let zoom = Math.max(0, Math.min(19, Math.floor(Math.log2(WORLD/(TILE_SIZE*metresPerPixel)))));
  for (;;) {
    const count = 2 ** zoom, span = WORLD/count;
    const clamp = value => Math.max(0, Math.min(count-1, Math.floor(value)));
    const x0 = clamp((west+WORLD/2)/span), x1 = clamp((east+WORLD/2)/span);
    const y0 = clamp((WORLD/2-north)/span), y1 = clamp((WORLD/2-south)/span);
    const columns = x1-x0+1, rows = y1-y0+1;
    if (zoom === 0 || (columns*rows <= MAX_TILES && columns <= MAX_SIDE && rows <= MAX_SIDE)) {
      return { zoom, x0, x1, y0, y1, columns, rows, span,
        west:x0*span-WORLD/2, south:WORLD/2-(y1+1)*span,
        key:[zoom,x0,x1,y0,y1].join('/') };
    }
    zoom--;
  }
}

export class OpenMapLayer {
  constructor({ geometry, material, camera, renderer, valid, loadBinary, draw, status }) {
    Object.assign(this, { geometry, material, camera, renderer, valid, loadBinary, draw, status });
    this.active = false; this.generation = 0; this.cache = new Map();
    this.loaded = 0; this.failed = 0; this.total = 0;
  }

  async prepare() {
    if (this.metadata) return;
    if (!this.preparing) this.preparing = (async () => {
      const response = await fetch('./api/map-coordinates');
      if (!response.ok) throw new Error('OpenStreetMap needs the local FloodWarp app. Reopen this viewer from the model results.');
      const result = await response.json();
      if (!result.available) throw new Error(result.message);
      const buffer = await this.loadBinary(result.metadata.resource);
      if (buffer.byteLength !== this.valid.length*8) throw new Error('Map coordinates do not match the saved terrain');
      this.geometry.setAttribute('mapUv', new THREE.InstancedBufferAttribute(new Float32Array(buffer), 2));
      this.metadata = result.metadata;
    })().finally(() => { this.preparing = null; });
    await this.preparing;
  }

  async enable() {
    this.active = true;
    const generation = ++this.generation;
    this.status('Locating OpenStreetMap on the saved terrain…');
    try {
      await this.prepare();
      if (this.active && generation === this.generation) await this.refresh();
    } catch (error) {
      if (this.active && generation === this.generation) this.status(error.message+' Hillshade remains visible.');
    }
  }

  disable() {
    this.active = false; this.generation++;
    clearTimeout(this.timer); this.controller?.abort();
    this.material.uniforms.mapEnabled.value = 0;
    this.material.uniforms.mapTexture.value = null;
    this.texture?.dispose(); this.texture = null; this.key = null;
    for (const bitmap of this.cache.values()) bitmap.close();
    this.cache.clear();
    this.status('OpenStreetMap streams when selected. Internet required.');
  }

  schedule() {
    if (!this.active || !this.metadata) return;
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.refresh(), 250);
  }

  visibleBounds() {
    this.camera.updateMatrixWorld();
    const matrix = new THREE.Matrix4().multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse).elements;
    const positions = this.geometry.attributes.cellCenter.array, uv = this.geometry.attributes.mapUv.array;
    let u0 = Infinity, v0 = Infinity, u1 = -Infinity, v1 = -Infinity;
    for (let i=0; i<this.valid.length; i++) {
      if (!this.valid[i]) continue;
      const x=positions[3*i], y=positions[3*i+1], z=positions[3*i+2];
      const w=matrix[3]*x+matrix[7]*y+matrix[11]*z+matrix[15];
      if (w<=0) continue;
      const cx=matrix[0]*x+matrix[4]*y+matrix[8]*z+matrix[12];
      const cy=matrix[1]*x+matrix[5]*y+matrix[9]*z+matrix[13];
      const cz=matrix[2]*x+matrix[6]*y+matrix[10]*z+matrix[14];
      if (Math.abs(cx)>w*1.02 || Math.abs(cy)>w*1.02 || cz < -w || cz > w) continue;
      u0=Math.min(u0,uv[2*i]); u1=Math.max(u1,uv[2*i]);
      v0=Math.min(v0,uv[2*i+1]); v1=Math.max(v1,uv[2*i+1]);
    }
    if (!Number.isFinite(u0)) return null;
    const [west,south,east,north]=this.metadata.bounds_mercator;
    const [rows,cols]=this.metadata.shape;
    // One terrain cell around visible vertices covers intersecting edge triangles.
    return [west+Math.max(0,u0-1/cols)*(east-west), south+Math.max(0,v0-1/rows)*(north-south),
      west+Math.min(1,u1+1/cols)*(east-west), south+Math.min(1,v1+1/rows)*(north-south)];
  }

  async tile(zoom, x, y, generation) {
    const key=[zoom,x,y].join('/');
    if (this.cache.has(key)) {
      const bitmap=this.cache.get(key); this.cache.delete(key); this.cache.set(key,bitmap);
      return bitmap;
    }
    // Direct browser requests retain normal HTTP caching and the real Referer.
    const response=await fetch(`https://tile.openstreetmap.org/${key}.png`, {
      signal:AbortSignal.any([this.controller.signal,AbortSignal.timeout(12000)]) });
    if (!response.ok) throw new Error(`Map tile HTTP ${response.status}`);
    const bitmap=await createImageBitmap(await response.blob());
    if (!this.active || generation!==this.generation) { bitmap.close(); throw new Error('View changed'); }
    this.cache.set(key,bitmap);
    while (this.cache.size>MAX_TILES) {
      const oldest=this.cache.keys().next().value; this.cache.get(oldest).close(); this.cache.delete(oldest);
    }
    return bitmap;
  }

  async refresh() {
    if (!this.active || !this.metadata) return;
    const bounds=this.visibleBounds();
    if (!bounds) { this.status('Move the view onto the model to load OpenStreetMap.'); return; }
    const size=this.renderer.domElement.getBoundingClientRect();
    const window=tileWindow(bounds,Math.max(1,size.width),Math.max(1,size.height));
    if (this.key===window.key) return;
    this.controller?.abort(); this.controller=new AbortController();
    const generation=++this.generation;
    this.key=window.key; this.window=window; this.loaded=0; this.failed=0;
    this.total=window.columns*window.rows;
    const canvas=document.createElement('canvas');
    canvas.width=window.columns*TILE_SIZE; canvas.height=window.rows*TILE_SIZE;
    const context=canvas.getContext('2d');
    const texture=new THREE.CanvasTexture(canvas);
    texture.minFilter=THREE.LinearFilter; texture.magFilter=THREE.LinearFilter;
    texture.generateMipmaps=false;
    const [west,south,east,north]=this.metadata.bounds_mercator;
    const uniforms=this.material.uniforms;
    uniforms.mapTransform.value.set((east-west)/(window.columns*window.span),(north-south)/(window.rows*window.span),
      (west-window.west)/(window.columns*window.span),(south-window.south)/(window.rows*window.span));
    uniforms.mapTexture.value=texture; uniforms.mapEnabled.value=1;
    this.texture?.dispose(); this.texture=texture;
    this.draw();
    const tasks=[];
    for(let y=window.y0;y<=window.y1;y++)for(let x=window.x0;x<=window.x1;x++)tasks.push([x,y]);
    let next=0;
    const worker=async () => {
      while(this.active && generation===this.generation && next<tasks.length) {
        const [x,y]=tasks[next++];
        try {
          const bitmap=await this.tile(window.zoom,x,y,generation);
          if (!this.active || generation!==this.generation) return;
          context.drawImage(bitmap,(x-window.x0)*TILE_SIZE,(y-window.y0)*TILE_SIZE,TILE_SIZE,TILE_SIZE);
          this.loaded++; texture.needsUpdate=true; this.draw();
        } catch(error) {
          if (!this.active || generation!==this.generation) return;
          this.failed++;
        }
        this.status(`OpenStreetMap · ${this.loaded} of ${this.total} visible tiles loaded`);
      }
    };
    this.status('Streaming OpenStreetMap for the current view…');
    await Promise.all(Array.from({length:Math.min(4,tasks.length)},worker));
    if (this.active && generation===this.generation) this.status(this.failed
      ? `OpenStreetMap: ${this.failed} tiles unavailable. Gaps retain hillshade; reselect the layer to retry.`
      : 'OpenStreetMap · streamed for the current view.');
  }

  inspect() {
    return {active:this.active,loaded:this.loaded,failed:this.failed,total:this.total,
      zoom:this.window?.zoom,key:this.key,cached_tiles:this.cache.size};
  }
}
