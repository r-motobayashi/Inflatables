"use strict";

const token = new URLSearchParams(location.search).get("token") || "";
const elements = Object.fromEntries([
  "mesh-file", "drop-zone", "mesh-summary", "mesh-name", "vertex-count", "face-count",
  "plane-controls", "azimuth", "elevation", "offset", "azimuth-output", "elevation-output",
  "offset-output", "reset-plane", "cut-button", "status", "viewport", "empty-state",
  "reset-view", "view-label", "load-example"
].map(id => [id, document.getElementById(id)]));

const state = {
  meshId: null, fileName: null, vertices: null, faces: null,
  center: [0, 0, 0], diagonal: 1, renderer: null, busy: false
};

function setStatus(message, error = false) {
  elements.status.textContent = message;
  elements.status.classList.toggle("error", error);
}

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  headers.set("X-Session-Token", token);
  const response = await fetch(path, { ...options, headers });
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try { message = (await response.json()).error || message; } catch (_) {}
    throw new Error(message);
  }
  return response;
}

function normalFromAngles() {
  const azimuth = Number(elements.azimuth.value) * Math.PI / 180;
  const elevation = Number(elements.elevation.value) * Math.PI / 180;
  const cosine = Math.cos(elevation);
  return [cosine * Math.cos(azimuth), cosine * Math.sin(azimuth), Math.sin(elevation)];
}

function currentPlane() {
  const normal = normalFromAngles();
  const distance = Number(elements.offset.value) * state.diagonal;
  return {
    normal,
    point: state.center.map((value, index) => value + distance * normal[index]),
    distance
  };
}

function updatePlane() {
  const plane = currentPlane();
  elements["azimuth-output"].textContent = `${Number(elements.azimuth.value).toFixed(1)}°`;
  elements["elevation-output"].textContent = `${Number(elements.elevation.value).toFixed(1)}°`;
  elements["offset-output"].textContent = plane.distance.toPrecision(5);
  if (state.renderer) state.renderer.setPlane(plane.point, plane.normal);
}

async function loadFile(file) {
  if (!file) return;
  setStatus(`${file.name} を読み込んでいます…`);
  elements["cut-button"].disabled = true;
  try {
    const response = await api("/api/mesh", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream", "X-Filename": file.name },
      body: file
    });
    applyMeshData(await response.json());
  } catch (error) {
    setStatus(error.message, true);
  }
}

async function loadExample() {
  setStatus("同梱サンプルを読み込んでいます…");
  try {
    const response = await api("/api/example");
    applyMeshData(await response.json());
  } catch (error) {
    setStatus(error.message, true);
  }
}

function applyMeshData(data) {
    state.meshId = data.meshId;
    state.fileName = data.name;
    state.vertices = new Float64Array(data.vertices);
    state.faces = new Uint32Array(data.faces);
    state.center = data.minimum.map((value, index) => 0.5 * (value + data.maximum[index]));
    state.diagonal = Math.hypot(...data.maximum.map((value, index) => value - data.minimum[index]));
    elements["mesh-name"].textContent = data.name;
    elements["vertex-count"].textContent = data.vertexCount.toLocaleString();
    elements["face-count"].textContent = data.faceCount.toLocaleString();
    elements["mesh-summary"].classList.remove("is-hidden");
    elements["plane-controls"].classList.remove("is-disabled");
    elements["empty-state"].classList.add("is-hidden");
    elements["cut-button"].disabled = false;
    elements["view-label"].textContent = "LIVE PREVIEW";
    elements.azimuth.value = "0";
    elements.elevation.value = "0";
    elements.offset.value = "0";
    if (state.renderer) state.renderer.dispose();
    state.renderer = new MeshRenderer(elements.viewport, state.vertices, state.faces, state.center, state.diagonal);
    updatePlane();
    setStatus(`${data.vertexCount.toLocaleString()}頂点 / ${data.faceCount.toLocaleString()}三角形を読み込みました。`);
}

async function cutAndDownload() {
  if (!state.meshId || state.busy) return;
  state.busy = true;
  elements["cut-button"].disabled = true;
  setStatus("切断・検証・ZIP作成を実行中…");
  try {
    const plane = currentPlane();
    const response = await api("/api/cut", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Source-Name": state.fileName },
      body: JSON.stringify({ meshId: state.meshId, point: plane.point, normal: plane.normal })
    });
    const result = await response.json();
    const archiveResponse = await api(`/api/result/${result.resultId}`);
    const blob = await archiveResponse.blob();
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = result.filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(link.href);
    setStatus(`保存しました。\n${result.message}`);
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    state.busy = false;
    elements["cut-button"].disabled = !state.meshId;
  }
}

class MeshRenderer {
  constructor(canvas, vertices, faces, center, diagonal) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl", { antialias: true, alpha: false });
    if (!this.gl) throw new Error("このブラウザではWebGLを利用できません");
    this.vertices = vertices;
    this.faces = faces;
    this.center = [...center];
    this.diagonal = diagonal;
    this.yaw = -0.72;
    this.pitch = 0.42;
    this.distance = 1.65 * diagonal;
    this.target = [...center];
    this.drag = null;
    this.program = this.createProgram();
    this.locations = {
      position: this.gl.getAttribLocation(this.program, "aPosition"),
      normal: this.gl.getAttribLocation(this.program, "aNormal"),
      color: this.gl.getAttribLocation(this.program, "aColor"),
      matrix: this.gl.getUniformLocation(this.program, "uMatrix"),
      light: this.gl.getUniformLocation(this.program, "uLight"),
      alpha: this.gl.getUniformLocation(this.program, "uAlpha")
    };
    this.buildMeshBuffers();
    this.buildPlaneBuffers();
    this.bindEvents();
    this.resizeObserver = new ResizeObserver(() => this.render());
    this.resizeObserver.observe(canvas);
  }

  createProgram() {
    const gl = this.gl;
    const vertex = `
      attribute vec3 aPosition; attribute vec3 aNormal; attribute vec3 aColor;
      uniform mat4 uMatrix; uniform vec3 uLight;
      varying vec3 vColor; varying float vShade;
      void main() {
        gl_Position = uMatrix * vec4(aPosition, 1.0);
        vColor = aColor;
        vShade = 0.40 + 0.60 * abs(dot(normalize(aNormal), normalize(uLight)));
      }`;
    const fragment = `
      precision mediump float; varying vec3 vColor; varying float vShade; uniform float uAlpha;
      void main() { gl_FragColor = vec4(vColor * vShade, uAlpha); }`;
    const compile = (type, source) => {
      const shader = gl.createShader(type); gl.shaderSource(shader, source); gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      return shader;
    };
    const program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, vertex));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragment));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    return program;
  }

  buildMeshBuffers() {
    const positions = new Float32Array(this.faces.length * 3);
    const normals = new Float32Array(this.faces.length * 3);
    this.colors = new Float32Array(this.faces.length * 3);
    for (let face = 0; face < this.faces.length / 3; face++) {
      const ids = [this.faces[3 * face], this.faces[3 * face + 1], this.faces[3 * face + 2]];
      const points = ids.map(id => [this.vertices[3 * id], this.vertices[3 * id + 1], this.vertices[3 * id + 2]]);
      const edgeA = subtract(points[1], points[0]);
      const edgeB = subtract(points[2], points[0]);
      const normal = normalize(cross(edgeA, edgeB));
      for (let corner = 0; corner < 3; corner++) {
        positions.set(points[corner], 9 * face + 3 * corner);
        normals.set(normal, 9 * face + 3 * corner);
      }
    }
    this.meshPosition = this.buffer(positions);
    this.meshNormal = this.buffer(normals);
    this.meshColor = this.buffer(this.colors, this.gl.DYNAMIC_DRAW);
    this.meshVertexCount = this.faces.length;
  }

  buildPlaneBuffers() {
    this.planePositions = new Float32Array(18);
    this.planeNormals = new Float32Array(18);
    const colors = new Float32Array(18);
    for (let index = 0; index < 6; index++) colors.set([0.18, 0.92, 0.62], 3 * index);
    this.planePosition = this.buffer(this.planePositions, this.gl.DYNAMIC_DRAW);
    this.planeNormal = this.buffer(this.planeNormals, this.gl.DYNAMIC_DRAW);
    this.planeColor = this.buffer(colors);
  }

  buffer(data, usage = this.gl.STATIC_DRAW) {
    const buffer = this.gl.createBuffer();
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, buffer);
    this.gl.bufferData(this.gl.ARRAY_BUFFER, data, usage);
    return buffer;
  }

  setPlane(point, normal) {
    const positive = [0.93, 0.28, 0.24], negative = [0.20, 0.43, 0.92], crossing = [0.98, 0.67, 0.13];
    for (let face = 0; face < this.faces.length / 3; face++) {
      let min = Infinity, max = -Infinity;
      for (let corner = 0; corner < 3; corner++) {
        const id = this.faces[3 * face + corner];
        const vertex = [this.vertices[3 * id], this.vertices[3 * id + 1], this.vertices[3 * id + 2]];
        const distance = dot(subtract(vertex, point), normal);
        min = Math.min(min, distance); max = Math.max(max, distance);
      }
      const color = min >= 0 ? positive : (max <= 0 ? negative : crossing);
      for (let corner = 0; corner < 3; corner++) this.colors.set(color, 9 * face + 3 * corner);
    }
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.meshColor);
    this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, this.colors);

    let helper = [0, 0, 1];
    if (Math.abs(dot(helper, normal)) > 0.9) helper = [0, 1, 0];
    const first = normalize(cross(normal, helper));
    const second = cross(normal, first);
    const half = 0.42 * this.diagonal;
    const corners = [
      add(point, scale(add(first, second), -half)),
      add(point, scale(subtract(first, second), half)),
      add(point, scale(add(first, second), half)),
      add(point, scale(subtract(second, first), half))
    ];
    const order = [0, 1, 2, 0, 2, 3];
    order.forEach((corner, index) => {
      this.planePositions.set(corners[corner], 3 * index);
      this.planeNormals.set(normal, 3 * index);
    });
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.planePosition);
    this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, this.planePositions);
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.planeNormal);
    this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, this.planeNormals);
    this.render();
  }

  bindEvents() {
    this.onPointerDown = event => { this.drag = { x: event.clientX, y: event.clientY, shift: event.shiftKey }; this.canvas.setPointerCapture(event.pointerId); };
    this.onPointerMove = event => {
      if (!this.drag) return;
      const dx = event.clientX - this.drag.x, dy = event.clientY - this.drag.y;
      this.drag.x = event.clientX; this.drag.y = event.clientY;
      if (this.drag.shift) {
        const right = [Math.cos(this.yaw), 0, -Math.sin(this.yaw)];
        const up = [0, 1, 0];
        const factor = this.distance / Math.max(this.canvas.clientHeight, 1);
        this.target = add(this.target, add(scale(right, -dx * factor), scale(up, dy * factor)));
      } else {
        this.yaw -= dx * 0.008;
        this.pitch = Math.max(-1.48, Math.min(1.48, this.pitch - dy * 0.008));
      }
      this.render();
    };
    this.onPointerUp = () => { this.drag = null; };
    this.onWheel = event => { event.preventDefault(); this.distance *= Math.exp(event.deltaY * 0.001); this.distance = Math.max(0.15 * this.diagonal, Math.min(8 * this.diagonal, this.distance)); this.render(); };
    this.canvas.addEventListener("pointerdown", this.onPointerDown);
    this.canvas.addEventListener("pointermove", this.onPointerMove);
    this.canvas.addEventListener("pointerup", this.onPointerUp);
    this.canvas.addEventListener("pointercancel", this.onPointerUp);
    this.canvas.addEventListener("wheel", this.onWheel, { passive: false });
  }

  resetView() { this.yaw = -0.72; this.pitch = 0.42; this.distance = 1.65 * this.diagonal; this.target = [...this.center]; this.render(); }

  draw(position, normal, color, count, alpha) {
    const gl = this.gl;
    [[this.locations.position, position], [this.locations.normal, normal], [this.locations.color, color]].forEach(([location, buffer]) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.enableVertexAttribArray(location); gl.vertexAttribPointer(location, 3, gl.FLOAT, false, 0, 0);
    });
    gl.uniform1f(this.locations.alpha, alpha);
    gl.drawArrays(gl.TRIANGLES, 0, count);
  }

  render() {
    const gl = this.gl;
    const width = Math.max(1, Math.round(this.canvas.clientWidth * devicePixelRatio));
    const height = Math.max(1, Math.round(this.canvas.clientHeight * devicePixelRatio));
    if (this.canvas.width !== width || this.canvas.height !== height) { this.canvas.width = width; this.canvas.height = height; }
    gl.viewport(0, 0, width, height);
    gl.clearColor(0.043, 0.063, 0.082, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.useProgram(this.program);
    const direction = [Math.cos(this.pitch) * Math.sin(this.yaw), Math.sin(this.pitch), Math.cos(this.pitch) * Math.cos(this.yaw)];
    const eye = add(this.target, scale(direction, this.distance));
    const matrix = multiply4(perspective(Math.PI / 4, width / height, 0.001 * this.diagonal, 20 * this.diagonal), lookAt(eye, this.target, [0, 1, 0]));
    gl.uniformMatrix4fv(this.locations.matrix, false, matrix);
    gl.uniform3fv(this.locations.light, normalize([0.5, 0.8, 1]));
    this.draw(this.meshPosition, this.meshNormal, this.meshColor, this.meshVertexCount, 1);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.disable(gl.CULL_FACE);
    this.draw(this.planePosition, this.planeNormal, this.planeColor, 6, 0.16);
    gl.disable(gl.BLEND);
  }

  dispose() {
    this.resizeObserver.disconnect();
    this.canvas.removeEventListener("pointerdown", this.onPointerDown);
    this.canvas.removeEventListener("pointermove", this.onPointerMove);
    this.canvas.removeEventListener("pointerup", this.onPointerUp);
    this.canvas.removeEventListener("pointercancel", this.onPointerUp);
    this.canvas.removeEventListener("wheel", this.onWheel);
  }
}

const add = (a, b) => a.map((value, index) => value + b[index]);
const subtract = (a, b) => a.map((value, index) => value - b[index]);
const scale = (a, factor) => a.map(value => value * factor);
const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const normalize = a => { const length = Math.hypot(...a); return a.map(value => value / length); };

function perspective(fov, aspect, near, far) {
  const f = 1 / Math.tan(fov / 2), range = 1 / (near - far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(near+far)*range,-1, 0,0,2*near*far*range,0]);
}

function lookAt(eye, target, up) {
  const z = normalize(subtract(eye, target));
  const x = normalize(cross(up, z));
  const y = cross(z, x);
  return new Float32Array([x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0, -dot(x,eye),-dot(y,eye),-dot(z,eye),1]);
}

function multiply4(a, b) {
  const result = new Float32Array(16);
  for (let column = 0; column < 4; column++) for (let row = 0; row < 4; row++)
    result[column*4+row] = a[row]*b[column*4] + a[4+row]*b[column*4+1] + a[8+row]*b[column*4+2] + a[12+row]*b[column*4+3];
  return result;
}

elements["mesh-file"].addEventListener("change", event => loadFile(event.target.files[0]));
elements["load-example"].addEventListener("click", loadExample);
elements["drop-zone"].addEventListener("dragover", event => { event.preventDefault(); elements["drop-zone"].classList.add("is-dragging"); });
elements["drop-zone"].addEventListener("dragleave", () => elements["drop-zone"].classList.remove("is-dragging"));
elements["drop-zone"].addEventListener("drop", event => { event.preventDefault(); elements["drop-zone"].classList.remove("is-dragging"); loadFile(event.dataTransfer.files[0]); });
[elements.azimuth, elements.elevation, elements.offset].forEach(input => input.addEventListener("input", updatePlane));
elements["reset-plane"].addEventListener("click", () => { elements.azimuth.value = 0; elements.elevation.value = 0; elements.offset.value = 0; updatePlane(); });
elements["reset-view"].addEventListener("click", () => state.renderer && state.renderer.resetView());
elements["cut-button"].addEventListener("click", cutAndDownload);

api("/api/health").catch(error => setStatus(`ローカルサーバーへ接続できません: ${error.message}`, true));

