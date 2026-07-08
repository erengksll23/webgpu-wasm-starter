// WebGPU + WASM Compute Demo
// Initializes WebGPU, loads WASM module, runs compute shader

interface WasmModule {
  memory: WebAssembly.Memory;
  prefix_sum: (inputPtr: number, outputPtr: number, n: number) => void;
}

async function initWebGPU(): Promise<GPUDevice | null> {
  if (!navigator.gpu) {
    throw new Error('WebGPU not supported in this browser');
  }
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });
  if (!adapter) throw new Error('No WebGPU adapter found');
  const device = await adapter.requestDevice({
    requiredFeatures: ['timestamp-query'],
    requiredLimits: {
      maxComputeWorkgroupsPerDimension: 65535,
      maxComputeInvocationsPerWorkgroup: 256,
    },
  });
  return device;
}

async function loadWasm(): Promise<WasmModule | null> {
  try {
    const response = await fetch('/wasm/webgpu_wasm_bg.wasm');
    if (!response.ok) throw new Error('WASM not found');
    const bytes = await response.arrayBuffer();
    const module = await WebAssembly.instantiate(bytes, {
      env: { memory: new WebAssembly.Memory({ initial: 256 }) },
    });
    return module.instance.exports as unknown as WasmModule;
  } catch {
    console.warn('WASM module not loaded - run `npm run wasm:build` first');
    return null;
  }
}

async function runComputeShader(device: GPUDevice, canvas: HTMLCanvasElement) {
  const context = canvas.getContext('webgpu');
  if (!context) throw new Error('Canvas WebGPU context not available');

  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'premultiplied' });

  // Compute shader: parallel prefix sum (scan)
  const wgsl = `
    @group(0) @binding(0) var<storage, read> input: array<u32>;
    @group(0) @binding(1) var<storage, read_write> output: array<u32>;
    @group(0) @binding(2) var<uniform> params: Params;

    struct Params { n: u32; }

    @compute @workgroup_size(64)
    fn main(@builtin(global_invocation_id) id: vec3<u32>) {
      let i = id.x;
      if (i >= params.n) return;
      // Simple exclusive scan (placeholder - real impl uses Blelloch/Hillis-Steele)
      var sum = 0u;
      for (var j = 0u; j <= i; j++) {
        sum += input[j];
      }
      output[i] = sum;
    }
  `;

  const module = device.createShaderModule({ code: wgsl });
  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint: 'main' },
  });

  const n = 256;
  const inputBuffer = device.createBuffer({
    size: n * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    mappedAtCreation: true,
  });
  new Uint32Array(inputBuffer.getMappedRange()).set(new Array(n).fill(0).map((_, i) => i + 1));
  inputBuffer.unmap();

  const outputBuffer = device.createBuffer({
    size: n * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });

  const paramsBuffer = device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    mappedAtCreation: true,
  });
  new Uint32Array(paramsBuffer.getMappedRange())[0] = n;
  paramsBuffer.unmap();

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: inputBuffer } },
      { binding: 1, resource: { buffer: outputBuffer } },
      { binding: 2, resource: { buffer: paramsBuffer } },
    ],
  });

  const commandEncoder = device.createCommandEncoder();
  const passEncoder = commandEncoder.beginComputePass();
  passEncoder.setPipeline(pipeline);
  passEncoder.setBindGroup(0, bindGroup);
  passEncoder.dispatchWorkgroups(Math.ceil(n / 64));
  passEncoder.end();

  const readbackBuffer = device.createBuffer({
    size: n * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  commandEncoder.copyBufferToBuffer(outputBuffer, 0, readbackBuffer, 0, n * 4);
  device.queue.submit([commandEncoder.finish()]);

  await readbackBuffer.mapAsync(GPUMapMode.READ);
  const result = new Uint32Array(readbackBuffer.getMappedRange());
  readbackBuffer.unmap();

  // Visualize result on canvas
  const renderWgsl = `
    @group(0) @binding(0) var<storage, read> data: array<u32>;
    @vertex fn vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
      let i = idx % ${n}u;
      let x = f32(i % 16u) / 16.0 * 2.0 - 1.0;
      let y = f32(i / 16u) / 16.0 * 2.0 - 1.0;
      let val = f32(data[i]) / 256.0;
      return vec4<f32>(x, y, 0.0, 1.0);
    }
    @fragment fn fs() -> @location(0) vec4<f32> {
      return vec4<f32>(0.2, 0.8, 0.4, 1.0);
    }
  `;

  const renderModule = device.createShaderModule({ code: renderWgsl });
  const renderPipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: renderModule, entryPoint: 'vs' },
    fragment: { module: renderModule, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'point-list' },
  });

  const renderBindGroup = device.createBindGroup({
    layout: renderPipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: outputBuffer } }],
  });

  function frame() {
    const texture = context.getCurrentTexture();
    const encoder = device.createCommandEncoder();
    const renderPass = encoder.beginRenderPass({
      colorAttachments: [{
        view: texture.createView(),
        clearValue: { r: 0.05, g: 0.05, b: 0.1, a: 1.0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    renderPass.setPipeline(renderPipeline);
    renderPass.setBindGroup(0, renderBindGroup);
    renderPass.draw(n);
    renderPass.end();
    device.queue.submit([encoder.finish()]);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

async function main() {
  const canvas = document.getElementById('canvas') as HTMLCanvasElement;
  const status = document.getElementById('status') as HTMLDivElement;

  try {
    status.textContent = 'Loading WebGPU...';
    status.className = 'status loading';

    const device = await initWebGPU();
    status.textContent = 'WebGPU ready. Loading WASM...';
    
    const wasm = await loadWasm();
    if (wasm) {
      status.textContent = 'WASM loaded. Running compute shader...';
      status.className = 'status success';
    } else {
      status.textContent = 'WASM not built. Running WebGPU only...';
      status.className = 'status success';
    }

    await runComputeShader(device, canvas);
  } catch (e) {
    status.textContent = `Error: ${(e as Error).message}`;
    status.className = 'status error';
    console.error(e);
  }
}

main();