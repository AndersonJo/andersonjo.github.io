/*
 * can-i-run: VRAM / speed estimator.
 * Pure functions, no DOM. Loaded by the page and also runnable under node
 * (module.exports) so the numbers can be checked without a browser.
 *
 * Everything this file returns is a formula-based ESTIMATE, except the
 * weight sizes marked source === "file" (real file sizes read from Hugging Face).
 */
(function (root) {
  "use strict";

  var GIB = 1024 * 1024 * 1024;

  // ---- assumptions (all shown on the page in "how this is calculated") ----
  var ASSUME = {
    kvBytesPerValue: 2,            // KV cache stored as f16
    overheadFixedGiB: 0.8,         // runtime context (~0.5) + compute buffers (~0.3)
    overheadWeightFrac: 0.02,      // scratch that grows with model size
    overheadMaxGiB: 3.0,
    appleUsableSmall: 2 / 3,       // macOS default GPU share of unified memory, < 36 GB
    appleUsableLarge: 0.75,        // >= 36 GB
    fitComfort: 0.95,              // need <= 95% of usable -> "fits"
    // fraction of the theoretical bandwidth-bound speed that real runtimes reach
    eff: {
      nvidia: { lo: 0.5, hi: 0.85 },
      apple: { lo: 0.4, hi: 0.7 }
    },
    moeFactor: 0.5,                // MoE reaches a smaller share of the bound
    fixedMs: {                     // per-token cost that is not memory traffic
      nvidia: { lo: 1.5, hi: 3.0 },
      apple: { lo: 2.0, hi: 4.0 }
    }
  };

  var CTX_STEPS = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];

  function byId(list, id) {
    for (var i = 0; i < list.length; i++) {
      if (list[i].id === id) return list[i];
    }
    return null;
  }

  // Weight bytes for model+quant. Prefers the real file size, falls back to params * bpw / 8.
  function weightInfo(model, quant) {
    var b = null, repo = null;
    if (quant.rt === "gguf" && model.gguf && model.gguf.bytes[quant.id] != null) {
      b = model.gguf.bytes[quant.id]; repo = model.gguf.repo;
    } else if (quant.id === "BF16" && model.gguf && model.gguf.bytes.BF16 != null) {
      b = model.gguf.bytes.BF16; repo = model.gguf.repo;
    } else if (model.other_files && model.other_files[quant.id]) {
      b = model.other_files[quant.id].bytes; repo = model.other_files[quant.id].repo;
    }
    if (b != null) {
      var ud = !!(model.gguf && model.gguf.ud && model.gguf.ud.indexOf(quant.id) >= 0 && repo === model.gguf.repo);
      return { bytes: b, source: "file", repo: repo, ud: ud, bpw: b * 8 / model.params };
    }
    if (quant.file_only || quant.bpw == null) return null;
    return { bytes: model.params * quant.bpw / 8, source: "formula", repo: null, ud: false, bpw: quant.bpw };
  }

  function quantsFor(data, model) {
    var out = [];
    for (var i = 0; i < data.quants.length; i++) {
      if (weightInfo(model, data.quants[i])) out.push(data.quants[i]);
    }
    return out;
  }

  function ctxOptions(model, extra) {
    var out = [];
    for (var i = 0; i < CTX_STEPS.length; i++) {
      if (CTX_STEPS[i] <= model.max_ctx) out.push(CTX_STEPS[i]);
    }
    if (out.indexOf(model.max_ctx) < 0) out.push(model.max_ctx);
    if (extra && extra > 0 && extra <= model.max_ctx && out.indexOf(extra) < 0) out.push(extra);
    out.sort(function (a, b) { return a - b; });
    return out;
  }

  // bytes of KV cache per cached token, per attention group
  function kvBytes(model, ctx) {
    var total = 0;
    for (var i = 0; i < model.kv.length; i++) {
      var g = model.kv[i];
      var tokens = g.window ? Math.min(ctx, g.window) : ctx;
      total += g.layers * 2 * g.kv_heads * g.head_dim * ASSUME.kvBytesPerValue * tokens;
    }
    return total;
  }

  function usableGiB(gpu) {
    if (gpu.kind === "apple") {
      return gpu.vram * (gpu.vram >= 36 ? ASSUME.appleUsableLarge : ASSUME.appleUsableSmall);
    }
    return gpu.vram;
  }

  // The part of the weights that can stay in system RAM (Qwen4 n-gram embedding table).
  function tableBytes(model, quant, w) {
    var t = model.ram_table;
    if (!t) return 0;
    if (w.source === "file" && t.bytes && t.bytes[quant.id] != null) return t.bytes[quant.id];
    return w.bytes * (t.params / model.params);
  }

  /*
   * sel: { gpu: <gpu object>, model, quant, ctx, tableInRam }
   * gpu may be a synthetic { id:"custom", kind:"custom", vram: N, bw: null }.
   */
  function estimate(sel) {
    var model = sel.model, quant = sel.quant, gpu = sel.gpu;
    var w = weightInfo(model, quant);
    if (!w) return null;
    var ctx = Math.max(1, Math.min(sel.ctx, model.max_ctx));

    var table = tableBytes(model, quant, w);
    var tableInRam = table > 0 && sel.tableInRam !== false;
    var gpuWeights = tableInRam ? w.bytes - table : w.bytes;
    var kv = kvBytes(model, ctx);
    var overhead = Math.min(ASSUME.overheadMaxGiB * GIB,
      ASSUME.overheadFixedGiB * GIB + ASSUME.overheadWeightFrac * gpuWeights);
    var need = gpuWeights + kv + overhead;
    var usable = usableGiB(gpu) * GIB;
    var ratio = need / usable;
    var status = ratio <= ASSUME.fitComfort ? "ok" : (ratio <= 1 ? "tight" : "no");

    var r = {
      status: status, ratio: ratio, ctx: ctx,
      weights: gpuWeights, kv: kv, overhead: overhead, need: need,
      usable: usable, total: gpu.vram * GIB, free: usable - need,
      weightSource: w.source, weightRepo: w.repo, weightUd: w.ud, bpw: w.bpw,
      fileBytes: w.bytes,
      table: table, tableInRam: tableInRam,
      speed: null
    };

    // ---- speed: only when everything is on the GPU and we know the bandwidth ----
    if (status !== "no" && gpu.bw) {
      var kind = gpu.kind === "apple" ? "apple" : "nvidia";
      var eff = ASSUME.eff[kind], fx = ASSUME.fixedMs[kind];
      var moe = !!model.active_params;
      var onGpuParams = model.params - (model.ram_table ? model.ram_table.params : 0);
      var weightsNoTable = w.bytes - table;
      var perToken = moe ? weightsNoTable * (model.active_params / onGpuParams) : weightsNoTable;
      var f = moe ? ASSUME.moeFactor : 1;
      var bw = gpu.bw * 1e9; // bytes per second
      // fast end: empty context, best efficiency. slow end: full context, worst efficiency.
      var tFast = perToken / (bw * eff.hi * f) + fx.lo / 1000;
      var tSlow = (perToken + kv) / (bw * eff.lo * f) + fx.hi / 1000;
      r.speed = {
        lo: 1 / tSlow, hi: 1 / tFast,
        perTokenBytes: perToken, moe: moe,
        bound: bw / perToken
      };
    }
    return r;
  }

  // Every quant at the chosen ctx, every ctx at the chosen quant, and GPUs that would fit.
  function alternatives(data, sel) {
    var all = quantsFor(data, sel.model), quants = [], qs = [], cs = [], i, j, e;
    // MLX only runs on Apple Silicon: do not suggest it for an NVIDIA card
    for (i = 0; i < all.length; i++) {
      if (all[i].rt === "mlx" && sel.gpu.kind === "nvidia" && all[i].id !== sel.quant.id) continue;
      quants.push(all[i]);
    }
    for (i = 0; i < quants.length; i++) {
      e = estimate({ gpu: sel.gpu, model: sel.model, quant: quants[i], ctx: sel.ctx, tableInRam: sel.tableInRam });
      qs.push({ quant: quants[i], need: e.need, status: e.status, fileBytes: e.fileBytes });
    }
    var ctxs = ctxOptions(sel.model, sel.ctx);
    for (i = 0; i < ctxs.length; i++) {
      e = estimate({ gpu: sel.gpu, model: sel.model, quant: sel.quant, ctx: ctxs[i], tableInRam: sel.tableInRam });
      cs.push({ ctx: ctxs[i], need: e.need, status: e.status });
    }
    // best quant that fits = the largest file that still fits
    var bestQ = null;
    for (i = 0; i < qs.length; i++) {
      if (qs[i].status !== "no" && (!bestQ || qs[i].fileBytes > bestQ.fileBytes)) bestQ = qs[i];
    }
    var bestC = null;
    for (i = 0; i < cs.length; i++) {
      if (cs[i].status !== "no") bestC = cs[i];
    }
    // nothing fits by changing only one of the two: look for the best quant + ctx pair
    var combo = null;
    if (!bestQ && !bestC) {
      var order = qs.slice().sort(function (a, b) { return b.fileBytes - a.fileBytes; });
      for (i = 0; i < order.length && !combo; i++) {
        for (j = ctxs.length - 1; j >= 0; j--) {
          if (ctxs[j] > sel.ctx) continue;
          e = estimate({ gpu: sel.gpu, model: sel.model, quant: order[i].quant, ctx: ctxs[j], tableInRam: sel.tableInRam });
          if (e.status !== "no") { combo = { quant: order[i].quant, ctx: ctxs[j], need: e.need }; break; }
        }
      }
    }
    // smallest GPUs (per kind) that fit the chosen quant+ctx
    var fits = [];
    for (i = 0; i < data.gpus.length; i++) {
      e = estimate({ gpu: data.gpus[i], model: sel.model, quant: sel.quant, ctx: sel.ctx, tableInRam: sel.tableInRam });
      if (e.status !== "no") fits.push({ gpu: data.gpus[i], need: e.need });
    }
    fits.sort(function (a, b) { return a.gpu.vram - b.gpu.vram || b.gpu.bw - a.gpu.bw; });
    var nv = [], ap = [];
    for (i = 0; i < fits.length; i++) {
      var list = fits[i].gpu.kind === "apple" ? ap : nv;
      if (list.length < 3) list.push(fits[i].gpu);
    }
    return { quants: qs, ctxs: cs, bestQuant: bestQ, bestCtx: bestC, combo: combo, gpusNvidia: nv, gpusApple: ap };
  }

  var api = {
    GIB: GIB, ASSUME: ASSUME, CTX_STEPS: CTX_STEPS,
    byId: byId, weightInfo: weightInfo, quantsFor: quantsFor, ctxOptions: ctxOptions,
    kvBytes: kvBytes, usableGiB: usableGiB, estimate: estimate, alternatives: alternatives
  };

  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.CanIRun = api;
})(typeof window !== "undefined" ? window : this);
