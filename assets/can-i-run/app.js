/* can-i-run page UI. Needs calc.js (window.CanIRun) and window.CIR_CONFIG = { dataUrl, posts }. */
(function () {
  "use strict";

  var C = window.CanIRun;
  var CFG = window.CIR_CONFIG || {};
  var POSTS = CFG.posts || {};
  var DATA = null;
  var DEFAULTS = { gpu: "rtx-4090", model: "gemma-4-26b-a4b", q: "Q4_K_M", ctx: 32768, vram: 24 };
  var state = { gpu: DEFAULTS.gpu, vram: DEFAULTS.vram, model: DEFAULTS.model, q: DEFAULTS.q, ctx: DEFAULTS.ctx, ram: true };

  function $(id) { return document.getElementById(id); }

  function esc(s) {
    return String(s).split("&").join("&amp;").split("<").join("&lt;").split(">").join("&gt;").split('"').join("&quot;");
  }

  function gb(bytes) {
    var v = bytes / C.GIB;
    if (v >= 100) return v.toFixed(0);
    if (v >= 1) return v.toFixed(1);
    return v.toFixed(2);
  }

  function num(n) { return Number(n).toLocaleString("en-US"); }

  function params(n) {
    if (n >= 1e9) return (n / 1e9).toFixed(1) + "B";
    return (n / 1e6).toFixed(0) + "M";
  }

  function speedNum(v) {
    if (v >= 20) return String(Math.round(v));
    return v.toFixed(1);
  }

  // ---------- URL state ----------
  function readUrl() {
    var p = new URLSearchParams(window.location.search);
    if (p.get("gpu")) state.gpu = p.get("gpu");
    if (p.get("vram")) { var v = parseFloat(p.get("vram")); if (v > 0 && v <= 2048) state.vram = v; }
    if (p.get("model")) state.model = p.get("model");
    if (p.get("q")) state.q = p.get("q");
    if (p.get("ctx")) { var c = parseInt(p.get("ctx"), 10); if (c > 0) state.ctx = c; }
    if (p.get("ram") === "0") state.ram = false;
  }

  function writeUrl() {
    var p = new URLSearchParams();
    p.set("gpu", state.gpu);
    if (state.gpu === "custom") p.set("vram", String(state.vram));
    p.set("model", state.model);
    p.set("q", state.q);
    p.set("ctx", String(state.ctx));
    if (!state.ram && currentModel().ram_table) p.set("ram", "0");
    var url = window.location.pathname + "?" + p.toString();
    try { window.history.replaceState(null, "", url); } catch (e) { /* file:// etc. */ }
    return window.location.origin + url;
  }

  // ---------- selection helpers ----------
  function currentModel() { return C.byId(DATA.models, state.model) || C.byId(DATA.models, DEFAULTS.model); }

  function currentGpu() {
    if (state.gpu === "custom") return { id: "custom", name: "직접 입력 " + state.vram + "GB", kind: "custom", vram: state.vram, bw: null };
    return C.byId(DATA.gpus, state.gpu) || C.byId(DATA.gpus, DEFAULTS.gpu);
  }

  // make the state valid for the chosen model (quant exists, ctx within range)
  function normalize() {
    if (state.gpu !== "custom" && !C.byId(DATA.gpus, state.gpu)) state.gpu = DEFAULTS.gpu;
    if (!C.byId(DATA.models, state.model)) state.model = DEFAULTS.model;
    var m = currentModel(), qs = C.quantsFor(DATA, m), ok = false, i;
    for (i = 0; i < qs.length; i++) if (qs[i].id === state.q) ok = true;
    if (!ok) state.q = "Q4_K_M";
    if (state.ctx > m.max_ctx) state.ctx = m.max_ctx;
    if (state.ctx < 256) state.ctx = 256;
  }

  // ---------- form ----------
  function fillGroups(select, items, groupOf, labelOf, tail) {
    var html = "", last = null, i;
    for (i = 0; i < items.length; i++) {
      var g = groupOf(items[i]);
      if (g !== last) {
        if (last !== null) html += "</optgroup>";
        html += '<optgroup label="' + esc(g) + '">';
        last = g;
      }
      html += '<option value="' + esc(items[i].id) + '">' + esc(labelOf(items[i])) + "</option>";
    }
    if (last !== null) html += "</optgroup>";
    select.innerHTML = html + (tail || "");
  }

  function buildStatic() {
    fillGroups($("cir-gpu"), DATA.gpus, function (g) { return g.group; }, function (g) { return g.name; },
      '<optgroup label="기타"><option value="custom">직접 입력 (VRAM만)</option></optgroup>');
    fillGroups($("cir-model"), DATA.models, function (m) { return m.family; }, function (m) {
      return m.name + (m.active_params ? " · MoE" : "");
    });
  }

  function syncForm() {
    var m = currentModel(), i, html = "";
    $("cir-gpu").value = state.gpu;
    $("cir-model").value = state.model;
    $("cir-vram").value = state.vram;
    $("cir-vram-field").hidden = state.gpu !== "custom";

    var qs = C.quantsFor(DATA, m);
    for (i = 0; i < qs.length; i++) {
      html += '<option value="' + esc(qs[i].id) + '">' + esc(qs[i].label) + "</option>";
    }
    $("cir-quant").innerHTML = html;
    $("cir-quant").value = state.q;

    var cs = C.ctxOptions(m, state.ctx);
    html = "";
    for (i = 0; i < cs.length; i++) {
      html += '<option value="' + cs[i] + '">' + num(cs[i]) + (cs[i] === m.max_ctx ? " (모델 최대)" : "") + "</option>";
    }
    $("cir-ctx").innerHTML = html;
    $("cir-ctx").value = String(state.ctx);

    var t = m.ram_table;
    $("cir-ram-field").hidden = !t;
    if (t) {
      $("cir-ram").checked = state.ram;
      $("cir-ram-label").textContent = t.label + " (" + params(t.params) + ")은 시스템 RAM에 둔다";
    }
  }

  // ---------- result ----------
  var STATUS = {
    ok: { cls: "ok", icon: "✓", text: "들어간다" },
    tight: { cls: "tight", icon: "!", text: "빠듯하게 들어간다" },
    no: { cls: "no", icon: "✕", text: "안 들어간다" }
  };

  function postLink(key) {
    var p = POSTS[key];
    if (!p) return "";
    return '<a href="' + esc(p.url) + '">' + esc(p.title) + "</a>";
  }

  function segment(cls, name, bytes, scale) {
    var pct = bytes / scale * 100;
    var label = pct >= 9 ? gb(bytes) + " GB" : "";
    return '<div class="cir-seg cir-seg-' + cls + '" style="flex:' + pct.toFixed(3) + ' 0 0" tabindex="0" title="' +
      esc(name + " " + gb(bytes) + " GB") + '">' + (label ? "<span>" + label + "</span>" : "") + "</div>";
  }

  function renderBar(r) {
    var scale = Math.max(r.need, r.usable);
    var freeBytes = Math.max(0, r.usable - r.need);
    var capPct = r.usable / scale * 100;
    var html = '<div class="cir-bar-wrap" role="img" aria-label="' +
      esc("필요 " + gb(r.need) + " GB 중 weights " + gb(r.weights) + ", KV cache " + gb(r.kv) + ", overhead " + gb(r.overhead) +
        ". 사용 가능 " + gb(r.usable) + " GB") + '">';
    html += '<div class="cir-bar">';
    html += segment("w", "Weights", r.weights, scale);
    html += segment("kv", "KV cache", r.kv, scale);
    html += segment("oh", "Overhead", r.overhead, scale);
    if (freeBytes > 0) {
      html += '<div class="cir-seg cir-seg-free" style="flex:' + (freeBytes / scale * 100).toFixed(3) + ' 0 0" title="' +
        esc("남는 공간 " + gb(freeBytes) + " GB") + '"></div>';
    }
    html += "</div>";
    if (r.need > r.usable) {
      html += '<div class="cir-cap" style="left:' + capPct.toFixed(2) + '%"><i></i><b>사용 가능 ' + gb(r.usable) + " GB</b></div>";
    }
    html += "</div>";
    return html;
  }

  function legendRow(cls, name, bytes, need, note) {
    return "<tr><td><i class=\"cir-dot cir-seg-" + cls + "\"></i>" + name + "</td><td class=\"cir-n\">" + gb(bytes) +
      " GB</td><td class=\"cir-n cir-muted\">" + (need ? Math.round(bytes / need * 100) + "%" : "") + "</td><td class=\"cir-note\">" + note + "</td></tr>";
  }

  function chip(label, sub, status, active, attr) {
    var s = STATUS[status];
    return '<button type="button" class="cir-chip cir-chip-' + s.cls + (active ? " is-active" : "") + '" ' + attr +
      ' title="' + esc(s.text) + '"><span class="cir-chip-icon" aria-hidden="true">' + s.icon + "</span><span>" + esc(label) +
      '</span><small>' + esc(sub) + "</small></button>";
  }

  function render() {
    normalize();
    syncForm();
    var gpu = currentGpu(), model = currentModel(), quant = C.byId(DATA.quants, state.q);
    var sel = { gpu: gpu, model: model, quant: quant, ctx: state.ctx, tableInRam: state.ram };
    var r = C.estimate(sel), alt = C.alternatives(DATA, sel), st = STATUS[r.status], html = "", i;
    var shareUrl = writeUrl();

    // --- verdict
    html += '<div class="cir-verdict cir-verdict-' + st.cls + '">';
    html += '<span class="cir-badge"><span aria-hidden="true">' + st.icon + "</span> " + st.text + "</span>";
    html += '<div class="cir-headline"><strong>' + gb(r.need) + " GB</strong> 필요 <span class=\"cir-muted\">/</span> <strong>" +
      gb(r.usable) + " GB</strong> 사용 가능 <span class=\"cir-tag\">추정</span></div>";
    html += '<p class="cir-sub">' + esc(gpu.name) + " · " + esc(model.name) + " · " + esc(quant.label) + " · ctx " + num(r.ctx);
    if (gpu.kind === "apple") {
      html += "<br>unified memory " + gpu.vram + "GB 중 GPU가 기본으로 쓸 수 있는 몫을 " + gb(r.usable) + " GB로 잡았다.";
    }
    if (r.status === "no") {
      html += "<br>" + gb(r.need - r.usable) + " GB 모자란다.";
    } else {
      html += "<br>" + gb(r.free) + " GB 남는다.";
    }
    html += "</p></div>";

    // --- bar + legend
    html += renderBar(r);
    var wNote = r.weightSource === "file"
      ? "HF 파일 크기 (" + esc(r.weightRepo) + (r.weightUd ? ", UD 버전" : "") + ", " + (r.fileBytes / 1e9).toFixed(2) + " GB = " + gb(r.fileBytes) + " GiB)"
      : "<span class=\"cir-tag\">추정</span> 파라미터 " + params(model.params) + " × " + r.bpw + " bit ÷ 8";
    if (r.tableInRam) wNote += " 에서 " + esc(model.ram_table.label) + " " + gb(r.table) + " GB를 뺀 값";
    html += '<table class="cir-legend"><tbody>';
    html += legendRow("w", "Weights", r.weights, r.need, wNote);
    html += legendRow("kv", "KV cache", r.kv, r.need, "<span class=\"cir-tag\">추정</span> ctx " + num(r.ctx) + " 을 다 채웠을 때, f16");
    html += legendRow("oh", "Overhead", r.overhead, r.need, "<span class=\"cir-tag\">추정</span> runtime·compute buffer");
    html += "</tbody></table>";
    if (r.tableInRam) {
      html += '<p class="cir-aside">시스템 RAM에 따로 ' + gb(r.table) + " GB가 더 필요하다 (" + esc(model.ram_table.label) + "). " +
        esc(model.ram_table.why) + " runtime이 이 테이블을 GPU에 올린다면 위 체크를 풀고 다시 보면 된다.</p>";
    }

    // --- speed
    html += '<div class="cir-speed">';
    html += '<div class="cir-speed-k">예상 속도 <span class="cir-tag">추정</span></div>';
    if (r.speed) {
      html += '<div class="cir-speed-v">' + speedNum(r.speed.lo) + " – " + speedNum(r.speed.hi) + " <small>tokens/sec</small></div>";
      html += '<p class="cir-sub">한 번에 한 요청, 전부 GPU에 올렸을 때. token 하나에 읽는 weights ' + gb(r.speed.perTokenBytes) + " GB" +
        (r.speed.moe ? " (MoE라서 active " + params(model.active_params) + " 몫만)" : "") + ", memory bandwidth " + num(gpu.bw) +
        " GB/s. 이 블로그에서 잰 값이 아니라 아래 공식으로 낸 범위다.</p>";
    } else if (r.status === "no") {
      html += '<div class="cir-speed-v cir-speed-na">계산하지 않음</div>';
      html += '<p class="cir-sub">VRAM에 다 안 들어가면 일부 layer가 CPU로 넘어가서 속도가 크게 떨어진다. 그 구간은 이 공식으로 맞출 수 없어서 숫자를 내지 않는다.</p>';
    } else {
      html += '<div class="cir-speed-v cir-speed-na">계산하지 않음</div>';
      html += '<p class="cir-sub">직접 입력한 VRAM은 memory bandwidth를 알 수 없어서 속도는 내지 않는다. 목록에서 GPU를 고르면 나온다.</p>';
    }
    html += "</div>";

    // --- alternatives
    html += '<div class="cir-alt"><h3>이 GPU에서 다른 선택</h3>';
    var lines = [];
    if (r.status === "no") {
      if (alt.bestQuant) lines.push("ctx " + num(r.ctx) + " 을 유지하려면 <b>" + esc(alt.bestQuant.quant.label) + "</b> 까지 들어간다 (" + gb(alt.bestQuant.need) + " GB).");
      if (alt.bestCtx) lines.push(esc(quant.label) + " 을 유지하려면 ctx <b>" + num(alt.bestCtx.ctx) + "</b> 까지 들어간다 (" + gb(alt.bestCtx.need) + " GB).");
      if (alt.combo) lines.push("둘 다 낮추면 <b>" + esc(alt.combo.quant.label) + " + ctx " + num(alt.combo.ctx) + "</b> 가 들어간다 (" + gb(alt.combo.need) + " GB).");
      if (!alt.bestQuant && !alt.bestCtx && !alt.combo) {
        lines.push("이 모델은 quant와 ctx를 가장 낮춰도 이 GPU의 VRAM만으로는 다 올라가지 않는다.");
      }
    } else {
      if (alt.bestQuant && alt.bestQuant.quant.id !== quant.id && alt.bestQuant.fileBytes > r.fileBytes) {
        lines.push("같은 ctx에서 <b>" + esc(alt.bestQuant.quant.label) + "</b> 까지 올릴 수 있다 (" + gb(alt.bestQuant.need) + " GB).");
      }
      if (alt.bestCtx && alt.bestCtx.ctx > r.ctx) {
        lines.push("같은 quant에서 ctx <b>" + num(alt.bestCtx.ctx) + "</b> 까지 늘릴 수 있다 (" + gb(alt.bestCtx.need) + " GB).");
      }
      if (!lines.length) lines.push("이 조합이 이 GPU에서 고를 수 있는 가장 큰 설정이다.");
    }
    html += "<ul class=\"cir-lines\">";
    for (i = 0; i < lines.length; i++) html += "<li>" + lines[i] + "</li>";
    html += "</ul>";

    html += '<div class="cir-chip-k">Quantization별 (ctx ' + num(r.ctx) + ")</div><div class=\"cir-chips\">";
    for (i = 0; i < alt.quants.length; i++) {
      var a = alt.quants[i];
      html += chip(a.quant.id, gb(a.need) + " GB", a.status, a.quant.id === quant.id, 'data-q="' + esc(a.quant.id) + '"');
    }
    html += "</div>";
    html += '<div class="cir-chip-k">Context length별 (' + esc(quant.id) + ")</div><div class=\"cir-chips\">";
    for (i = 0; i < alt.ctxs.length; i++) {
      var b = alt.ctxs[i];
      html += chip(num(b.ctx), gb(b.need) + " GB", b.status, b.ctx === r.ctx, 'data-ctx="' + b.ctx + '"');
    }
    html += "</div>";

    if (r.status === "no") {
      var names = [], k;
      for (k = 0; k < alt.gpusNvidia.length; k++) names.push(alt.gpusNvidia[k]);
      for (k = 0; k < alt.gpusApple.length; k++) names.push(alt.gpusApple[k]);
      if (names.length) {
        html += '<div class="cir-chip-k">이 설정 그대로 들어가는 가장 작은 GPU</div><div class="cir-chips">';
        for (k = 0; k < names.length; k++) {
          html += '<button type="button" class="cir-chip cir-chip-plain" data-gpu="' + esc(names[k].id) + '"><span>' + esc(names[k].name) + "</span></button>";
        }
        html += "</div>";
      } else {
        html += '<p class="cir-sub">목록에 있는 GPU 한 장으로는 이 설정이 들어가지 않는다.</p>';
      }
    }
    html += "</div>";

    // --- blog facts for this model
    var facts = [];
    for (i = 0; i < DATA.facts.length; i++) if (DATA.facts[i].model === model.id) facts.push(DATA.facts[i]);
    if (facts.length) {
      html += '<div class="cir-facts"><h3>이 블로그에 적힌 기록</h3><ul>';
      for (i = 0; i < facts.length; i++) {
        var f = facts[i], g = f.gpu ? C.byId(DATA.gpus, f.gpu) : null;
        var same = (!f.gpu || f.gpu === gpu.id) && (!f.quant || f.quant === quant.id);
        var cond = [];
        if (g) cond.push(g.name);
        if (f.quant) cond.push(f.quant);
        if (f.ctx) cond.push("ctx " + num(f.ctx));
        html += "<li><span class=\"cir-tag " + (f.kind === "measured" ? "cir-tag-measured\">블로그 측정" : "cir-tag-config\">블로그 설정") + "</span> ";
        if (cond.length) html += "<b>" + esc(cond.join(" · ")) + "</b> — ";
        html += esc(f.text) + " <span class=\"cir-src\">출처: " + postLink(f.post) + "</span>";
        if (f.gpu && f.quant && !same) {
          html += ' <button type="button" class="cir-linkbtn" data-factidx="' + DATA.facts.indexOf(f) + '">이 조건으로 보기</button>';
        }
        html += "</li>";
      }
      html += "</ul></div>";
    }

    // --- model card
    html += '<div class="cir-model"><h3>' + esc(model.name) + " 사양</h3><dl>";
    html += "<dt>Parameters</dt><dd>" + params(model.params) + (model.active_params ? " (token당 active " + params(model.active_params) + ")" : "") + "</dd>";
    html += "<dt>Layers / hidden</dt><dd>" + model.layers + " / " + num(model.hidden) + "</dd>";
    var kvTxt = [];
    for (i = 0; i < model.kv.length; i++) {
      var kg = model.kv[i];
      kvTxt.push(kg.layers + " layers × " + kg.kv_heads + " KV heads × " + kg.head_dim + (kg.window ? " (window " + num(kg.window) + ")" : ""));
    }
    if (model.linear_layers) kvTxt.push(model.linear_layers + " linear-attention layers (KV 없음)");
    html += "<dt>Attention</dt><dd>" + model.heads + " heads · " + kvTxt.join(" + ") + "</dd>";
    html += "<dt>KV cache</dt><dd>" + (C.kvBytes(model, 1) / 1024).toFixed(1) + " KiB / token (window 안에서)</dd>";
    html += "<dt>최대 ctx</dt><dd>" + num(model.max_ctx) + "</dd>";
    html += '<dt>출처</dt><dd><a href="https://huggingface.co/' + esc(model.hf) + '" rel="noopener" target="_blank">' + esc(model.hf) + "</a> config.json</dd>";
    html += "</dl>";
    if (model.note) html += '<p class="cir-sub">' + esc(model.note) + "</p>";
    if (model.posts && model.posts.length) {
      var pl = [];
      for (i = 0; i < model.posts.length; i++) { var l = postLink(model.posts[i]); if (l) pl.push(l); }
      if (pl.length) html += '<p class="cir-sub">이 모델이 나오는 글: ' + pl.join(" · ") + "</p>";
    }
    html += "</div>";

    $("cir-result").innerHTML = html;
    $("cir-share-url").value = shareUrl;
  }

  // ---------- events ----------
  function bind() {
    $("cir-gpu").addEventListener("change", function () { state.gpu = this.value; render(); });
    $("cir-vram").addEventListener("input", function () {
      var v = parseFloat(this.value);
      if (v > 0 && v <= 2048) { state.vram = v; render(); }
    });
    $("cir-model").addEventListener("change", function () { state.model = this.value; render(); });
    $("cir-quant").addEventListener("change", function () { state.q = this.value; render(); });
    $("cir-ctx").addEventListener("change", function () { state.ctx = parseInt(this.value, 10); render(); });
    $("cir-ram").addEventListener("change", function () { state.ram = this.checked; render(); });

    $("cir-result").addEventListener("click", function (ev) {
      var t = ev.target;
      while (t && t !== this && !(t.dataset && (t.dataset.q || t.dataset.ctx || t.dataset.gpu || t.dataset.factidx))) t = t.parentNode;
      if (!t || t === this) return;
      if (t.dataset.q) state.q = t.dataset.q;
      if (t.dataset.ctx) state.ctx = parseInt(t.dataset.ctx, 10);
      if (t.dataset.gpu) state.gpu = t.dataset.gpu;
      if (t.dataset.factidx) {
        var f = DATA.facts[parseInt(t.dataset.factidx, 10)];
        if (f.gpu) state.gpu = f.gpu;
        if (f.quant) state.q = f.quant;
        if (f.ctx) state.ctx = f.ctx;
      }
      render();
    });

    $("cir-copy").addEventListener("click", function () {
      var btn = this, url = $("cir-share-url").value;
      function done() {
        btn.textContent = "복사됨";
        window.setTimeout(function () { btn.textContent = "링크 복사"; }, 1500);
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(url).then(done, function () { $("cir-share-url").select(); });
      } else {
        $("cir-share-url").select();
        try { document.execCommand("copy"); done(); } catch (e) { /* user can copy by hand */ }
      }
    });
  }

  function renderPosts() {
    var order = ["qwen4-lora", "rtx6000", "llamacpp", "mlx", "vllm-k3s", "ollama", "unsloth-viz", "lora"], html = "", i;
    for (i = 0; i < order.length; i++) {
      var p = POSTS[order[i]];
      if (p) html += '<li><a href="' + esc(p.url) + '">' + esc(p.title) + '</a> <span class="cir-muted">' + esc(p.date) + "</span></li>";
    }
    $("cir-posts").innerHTML = html;
  }

  function start(data) {
    DATA = data;
    readUrl();
    buildStatic();
    bind();
    renderPosts();
    $("cir-counts").textContent = "GPU " + DATA.gpus.length + "종 · 모델 " + DATA.models.length + "종 · 데이터 기준일 " + DATA.updated;
    render();
  }

  function fail(msg) {
    $("cir-result").innerHTML = '<p class="cir-error">데이터를 불러오지 못했다: ' + esc(msg) + "</p>";
  }

  if (!C) { fail("calc.js"); return; }
  fetch(CFG.dataUrl).then(function (res) {
    if (!res.ok) throw new Error("HTTP " + res.status);
    return res.json();
  }).then(start).catch(function (e) { fail(e.message); });
})();
