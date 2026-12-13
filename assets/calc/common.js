/* Shared helpers for the calculator pages (no framework). window.CalcUI */
(function () {
  "use strict";

  function $(id) { return document.getElementById(id); }

  function esc(s) {
    return String(s == null ? "" : s).split("&").join("&amp;").split("<").join("&lt;")
      .split(">").join("&gt;").split('"').join("&quot;");
  }

  var LANG = (document.documentElement.getAttribute("lang") || "en").slice(0, 2) === "ko" ? "ko" : "en";
  var LOCALE = LANG === "ko" ? "ko-KR" : "en-US";

  function num(n, digits) {
    if (n == null || !isFinite(n)) return "–";
    return Number(n).toLocaleString(LOCALE, { maximumFractionDigits: digits == null ? 0 : digits, minimumFractionDigits: 0 });
  }

  function money(n) {
    if (n == null || !isFinite(n)) return "–";
    var a = Math.abs(n), d = a >= 100 ? 0 : (a >= 1 ? 2 : (a >= 0.01 ? 3 : 4));
    return "$" + Number(n).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  }

  function duration(sec) {
    if (sec == null || !isFinite(sec)) return "–";
    if (sec < 60) return Math.max(1, Math.round(sec)) + (LANG === "ko" ? "초" : " s");
    var m = Math.round(sec / 60);
    if (m < 60) return m + (LANG === "ko" ? "분" : " min");
    var h = Math.floor(m / 60), r = m % 60;
    if (LANG === "ko") return h + "시간" + (r ? " " + r + "분" : "");
    return h + " h" + (r ? " " + r + " min" : "");
  }

  function gib(mib, digits) {
    var g = mib / 1024;
    return num(g, digits == null ? (g >= 100 ? 0 : 1) : digits) + " GiB";
  }

  function bytes(b) {
    if (b == null || !isFinite(b)) return "–";
    if (b >= 1e12) return num(b / 1e12, 1) + " TB";
    if (b >= 1e9) return num(b / 1e9, b >= 1e11 ? 0 : 1) + " GB";
    if (b >= 1e6) return num(b / 1e6, 0) + " MB";
    return num(b / 1e3, 0) + " KB";
  }

  // copy text; the button shows a short "copied" state
  function copy(text, btn, labels) {
    labels = labels || (LANG === "ko" ? ["복사", "복사됨"] : ["Copy", "Copied"]);
    function done() {
      if (!btn) return;
      btn.textContent = labels[1];
      btn.classList.add("is-done");
      window.setTimeout(function () { btn.textContent = labels[0]; btn.classList.remove("is-done"); }, 1500);
    }
    function fallback() {
      var ta = document.createElement("textarea"), x = window.scrollX, y = window.scrollY;
      ta.value = text; ta.setAttribute("readonly", "");
      ta.style.cssText = "position:fixed;top:0;left:0;width:1px;height:1px;opacity:0;";
      document.body.appendChild(ta);
      try { ta.focus({ preventScroll: true }); } catch (e) { /* old browsers */ }
      ta.select(); ta.setSelectionRange(0, text.length);
      try { if (document.execCommand("copy")) done(); } catch (e) { /* user can select by hand */ }
      document.body.removeChild(ta);
      if (btn) { try { btn.focus({ preventScroll: true }); } catch (e) { /* ignore */ } }
      window.scrollTo(x, y);
    }
    // inside the Android app (apps/engineer_calc) the app copies; WebView's clipboard API is unreliable
    if (window.CalcApp && window.CalcApp.postMessage) { window.CalcApp.postMessage(JSON.stringify({ copy: text })); done(); return; }
    if (navigator.clipboard && navigator.clipboard.writeText && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(done, fallback);
    } else fallback();
  }

  /*
   * URL state. schema: { key: { def: <default>, type: "num"|"str"|"int", min, max, values: [...] } }
   * read() returns a full state; write(state) puts only non-default values in the query string.
   */
  function UrlState(schema) { this.schema = schema; }
  UrlState.prototype.read = function () {
    var p = new URLSearchParams(window.location.search), out = {}, k;
    for (k in this.schema) {
      var s = this.schema[k], v = p.get(k), val = s.def;
      if (v != null && v !== "") {
        if (s.type === "num" || s.type === "int") {
          var n = s.type === "int" ? parseInt(v, 10) : parseFloat(v);
          if (isFinite(n) && (s.min == null || n >= s.min) && (s.max == null || n <= s.max)) val = n;
        } else if (!s.values || s.values.indexOf(v) >= 0) val = v;
      }
      out[k] = val;
    }
    return out;
  };
  UrlState.prototype.write = function (state) {
    var p = new URLSearchParams(), k;
    for (k in this.schema) {
      var s = this.schema[k];
      if (state[k] == null || state[k] === s.def || (s.when && !s.when(state))) continue;
      p.set(k, String(state[k]));
    }
    var q = p.toString();
    var url = window.location.pathname + (q ? "?" + q : "");
    try { window.history.replaceState(null, "", url); } catch (e) { /* file:// */ }
    return window.location.origin + url;
  };

  // static <pre data-copy> blocks get a copy button
  function bindCopyButtons(root) {
    var btns = (root || document).querySelectorAll("[data-copy-target]");
    for (var i = 0; i < btns.length; i++) {
      if (btns[i].dataset.bound) continue;
      btns[i].dataset.bound = "1";
      btns[i].addEventListener("click", function () {
        var t = document.getElementById(this.getAttribute("data-copy-target"));
        if (t) copy(t.value != null && t.tagName === "INPUT" ? t.value : t.textContent, this);
      });
    }
  }

  window.CalcUI = {
    $: $, esc: esc, LANG: LANG, num: num, money: money, duration: duration, gib: gib, bytes: bytes,
    copy: copy, UrlState: UrlState, bindCopyButtons: bindCopyButtons
  };
})();
