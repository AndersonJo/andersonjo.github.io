/*
 * Spark executor / cluster sizing and cost.
 * Pure functions, no DOM. Runs in the page (window.SparkCalc) and under node (module.exports),
 * so every number can be checked without a browser: node calc/_tests/spark.test.js
 *
 * Two kinds of constants live here:
 *   SPARK     documented Spark behaviour (configuration.html / tuning.html, Spark 3.5 and 4.x)
 *   RULES     our own rules of thumb, each explained in the page's "How this is calculated"
 * Platform behaviour (EMR, Dataproc, Databricks, Kubernetes, EMR Serverless) is in PLATFORMS.
 * Memory is computed in MiB (Spark's "m" / "g" suffixes are MiB / GiB). Data sizes are decimal GB.
 */
(function (root) {
  "use strict";

  var MIB = 1048576;
  var GB = 1e9;

  // ---- documented Spark defaults (verified 2026-12-14 against spark.apache.org/docs, 3.5.4 and 4.x) ----
  var SPARK = {
    overheadFactor: 0.10,          // spark.executor.memoryOverheadFactor
    overheadFactorK8sNonJvm: 0.40, // ... "except for Kubernetes non-JVM jobs, which defaults to 0.40"
    minOverheadMiB: 384,           // spark.executor.minMemoryOverhead (4.x) / "minimum of 384" (3.5)
    reservedMiB: 300,              // reserved system memory inside the heap (tuning.html)
    memoryFraction: 0.6,           // spark.memory.fraction
    storageFraction: 0.5,          // spark.memory.storageFraction
    minExecutorMiB: 450,           // spark.executor.memory minimum (4.3 docs)
    maxPartitionBytes: 128 * MIB,  // spark.sql.files.maxPartitionBytes
    openCostInBytes: 4 * MIB,      // spark.sql.files.openCostInBytes
    shufflePartitions: 200,        // spark.sql.shuffle.partitions
    advisoryPartitionBytes: 64 * MIB, // spark.sql.adaptive.advisoryPartitionSizeInBytes
    driverMemoryMiB: 1024,         // spark.driver.memory
    maxResultSizeMiB: 1024,        // spark.driver.maxResultSize
    autoBroadcastBytes: 10 * MIB   // spark.sql.autoBroadcastJoinThreshold
  };

  // ---- our rules (all stated on the page) ----
  var RULES = {
    maxExecutorCores: 5,            // Cloudera (Ryza 2015) and the AWS EMR memory-management post both use 5
    oopsHeapMiB: 31 * 1024,         // keep the heap under 32 GiB so the JVM keeps compressed oops
    oopsPenalty: 0.9,               // a shape with a heap over that counts as 90% of its cores
    heapStepMiB: 256,               // heap is rounded down to a multiple of this
    minUsefulHeapMiB: 1024,
    targetPartitionBytes: 128 * MIB,// shuffle partition size we aim for (and AQE advisory size)
    parallelismPerCore: 2,          // spark.default.parallelism = 2 x total executor cores
    pythonOverheadFactorYarn: 0.20, // PySpark on YARN: Python workers live in the overhead
    shuffleCompression: 0.5,        // shuffle files are compressed (spark.shuffle.compress=true, lz4)
    spotFallbackDiscount: 0.6,      // only for hand-typed nodes without a spot price
    streamHeadroom: 2,              // a streaming cluster sized for 2x the average input rate
    maxNodes: 2000,
    hoursPerMonth: 730,
    // how much bigger the data is once Spark has decoded it into rows (rule of thumb, not measured)
    formats: {
      parquet: { expansion: 3, splittable: true },
      orc: { expansion: 3, splittable: true },
      avro: { expansion: 1.5, splittable: true },
      csv: { expansion: 1, splittable: true },
      csv_gz: { expansion: 4, splittable: false },
      json: { expansion: 0.8, splittable: true },
      json_gz: { expansion: 3.5, splittable: false }
    },
    // shuffle: share of the decoded data that crosses the network once
    // rate: MB of decoded data one core gets through per second (end-to-end, incl. read and write)
    workloads: {
      etl: { shuffle: 0.25, rate: 50, driverMiB: 4096, driverCores: 2 },
      join: { shuffle: 1.0, rate: 15, driverMiB: 8192, driverCores: 4 },
      agg: { shuffle: 0.5, rate: 30, driverMiB: 8192, driverCores: 2 },
      ml: { shuffle: 0.5, rate: 10, driverMiB: 16384, driverCores: 4, cache: true },
      stream: { shuffle: 1.0, rate: 20, driverMiB: 4096, driverCores: 2, streaming: true }
    }
  };

  /*
   * scheduler   yarn | k8s | databricks | serverless
   * clouds      which instance lists the platform runs on (null = any, incl. hand-typed)
   * reserve     what the node keeps for the OS and daemons before executors get anything
   * driver      primary = client mode on a separate primary/master node (billed, not shared)
   *             cluster = the driver container sits on a worker and takes executor room
   *             node    = Databricks driver node
   * masterNodes nodes billed besides the workers
   */
  var PLATFORMS = {
    emr: {
      scheduler: "yarn", clouds: ["aws"], overheadFactor: 0.1875, reserve: "emr_table",
      reserveCores: 0, minAllocMiB: 1, driver: "primary", masterNodes: 1, fee: "emr", startupMin: 8,
      shuffleService: true
    },
    dataproc: {
      scheduler: "yarn", clouds: ["gcp"], overheadFactor: 0.10, reserve: "fraction", yarnFraction: 0.75,
      reserveCores: 0, minAllocMiB: 1024, driver: "primary", masterNodes: 1, fee: "dataproc", startupMin: 2,
      shuffleService: true
    },
    databricks: {
      scheduler: "databricks", clouds: ["aws", "gcp", "azure"], overheadFactor: 0.10, reserve: "databricks",
      driver: "node", masterNodes: 1, fee: "dbu", startupMin: 5
    },
    yarn: {
      scheduler: "yarn", clouds: null, overheadFactor: 0.10, reserve: "fixed", reserveCores: 1, reserveMiB: 1024,
      minAllocMiB: 1024, driver: "cluster", masterNodes: 1, fee: null, startupMin: 0, shuffleService: false
    },
    k8s: {
      scheduler: "k8s", clouds: null, overheadFactor: 0.10, reserve: "k8s",
      daemonCpu: 0.2, daemonMiB: 512, driver: "cluster", masterNodes: 0, fee: null, startupMin: 1
    },
    emr_serverless: {
      scheduler: "serverless", clouds: ["aws"], overheadFactor: 0.10, driver: "worker", masterNodes: 0,
      fee: "serverless", startupMin: 1,
      worker: { vcpu: 4, memGiB: 16, heapMiB: 14 * 1024, diskGB: 20 }
    }
  };

  // Databricks: one executor per worker using all cores (kb.databricks.com, multiple-executors-single-worker).
  // The heap is set by the platform and the share is not documented: 0.75 is OUR estimate, labelled on the page.
  var DATABRICKS = { heapFraction: 0.75 };

  // ------------------------------------------------------------------ helpers
  function byId(list, id) {
    for (var i = 0; i < list.length; i++) if (list[i].id === id) return list[i];
    return null;
  }
  function roundUp(x, m) { return Math.ceil(x / m) * m; }
  function clamp(x, lo, hi) { return Math.max(lo, Math.min(hi, x)); }

  function sparkMem(mib) {
    mib = Math.round(mib);
    return (mib % 1024 === 0) ? (mib / 1024) + "g" : mib + "m";
  }

  function bytesStr(b) {
    if (b >= 1024 * 1024 * MIB) return (b / (1024 * 1024 * MIB)).toFixed(1) + " TiB";
    if (b >= 1024 * MIB) return (b / (1024 * MIB)).toFixed(1) + " GiB";
    return Math.max(1, Math.round(b / MIB)) + " MiB";
  }

  function overheadFor(heapMiB, factor) {
    return Math.max(SPARK.minOverheadMiB, Math.floor(heapMiB * factor));
  }

  // GKE's published node reservation (plan-node-sizes): memory tiers + 100 MiB eviction, CPU tiers.
  function k8sReserved(memMiB, vcpu) {
    var g = memMiB / 1024, r = 0;
    if (g < 1) r = 255;
    else {
      r += Math.min(g, 4) * 0.25 * 1024;
      if (g > 4) r += (Math.min(g, 8) - 4) * 0.20 * 1024;
      if (g > 8) r += (Math.min(g, 16) - 8) * 0.10 * 1024;
      if (g > 16) r += (Math.min(g, 128) - 16) * 0.06 * 1024;
      if (g > 128) r += (g - 128) * 0.02 * 1024;
    }
    var evict = 100;
    var c = 0;
    c += Math.min(vcpu, 1) * 0.06;
    if (vcpu > 1) c += (Math.min(vcpu, 2) - 1) * 0.01;
    if (vcpu > 2) c += (Math.min(vcpu, 4) - 2) * 0.005;
    if (vcpu > 4) c += (vcpu - 4) * 0.0025;
    return { memMiB: Math.round(r), evictMiB: evict, cpu: c };
  }

  // ------------------------------------------------------------------ node capacity
  /*
   * What one worker node gives to executors. Returns cores, memMiB and the reserve split
   * (for the node memory bar).
   */
  function nodeCapacity(node, P) {
    var totalMiB = Math.round(node.mem_gib * 1024);
    var cap = { totalMiB: totalMiB, vcpu: node.vcpu, reserveParts: [], source: null };
    if (P.scheduler === "yarn") {
      var yarnMiB;
      if (P.reserve === "emr_table" && node.emr_yarn_mb) {
        yarnMiB = node.emr_yarn_mb; cap.source = "emr_table";
      } else if (P.reserve === "emr_table") {
        // instance not in EMR's table: fall back to the share EMR gives a same-size m5/m6i
        yarnMiB = Math.floor(totalMiB * emrFallbackShare(totalMiB) / 32) * 32; cap.source = "emr_estimate";
      } else if (P.reserve === "fraction") {
        yarnMiB = Math.floor(totalMiB * P.yarnFraction); cap.source = "fraction";
      } else {
        yarnMiB = totalMiB - P.reserveMiB; cap.source = "fixed";
      }
      cap.memMiB = Math.max(0, yarnMiB);
      cap.cores = Math.max(1, node.vcpu - (P.reserveCores || 0));
      cap.reserveParts.push({ kind: "os", mib: totalMiB - cap.memMiB });
    } else if (P.scheduler === "k8s") {
      var r = k8sReserved(totalMiB, node.vcpu);
      var alloc = totalMiB - r.memMiB - r.evictMiB;
      cap.memMiB = Math.max(0, alloc - P.daemonMiB);
      cap.cores = Math.max(1, Math.floor(node.vcpu - r.cpu - P.daemonCpu));
      cap.k8s = { reservedMiB: r.memMiB, evictMiB: r.evictMiB, cpu: r.cpu };
      cap.reserveParts.push({ kind: "kube", mib: r.memMiB + r.evictMiB });
      cap.reserveParts.push({ kind: "daemon", mib: P.daemonMiB });
    } else if (P.scheduler === "databricks") {
      cap.memMiB = totalMiB;
      cap.cores = node.vcpu;
    }
    return cap;
  }

  function emrFallbackShare(totalMiB) {
    // EMR's table for m5: 16 GiB -> 75%, 32 -> 75%, 64 -> 87.5%, 128 -> 93.75%, 192+ -> ~96%
    var g = totalMiB / 1024;
    if (g <= 32) return 0.75;
    if (g <= 64) return 0.875;
    if (g <= 128) return 0.9375;
    return 0.96;
  }

  // ------------------------------------------------------------------ executor shape
  // Largest heap (multiple of heapStep) whose container (heap + overhead, rounded up to the
  // scheduler's allocation unit) fits the budget.
  function fitHeap(budgetMiB, factor, minAllocMiB) {
    var step = RULES.heapStepMiB;
    var h = Math.floor(budgetMiB / (1 + factor) / step) * step;
    while (h >= step) {
      var c = roundUp(h + overheadFor(h, factor), minAllocMiB || 1);
      if (c <= budgetMiB) return h;
      h -= step;
    }
    return 0;
  }

  function overheadFactor(P, lang) {
    if (P.scheduler === "k8s") return lang === "python" ? SPARK.overheadFactorK8sNonJvm : SPARK.overheadFactor;
    if (lang === "python") return Math.max(P.overheadFactor, RULES.pythonOverheadFactorYarn);
    return P.overheadFactor;
  }

  /*
   * Try every executor width from 5 cores down (or just the forced one), and keep the one that
   * uses the most cores, counting a heap above 31 GiB as 90% of its cores. Ties go to the wider
   * executor (fewer JVMs, more shared broadcast / cache).
   */
  function executorShape(cap, P, lang, forcedCores) {
    var factor = overheadFactor(P, lang);
    var minAlloc = P.minAllocMiB || 1;
    var cands = [];
    var hi = Math.min(RULES.maxExecutorCores, cap.cores);
    if (forcedCores) hi = Math.min(forcedCores, cap.cores);
    var lo = forcedCores ? hi : 1;
    for (var c = hi; c >= lo; c--) {
      var n = Math.floor(cap.cores / c);
      if (n < 1) continue;
      var budget = Math.floor(cap.memMiB / n);
      var heap = fitHeap(budget, factor, minAlloc);
      if (heap < SPARK.minExecutorMiB) continue;
      var used = n * c;
      var score = used * (heap > RULES.oopsHeapMiB ? RULES.oopsPenalty : 1) * (heap < RULES.minUsefulHeapMiB ? 0.5 : 1);
      cands.push({ cores: c, perNode: n, heapMiB: heap, budgetMiB: budget, score: score });
    }
    if (!cands.length) return null;
    cands.sort(function (a, b) { return (b.score - a.score) || (b.cores - a.cores); });
    var best = cands[0];
    return shapeDetail(best.cores, best.perNode, best.heapMiB, factor, minAlloc);
  }

  function shapeDetail(cores, perNode, heapMiB, factor, minAlloc) {
    var oh = overheadFor(heapMiB, factor);
    var usable = Math.max(0, heapMiB - SPARK.reservedMiB);
    var unified = usable * SPARK.memoryFraction;
    return {
      cores: cores, perNode: perNode, heapMiB: heapMiB, overheadMiB: oh, overheadFactor: factor,
      containerMiB: roundUp(heapMiB + oh, minAlloc || 1),
      reservedMiB: SPARK.reservedMiB,
      unifiedMiB: unified,
      storageMiB: unified * SPARK.storageFraction,
      userMiB: usable - unified,
      execPerCoreMiB: unified / cores
    };
  }

  function databricksShape(node) {
    var totalMiB = Math.round(node.mem_gib * 1024);
    var heap = Math.floor(totalMiB * DATABRICKS.heapFraction / RULES.heapStepMiB) * RULES.heapStepMiB;
    var d = shapeDetail(node.vcpu, 1, heap, 0, 1);
    d.overheadMiB = 0;
    d.containerMiB = heap;
    d.platformSet = true;
    return d;
  }

  // ------------------------------------------------------------------ main plan
  /*
   * inp: {
   *   platform, node (object from data.nodes, or {id:"custom", vcpu, mem_gib, hour, cloud:null}),
   *   dataGB, format, workload, lang ("jvm"|"python"),
   *   mode ("nodes"|"runtime"), nodes, targetMin, spotPct (0..100),
   *   cores (0 = auto), rate (0 = auto), startupMin (null = platform default), runsPerMonth,
   *   resultMB, shuffleGB (0 = estimate), dbuTier ("premium"|"enterprise")
   * }
   * data: parsed data.json (platform_fees)
   */
  function plan(inp, data) {
    var P = PLATFORMS[inp.platform];
    if (!P) throw new Error("unknown platform " + inp.platform);
    var W = RULES.workloads[inp.workload] || RULES.workloads.etl;
    var F = RULES.formats[inp.format] || RULES.formats.parquet;
    var node = inp.node;
    var res = {
      platform: inp.platform, scheduler: P.scheduler, workload: inp.workload, lang: inp.lang || "jvm",
      warnings: [], notes: [], ok: true
    };
    function warn(level, code, params) { res.warnings.push({ level: level, code: code, p: params || {} }); }

    // ---------- data
    var dataBytes = Math.max(0, inp.dataGB) * GB;
    var memBytes = dataBytes * F.expansion;
    var shuffleBytes = inp.shuffleGB > 0 ? inp.shuffleGB * GB : memBytes * W.shuffle * RULES.shuffleCompression;
    res.data = {
      bytes: dataBytes, memBytes: memBytes, expansion: F.expansion, splittable: F.splittable,
      shuffleBytes: shuffleBytes, shuffleMeasured: inp.shuffleGB > 0
    };
    var rate = inp.rate > 0 ? inp.rate : W.rate;
    var coreSeconds = memBytes / (rate * 1e6);   // for streaming: per hour of input
    res.rate = rate;

    // ---------- executor shape per node
    var cap = null, ex = null;
    if (P.scheduler === "serverless") {
      var wk = P.worker;
      var sfac = overheadFactor(P, inp.lang);
      ex = shapeDetail(wk.vcpu, 1, wk.heapMiB, sfac, 1);
      cap = { totalMiB: wk.memGiB * 1024, vcpu: wk.vcpu, cores: wk.vcpu, memMiB: wk.memGiB * 1024, reserveParts: [] };
    } else if (P.scheduler === "databricks") {
      cap = nodeCapacity(node, P);
      ex = databricksShape(node);
    } else {
      cap = nodeCapacity(node, P);
      ex = executorShape(cap, P, inp.lang, inp.cores > 0 ? inp.cores : 0);
    }
    res.node = cap;
    if (!ex) {
      res.ok = false;
      warn("error", "node_too_small", { mem: node.mem_gib, vcpu: node.vcpu });
      return res;
    }
    res.executor = ex;

    // ---------- driver
    var drvMiB = W.driverMiB;
    var drvCores = W.driverCores;
    var resultMiB = Math.max(0, inp.resultMB || 0) * 1e6 / MIB;
    var maxResultMiB = SPARK.maxResultSizeMiB;
    if (resultMiB > SPARK.maxResultSizeMiB * 0.5) {
      maxResultMiB = roundUp(resultMiB * 1.5, 1024);
      drvMiB = Math.max(drvMiB, roundUp(maxResultMiB * 2 + 2048, 1024));
    }
    // the driver must fit where it runs
    var drvLimitMiB;
    if (P.scheduler === "serverless") drvLimitMiB = P.worker.heapMiB;
    else if (P.scheduler === "databricks") drvLimitMiB = ex.heapMiB;
    else if (P.driver === "primary") drvLimitMiB = fitHeap(cap.memMiB, P.overheadFactor, P.minAllocMiB);
    else drvLimitMiB = fitHeap(cap.memMiB, overheadFactor(P, inp.lang), P.minAllocMiB || 1);
    if (P.scheduler === "serverless") { drvMiB = P.worker.heapMiB; drvCores = P.worker.vcpu; }
    if (drvMiB > drvLimitMiB) {
      warn("warn", "driver_capped", { want: drvMiB, got: drvLimitMiB });
      drvMiB = Math.floor(drvLimitMiB / 1024) * 1024 || drvLimitMiB;
    }
    drvCores = Math.min(drvCores, cap.cores);
    var drvFactor = overheadFactor(P, inp.lang);
    var drvOverhead = overheadFor(drvMiB, drvFactor);
    res.driver = {
      memMiB: drvMiB, cores: drvCores, overheadMiB: drvOverhead,
      containerMiB: roundUp(drvMiB + drvOverhead, P.minAllocMiB || 1),
      maxResultMiB: maxResultMiB, placement: P.driver
    };
    if (resultMiB > SPARK.maxResultSizeMiB * 0.5) {
      warn(resultMiB > drvMiB * 0.25 ? "warn" : "info", "driver_collect", { mb: inp.resultMB, maxResult: maxResultMiB });
    }

    // executors the driver displaces when it runs on a worker (YARN cluster mode, Kubernetes)
    var displaced = 0;
    if (P.driver === "cluster") {
      displaced = Math.max(Math.ceil(res.driver.containerMiB / ex.containerMiB), Math.ceil(drvCores / ex.cores));
      displaced = Math.min(displaced, ex.perNode);
    }

    // ---------- cluster size
    var perNodeCores = ex.perNode * ex.cores;
    function execsFor(n) { return Math.max(0, n * ex.perNode - displaced); }
    var workers;
    var streaming = !!W.streaming;
    if (streaming) {
      // input rate x headroom must be processed in real time
      var needCores = coreSeconds / 3600 * RULES.streamHeadroom;
      res.stream = { needCores: needCores };
      if (inp.mode === "runtime") {
        workers = 1;
        while (execsFor(workers) * ex.cores < needCores && workers < RULES.maxNodes) workers++;
      } else workers = Math.max(1, Math.round(inp.nodes || 1));
    } else if (inp.mode === "runtime") {
      var target = Math.max(1, inp.targetMin || 1) * 60;
      workers = Math.max(1, Math.ceil(coreSeconds / target / perNodeCores));
      while (execsFor(workers) * ex.cores * target < coreSeconds && workers < RULES.maxNodes) workers++;
      if (execsFor(workers) < 1) workers++;
      // caching workloads: also grow until the decoded data fits in unified memory
      if (W.cache) {
        while (execsFor(workers) * ex.unifiedMiB * MIB < memBytes && workers < RULES.maxNodes) workers++;
      }
    } else {
      workers = Math.max(1, Math.round(inp.nodes || 1));
    }
    workers = Math.min(workers, RULES.maxNodes);
    var executors = execsFor(workers);
    if (executors < 1) {
      res.ok = false;
      warn("error", "no_room_for_executors", { workers: workers });
      executors = 0;
    }
    var totalCores = executors * ex.cores;
    res.cluster = {
      workers: workers, masters: P.masterNodes, executors: executors, cores: totalCores,
      displaced: displaced, perNodeCores: perNodeCores,
      unifiedMiB: executors * ex.unifiedMiB
    };

    // ---------- runtime
    var runtimeSec = totalCores > 0 ? coreSeconds / totalCores : Infinity;
    var startupMin = (inp.startupMin != null && inp.startupMin >= 0) ? inp.startupMin : P.startupMin;
    res.runtime = { seconds: streaming ? null : runtimeSec, coreSeconds: coreSeconds, startupMin: startupMin, streaming: streaming };
    if (streaming) {
      res.stream.utilization = totalCores > 0 ? res.stream.needCores / totalCores : Infinity;
      if (res.stream.utilization > 1) warn("warn", "stream_behind", { need: Math.ceil(res.stream.needCores), have: totalCores });
    }

    // ---------- partitions
    var parallelism = Math.max(2, totalCores * RULES.parallelismPerCore);
    var shufflePartitions;
    if (streaming) {
      shufflePartitions = Math.max(totalCores, 1) * 2;
    } else {
      shufflePartitions = Math.max(Math.ceil(shuffleBytes / RULES.targetPartitionBytes), parallelism);
      shufflePartitions = roundUp(shufflePartitions, Math.max(totalCores, 1));
    }
    var splitBytes = null, inputPartitions = null;
    if (F.splittable && dataBytes > 0) {
      // FilePartition.maxSplitBytes: min(maxPartitionBytes, max(openCost, bytes / default parallelism))
      splitBytes = Math.min(SPARK.maxPartitionBytes, Math.max(SPARK.openCostInBytes, dataBytes / parallelism));
      inputPartitions = Math.ceil(dataBytes / splitBytes);
    }
    res.partitions = {
      shuffle: shufflePartitions, perShuffleBytes: shuffleBytes / shufflePartitions,
      defaultPerShuffleBytes: shuffleBytes / SPARK.shufflePartitions,
      parallelism: parallelism, input: inputPartitions, splitBytes: splitBytes,
      waves: totalCores > 0 ? shufflePartitions / totalCores : null
    };

    // ---------- dynamic allocation
    var da = { enabled: !streaming && P.scheduler !== "databricks", min: 0, initial: executors, max: executors };
    if (P.scheduler === "k8s") da.shuffleTracking = true;
    if (P.scheduler === "yarn") da.shuffleService = true;
    res.da = da;

    // ---------- cost
    res.cost = cost(inp, data, P, res, node);

    // ---------- warnings
    warnings(inp, P, W, F, res, warn);

    // ---------- config lines
    res.conf = confLines(inp, P, W, res);
    return res;
  }

  function nodePrices(node, P) {
    var od = node.hour || 0;
    var spot = node.spot_hour != null ? node.spot_hour : od * (1 - RULES.spotFallbackDiscount);
    return { od: od, spot: spot, spotEstimated: node.spot_hour == null };
  }

  function cost(inp, data, P, res, node) {
    var fees = (data && data.platform_fees) || {};
    var c = { perHour: null, items: [], perRun: null, perMonth: null, missing: [] };
    var workers = res.cluster.workers, masters = P.masterNodes;
    var s = clamp((inp.spotPct || 0) / 100, 0, 1);
    var hours = null;
    var startupH = res.runtime.startupMin / 60;
    if (res.runtime.streaming) hours = RULES.hoursPerMonth;
    else if (isFinite(res.runtime.seconds)) hours = Math.max(1 / 60, res.runtime.seconds / 3600 + startupH);
    c.billedHours = hours;

    function hourly(spotShare) {
      var items = [];
      if (P.scheduler === "serverless") {
        var f = fees.emr_serverless && fees.emr_serverless.x86;
        if (!f) return { total: null, items: items };
        var wk = P.worker, n = workers + 1; // + driver worker
        items.push({ kind: "serverless_vcpu", qty: n * wk.vcpu, unit: f.vcpu_hour, hour: n * wk.vcpu * f.vcpu_hour });
        items.push({ kind: "serverless_mem", qty: n * wk.memGiB, unit: f.gb_hour, hour: n * wk.memGiB * f.gb_hour });
        // shuffle spills past the free 20 GB per worker
        var perWorkerGB = res.data.shuffleBytes / GB / Math.max(1, workers);
        var extra = Math.max(0, perWorkerGB - fees.emr_serverless.free_storage_gb_per_worker);
        if (extra > 0) items.push({ kind: "serverless_disk", qty: extra * workers, unit: fees.emr_serverless.storage_gb_hour, hour: extra * workers * fees.emr_serverless.storage_gb_hour });
      } else {
        var pr = nodePrices(node, P);
        var wPrice = (1 - spotShare) * pr.od + spotShare * pr.spot;
        items.push({ kind: "workers", qty: workers, unit: wPrice, hour: workers * wPrice, spotShare: spotShare });
        if (masters) items.push({ kind: P.scheduler === "databricks" ? "driver_node" : "master", qty: masters, unit: pr.od, hour: masters * pr.od });
        var all = workers + masters;
        if (P.fee === "emr") {
          if (node.emr_hour != null) items.push({ kind: "emr_fee", qty: all, unit: node.emr_hour, hour: all * node.emr_hour });
          else c.missing.push("emr_fee");
        } else if (P.fee === "dataproc") {
          var dv = fees.dataproc_vcpu_hour || 0;
          items.push({ kind: "dataproc_fee", qty: all * node.vcpu, unit: dv, hour: all * node.vcpu * dv });
        } else if (P.fee === "dbu") {
          var cloud = node.cloud || "aws";
          var tier = inp.dbuTier === "enterprise" && fees.databricks_jobs_dbu_enterprise && fees.databricks_jobs_dbu_enterprise[cloud] != null ?
            fees.databricks_jobs_dbu_enterprise[cloud] : (fees.databricks_jobs_dbu || {})[cloud];
          if (node.dbu_hour != null && tier != null) {
            items.push({ kind: "dbu", qty: all * node.dbu_hour, unit: tier, hour: all * node.dbu_hour * tier });
          } else c.missing.push("dbu");
        }
      }
      var t = 0;
      for (var i = 0; i < items.length; i++) t += items[i].hour;
      return { total: t, items: items };
    }

    var chosen = hourly(s), od = hourly(0), sp = hourly(1);
    c.perHour = chosen.total;
    c.items = chosen.items;
    c.spotShare = s;
    c.spotApplies = P.scheduler !== "serverless";
    c.variants = [
      { key: "od", perHour: od.total },
      { key: "chosen", perHour: chosen.total },
      { key: "spot", perHour: sp.total }
    ];
    var runs = res.runtime.streaming ? 1 : Math.max(0, inp.runsPerMonth == null ? 30 : inp.runsPerMonth);
    for (var i = 0; i < c.variants.length; i++) {
      var v = c.variants[i];
      v.perRun = hours != null && v.perHour != null && !res.runtime.streaming ? v.perHour * hours : null;
      v.perMonth = hours != null && v.perHour != null ? v.perHour * hours * runs : null;
    }
    c.perRun = c.variants[1].perRun;
    c.perMonth = c.variants[1].perMonth;
    c.runsPerMonth = runs;
    if (node && P.scheduler !== "serverless") c.spotEstimated = nodePrices(node, P).spotEstimated;
    return c;
  }

  function warnings(inp, P, W, F, res, warn) {
    var ex = res.executor, cl = res.cluster, pt = res.partitions;
    var dbx = P.scheduler === "databricks";
    if (ex.cores > RULES.maxExecutorCores) warn(dbx ? "info" : "warn", "cores_gt5", { cores: ex.cores });
    if (ex.heapMiB > RULES.oopsHeapMiB) warn(dbx ? "info" : "warn", "heap_gt31", { heap: ex.heapMiB });
    if (!dbx && ex.perNode === 1 && ex.cores >= 8) warn("warn", "one_big_executor", { cores: ex.cores });
    if (ex.heapMiB < 2048) warn("warn", "heap_small", { heap: ex.heapMiB });
    if ((inp.workload === "join" || inp.workload === "agg" || inp.workload === "ml") && ex.execPerCoreMiB < 1024) {
      warn("warn", "mem_per_core_low", { mib: Math.round(ex.execPerCoreMiB) });
    }
    if (!F.splittable) warn("warn", "not_splittable", { format: inp.format });
    if (pt.shuffle > 50000) warn("warn", "partitions_many", { n: pt.shuffle });
    if (pt.input != null && pt.input > 100000) warn("warn", "input_partitions_many", { n: pt.input });
    if (!res.runtime.streaming && res.data.shuffleBytes / SPARK.shufflePartitions > 1024 * MIB) {
      warn("info", "default_200_too_few", { size: res.data.shuffleBytes / SPARK.shufflePartitions });
    }
    if (W.cache && res.data.memBytes > cl.unifiedMiB * MIB) {
      warn("warn", "cache_spill", { need: res.data.memBytes, have: cl.unifiedMiB * MIB });
    }
    if (cl.workers === 1 && P.scheduler !== "serverless") warn("info", "single_node", {});
    if (cl.workers >= RULES.maxNodes) warn("warn", "too_many_nodes", { n: cl.workers });
    if (inp.spotPct > 0 && P.scheduler !== "serverless") {
      if (res.runtime.streaming) warn("warn", "spot_streaming", {});
      else if (W.shuffle >= 0.5) warn("info", "spot_shuffle", { pct: inp.spotPct });
    }
    if (res.lang === "python") warn("info", "python_overhead", { factor: ex.overheadFactor });
    if (res.cost.missing.length) warn("warn", "price_missing", { what: res.cost.missing.join(",") });
    if (P.scheduler === "yarn" && P.shuffleService === false) warn("info", "yarn_shuffle_service", {});
    if (res.node.source === "emr_estimate") warn("info", "emr_yarn_estimated", {});
  }

  // ------------------------------------------------------------------ config output
  // Each line: k, v, d (Spark default or null), why (code for the page's explanation)
  function confLines(inp, P, W, res) {
    var ex = res.executor, dr = res.driver, pt = res.partitions, da = res.da;
    var L = [];
    function add(k, v, d, why, opt) { L.push({ k: k, v: String(v), d: d == null ? null : String(d), why: why || null, opt: !!opt }); }
    var dbx = P.scheduler === "databricks";
    var sl = P.scheduler === "serverless";
    if (!dbx) {
      add("spark.executor.cores", ex.cores, P.scheduler === "yarn" ? 1 : (sl ? 4 : 1), "executor_cores");
      add("spark.executor.memory", sparkMem(ex.heapMiB), sl ? "14g" : "1g", "executor_memory");
      var sparkFactor = P.scheduler === "k8s" && inp.lang === "python" ? SPARK.overheadFactorK8sNonJvm : SPARK.overheadFactor;
      add("spark.executor.memoryOverhead", sparkMem(ex.overheadMiB), "max(384m, " + sparkFactor + " x memory)", "executor_overhead");
      add("spark.driver.memory", sparkMem(dr.memMiB), sl ? "14g" : "1g", "driver_memory");
      // spark.driver.cores only applies in cluster mode; on a client-mode primary node it is ignored
      if (P.driver !== "primary") add("spark.driver.cores", dr.cores, sl ? 4 : 1, "driver_cores");
      if (P.driver !== "primary") add("spark.driver.memoryOverhead", sparkMem(dr.overheadMiB), "max(384m, " + sparkFactor + " x memory)", "driver_overhead");
    }
    if (dr.maxResultMiB !== SPARK.maxResultSizeMiB) add("spark.driver.maxResultSize", sparkMem(dr.maxResultMiB), "1g", "max_result");
    if (P.scheduler === "k8s") {
      add("spark.kubernetes.executor.request.cores", ex.cores, null, "k8s_request_cores");
    }
    if (!dbx) {
      if (da.enabled) {
        add("spark.dynamicAllocation.enabled", "true", "false", "da");
        add("spark.dynamicAllocation.minExecutors", da.min, 0, "da_min");
        add("spark.dynamicAllocation.initialExecutors", da.initial, "minExecutors", "da_initial");
        add("spark.dynamicAllocation.maxExecutors", da.max, "infinity", "da_max");
        if (P.scheduler === "k8s") add("spark.dynamicAllocation.shuffleTracking.enabled", "true", "true (3.4+)", "da_tracking");
        if (P.scheduler === "yarn" && !P.shuffleService) add("spark.shuffle.service.enabled", "true", "false", "shuffle_service");
      } else {
        add("spark.dynamicAllocation.enabled", "false", "false", "da_off_stream");
        add("spark.executor.instances", res.cluster.executors, 2, "instances");
      }
      add("spark.default.parallelism", pt.parallelism, "total cores", "parallelism");
    }
    add("spark.sql.shuffle.partitions", pt.shuffle, 200, res.runtime.streaming ? "shuffle_partitions_stream" : "shuffle_partitions");
    add("spark.sql.adaptive.enabled", "true", "true (3.2+)", "aqe");
    if (!res.runtime.streaming) {
      add("spark.sql.adaptive.coalescePartitions.enabled", "true", "true", "aqe_coalesce");
      add("spark.sql.adaptive.coalescePartitions.parallelismFirst", "false", "true", "aqe_parallelism_first");
      add("spark.sql.adaptive.advisoryPartitionSizeInBytes", "128m", "64m", "aqe_advisory");
      if (inp.workload === "join" || inp.workload === "agg") add("spark.sql.adaptive.skewJoin.enabled", "true", "true", "aqe_skew");
    }
    if (pt.input != null && pt.input > 100000) add("spark.sql.files.maxPartitionBytes", "512m", "128m", "max_partition_bytes");
    if (W.cache) add("spark.serializer", "org.apache.spark.serializer.KryoSerializer", "JavaSerializer", "kryo");
    if (inp.spotPct > 0 && !res.runtime.streaming && (P.scheduler === "k8s" || P.scheduler === "yarn" && P.reserve === "fixed")) {
      add("spark.decommission.enabled", "true", "false", "decommission");
      add("spark.storage.decommission.enabled", "true", "false", "decommission");
      add("spark.storage.decommission.shuffleBlocks.enabled", "true", "true", "decommission");
    }
    return L;
  }

  function submitCommand(inp, res) {
    var P = PLATFORMS[inp.platform];
    var app = inp.lang === "python" ? "your_job.py" : "--class com.example.Main your-job.jar";
    var lines = [];
    var flagged = { "spark.executor.cores": "--executor-cores", "spark.executor.memory": "--executor-memory",
      "spark.driver.memory": "--driver-memory", "spark.driver.cores": "--driver-cores" };
    var i, l;
    if (P.scheduler === "databricks") {
      // cluster "Spark config" box: key value per line
      for (i = 0; i < res.conf.length; i++) lines.push(res.conf[i].k + " " + res.conf[i].v);
      return lines.join("\n");
    }
    if (P.scheduler === "serverless") {
      var params = [];
      for (i = 0; i < res.conf.length; i++) params.push("--conf " + res.conf[i].k + "=" + res.conf[i].v);
      return "aws emr-serverless start-job-run \\\n" +
        "  --application-id <application-id> \\\n" +
        "  --execution-role-arn <role-arn> \\\n" +
        "  --job-driver '{\n" +
        "    \"sparkSubmit\": {\n" +
        "      \"entryPoint\": \"s3://<bucket>/" + (inp.lang === "python" ? "your_job.py" : "your-job.jar") + "\",\n" +
        "      \"sparkSubmitParameters\": \"" + (inp.lang === "python" ? "" : "--class com.example.Main ") + params.join(" ") + "\"\n" +
        "    }\n" +
        "  }'";
    }
    lines.push("spark-submit");
    if (P.scheduler === "k8s") {
      lines.push("--master k8s://https://<api-server>:6443");
      lines.push("--deploy-mode cluster");
      lines.push("--conf spark.kubernetes.container.image=<spark-image>");
    } else {
      lines.push("--master yarn");
      lines.push("--deploy-mode " + (P.driver === "primary" ? "client" : "cluster"));
    }
    for (i = 0; i < res.conf.length; i++) {
      l = res.conf[i];
      if (flagged[l.k]) lines.push(flagged[l.k] + " " + l.v);
    }
    for (i = 0; i < res.conf.length; i++) {
      l = res.conf[i];
      if (!flagged[l.k]) lines.push("--conf " + l.k + "=" + l.v);
    }
    lines.push(app);
    return lines.join(" \\\n  ");
  }

  function defaultsConf(inp, res) {
    var w = 0, i, out = [];
    for (i = 0; i < res.conf.length; i++) w = Math.max(w, res.conf[i].k.length);
    for (i = 0; i < res.conf.length; i++) {
      var k = res.conf[i].k;
      out.push(k + new Array(w - k.length + 3).join(" ") + res.conf[i].v);
    }
    return out.join("\n");
  }

  // ------------------------------------------------------------------ node layout (bar)
  // Memory of one worker node split into parts, MiB. Executors: heap and overhead separately.
  function nodeLayout(res) {
    var cap = res.node, ex = res.executor, parts = [], i;
    if (res.scheduler === "serverless") {
      parts.push({ kind: "heap", mib: ex.heapMiB, n: 1 });
      parts.push({ kind: "overhead", mib: ex.overheadMiB, n: 1 });
      var rest = cap.totalMiB - ex.heapMiB - ex.overheadMiB;
      if (rest > 0) parts.push({ kind: "unused", mib: rest });
      return { totalMiB: cap.totalMiB, parts: parts };
    }
    for (i = 0; i < cap.reserveParts.length; i++) if (cap.reserveParts[i].mib > 0) parts.push(cap.reserveParts[i]);
    if (res.scheduler === "databricks") {
      parts.push({ kind: "heap", mib: ex.heapMiB, n: 1 });
      parts.push({ kind: "platform", mib: cap.totalMiB - ex.heapMiB });
      return { totalMiB: cap.totalMiB, parts: parts };
    }
    parts.push({ kind: "heap", mib: ex.heapMiB * ex.perNode, n: ex.perNode });
    parts.push({ kind: "overhead", mib: ex.overheadMiB * ex.perNode, n: ex.perNode });
    var rounding = (ex.containerMiB - ex.heapMiB - ex.overheadMiB) * ex.perNode;
    var used = 0;
    for (i = 0; i < parts.length; i++) used += parts[i].mib;
    var unused = cap.totalMiB - used;
    if (unused > 0) parts.push({ kind: "unused", mib: unused, rounding: rounding });
    return { totalMiB: cap.totalMiB, parts: parts };
  }

  // ------------------------------------------------------------------ comparison
  // The same job on every same-size instance family the platform runs on, at the same runtime.
  function compare(inp, data, res) {
    var P = PLATFORMS[inp.platform];
    if (P.scheduler === "serverless" || !inp.node || inp.node.id === "custom" || !res.ok) return [];
    var cur = inp.node, rows = [], i;
    var targetMin = res.runtime.streaming ? null : Math.max(1, (res.runtime.seconds || 60) / 60);
    for (i = 0; i < data.nodes.length; i++) {
      var n = data.nodes[i];
      if (n.cloud !== cur.cloud || n.vcpu !== cur.vcpu) continue;
      if (P.clouds && P.clouds.indexOf(n.cloud) < 0) continue;
      if (P.fee === "dbu" && n.dbu_hour == null) continue;
      var q = {};
      for (var k in inp) if (Object.prototype.hasOwnProperty.call(inp, k)) q[k] = inp[k];
      q.node = n;
      q.mode = "runtime";
      q.targetMin = targetMin;
      var r = plan(q, data);
      if (!r.ok) continue;
      rows.push({
        node: n, workers: r.cluster.workers, executors: r.cluster.executors, cores: r.executor.cores,
        heapMiB: r.executor.heapMiB, perNode: r.executor.perNode,
        runtimeSec: r.runtime.seconds, perHour: r.cost.perHour, perRun: r.cost.perRun, perMonth: r.cost.perMonth,
        cacheSpill: hasCode(r, "cache_spill"), lowMem: hasCode(r, "mem_per_core_low"),
        current: n.id === cur.id
      });
    }
    rows.sort(function (a, b) { return (a.perMonth || 0) - (b.perMonth || 0); });
    return rows;
  }

  function hasCode(r, code) {
    for (var i = 0; i < r.warnings.length; i++) if (r.warnings[i].code === code) return true;
    return false;
  }

  var api = {
    MIB: MIB, GB: GB, SPARK: SPARK, RULES: RULES, PLATFORMS: PLATFORMS, DATABRICKS: DATABRICKS,
    byId: byId, sparkMem: sparkMem, bytesStr: bytesStr, overheadFor: overheadFor, k8sReserved: k8sReserved,
    nodeCapacity: nodeCapacity, fitHeap: fitHeap, executorShape: executorShape, plan: plan,
    submitCommand: submitCommand, defaultsConf: defaultsConf, nodeLayout: nodeLayout, compare: compare,
    hasCode: hasCode
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.SparkCalc = api;
})(typeof window !== "undefined" ? window : this);
