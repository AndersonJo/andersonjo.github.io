/*
 * Tests for assets/calc/spark/calc.js.  Run:  node --test calc/_tests/
 * (calc/_tests is not published: Jekyll skips folders that start with "_".)
 *
 * Hand-checked worked examples:
 *  [Cloudera] Sandy Ryza, "How-to: Tune Your Apache Spark Jobs (Part 2)", 2015
 *             https://www.cloudera.com/blog/technical/how-to-tune-your-apache-spark-jobs-part-2.html
 *             6 nodes x 16 cores x 64 GB, NodeManager 63 GB / 15 vcores
 *             -> --num-executors 17 --executor-cores 5 --executor-memory 19G
 *  [AWS]      "Best practices for successfully managing memory for Apache Spark applications on Amazon EMR", 2019
 *             https://web.archive.org/web/20221226191857/https://aws.amazon.com/blogs/big-data/best-practices-for-successfully-managing-memory-for-apache-spark-applications-on-amazon-emr/
 *             19 x r5.12xlarge (48 vCPU, 384 GB), 1 core + 1 GB reserved, 5 cores per executor
 *             -> 9 executors per node, 170 executors, default.parallelism 1700, 42 GB per executor container
 *  [EMR BP]   AWS EMR best practices, Spark performance (r4.8xlarge, YARN 241664 MB, 4 cores per executor)
 *             https://aws.github.io/aws-emr-best-practices/docs/bestpractices/Applications/Spark/performance
 *             -> 8 executors per node, 30208 MB per container, overhead factor 0.1875
 */
"use strict";
var test = require("node:test");
var assert = require("node:assert/strict");
var path = require("path");
var C = require(path.join(__dirname, "../../assets/calc/spark/calc.js"));
var D = require(path.join(__dirname, "../../assets/calc/spark/data.json"));

function node(id) { var n = C.byId(D.nodes, id); assert.ok(n, "node " + id); return n; }
var BASE = {
  dataGB: 500, format: "parquet", workload: "etl", lang: "jvm", mode: "nodes", nodes: 10, targetMin: 30,
  spotPct: 0, cores: 0, rate: 0, startupMin: null, runsPerMonth: 30, resultMB: 0, shuffleGB: 0, dbuTier: "premium"
};
function plan(o) {
  var q = {}, k;
  for (k in BASE) q[k] = BASE[k];
  for (k in o) q[k] = o[k];
  return C.plan(q, D);
}
function codes(r) { return r.warnings.map(function (w) { return w.code; }); }
function conf(r, k) { for (var i = 0; i < r.conf.length; i++) if (r.conf[i].k === k) return r.conf[i].v; return undefined; }
function near(a, b, tol, msg) { assert.ok(Math.abs(a - b) <= tol, (msg || "") + " " + a + " vs " + b); }

// ---------------------------------------------------------------- documented Spark behaviour
test("memory strings use Spark's MiB/GiB suffixes", function () {
  assert.equal(C.sparkMem(19456), "19g");
  assert.equal(C.sparkMem(1824), "1824m");
  assert.equal(C.sparkMem(1024), "1g");
});

test("memoryOverhead = max(384 MiB, factor x heap)", function () {
  assert.equal(C.overheadFor(1024, 0.10), 384);
  assert.equal(C.overheadFor(19456, 0.10), 1945);
  assert.equal(C.overheadFor(14 * 1024, 0.40), 5734);
});

test("Kubernetes non-JVM (PySpark) uses the 0.40 overhead factor, JVM 0.10", function () {
  var py = plan({ platform: "k8s", node: node("m6i.4xlarge"), lang: "python" });
  var jvm = plan({ platform: "k8s", node: node("m6i.4xlarge"), lang: "jvm" });
  assert.equal(py.executor.overheadFactor, 0.40);
  assert.equal(jvm.executor.overheadFactor, 0.10);
  assert.equal(py.executor.overheadMiB, Math.floor(py.executor.heapMiB * 0.40));
});

test("EMR uses its own 0.1875 overhead factor and the EMR YARN memory table", function () {
  var r = plan({ platform: "emr", node: node("m5.4xlarge") });
  assert.equal(r.executor.overheadFactor, 0.1875);
  assert.equal(r.node.memMiB, 57344);          // emr-hadoop-task-config.html, m5.4xlarge
  assert.equal(r.node.source, "emr_table");
  assert.equal(r.executor.containerMiB, r.executor.heapMiB + r.executor.overheadMiB); // EMR min allocation is 1 MB
});

test("PySpark on YARN raises the overhead to 0.20 (our rule)", function () {
  var r = plan({ platform: "yarn", node: node("m6i.4xlarge"), lang: "python" });
  assert.equal(r.executor.overheadFactor, 0.20);
  assert.ok(codes(r).indexOf("python_overhead") >= 0);
});

test("unified memory = (heap - 300 MiB) x 0.6, storage half of it", function () {
  var r = plan({ platform: "yarn", node: { id: "custom", vcpu: 16, mem_gib: 64, hour: 1 }, nodes: 6 });
  var e = r.executor;
  near(e.unifiedMiB, (e.heapMiB - 300) * 0.6, 1e-9);
  near(e.storageMiB, e.unifiedMiB * 0.5, 1e-9);
  near(e.userMiB, (e.heapMiB - 300) * 0.4, 1e-9);
});

// ---------------------------------------------------------------- worked examples (hand-checked)
test("[Cloudera] 6 x 16 cores x 64 GB -> 17 executors x 5 cores x 19g", function () {
  var r = plan({ platform: "yarn", node: { id: "custom", vcpu: 16, mem_gib: 64, hour: 1 }, nodes: 6 });
  assert.equal(r.node.memMiB, 63 * 1024);     // 64 GB - 1 GB
  assert.equal(r.node.cores, 15);             // 16 - 1
  assert.equal(r.executor.perNode, 3);
  assert.equal(r.executor.cores, 5);
  assert.equal(C.sparkMem(r.executor.heapMiB), "19g");
  assert.equal(r.cluster.executors, 17);      // the driver (AM) takes one executor's room
  // by hand: 63 GiB / 3 = 21 GiB = 21504 MiB; 21504 / 1.10 = 19549 -> 19g; 19456 + 1945 = 21401 -> rounds to 21504
  assert.equal(r.executor.containerMiB, 21504);
});

test("[AWS] 19 x 48 vCPU / 384 GB, 5 cores -> 9 per node, 170 executors, parallelism 1700", function () {
  var r = plan({ platform: "yarn", node: { id: "custom", vcpu: 48, mem_gib: 384, hour: 1 }, nodes: 19, cores: 5 });
  assert.equal(r.node.cores, 47);
  assert.equal(r.executor.perNode, 9);
  assert.equal(r.cluster.executors, 170);
  assert.equal(r.partitions.parallelism, 1700);
  // AWS: 383 GB / 9 = 42 GB per executor, split 37g heap + 5g overhead (90/10 of the container).
  // We use Spark's own rule (overhead = 10% of the heap) and YARN's 1 GiB rounding: 38g + 3891m = 42 GiB container.
  assert.equal(r.executor.containerMiB, 42 * 1024);
  assert.equal(C.sparkMem(r.executor.heapMiB), "38g");
  assert.ok(codes(r).indexOf("heap_gt31") >= 0);
});

test("[EMR BP] r4.8xlarge, YARN 241664 MB, 4 cores -> 8 executors of <= 30208 MB", function () {
  var r4 = { id: "r4.8xlarge", cloud: "aws", vcpu: 32, mem_gib: 244, hour: 2.128, emr_hour: 0.27, emr_yarn_mb: 241664 };
  var r = plan({ platform: "emr", node: r4, cores: 4 });
  assert.equal(r.executor.perNode, 8);
  assert.ok(r.executor.containerMiB <= 30208);
  near(r.executor.heapMiB, 30208 / 1.1875, 256, "heap");   // 25438 by the guide's own formula
});

// ---------------------------------------------------------------- node shapes and edge cases
test("tiny node (2 vCPU / 2 GiB) still gets an executor, with a small-heap warning", function () {
  var r = plan({ platform: "yarn", node: { id: "custom", vcpu: 2, mem_gib: 2, hour: 0.05 }, nodes: 3 });
  assert.ok(r.ok);
  assert.ok(r.executor.heapMiB >= 450);
  assert.ok(codes(r).indexOf("heap_small") >= 0);
});

test("node too small for any executor is an error, not a silent number", function () {
  var r = plan({ platform: "yarn", node: { id: "custom", vcpu: 1, mem_gib: 1, hour: 0.01 }, nodes: 3 });
  assert.equal(r.ok, false);
  assert.ok(codes(r).indexOf("node_too_small") >= 0);
});

test("huge node keeps every heap under 32 GiB (compressed oops)", function () {
  ["r5.16xlarge", "m5.24xlarge", "r5.24xlarge", "i4i.16xlarge"].forEach(function (id) {
    var r = plan({ platform: "emr", node: node(id) });
    assert.ok(r.executor.heapMiB <= 31 * 1024, id + " heap " + r.executor.heapMiB);
    assert.ok(r.executor.perNode >= 8, id);
  });
});

test("memory-optimised vs compute-optimised: c6i warns on memory per core for joins, r6i does not", function () {
  var c = plan({ platform: "emr", node: node("c6i.4xlarge"), workload: "join" });
  var m = plan({ platform: "emr", node: node("r6i.4xlarge"), workload: "join" });
  assert.ok(codes(c).indexOf("mem_per_core_low") >= 0);
  assert.equal(codes(m).indexOf("mem_per_core_low"), -1);
  assert.ok(m.executor.execPerCoreMiB > 3 * c.executor.execPerCoreMiB);
});

test("executor cores never exceed 5 unless forced, and forcing 8 warns", function () {
  D.nodes.forEach(function (n) {
    if (n.cloud !== "aws") return;
    var r = plan({ platform: "emr", node: n });
    assert.ok(r.executor.cores <= 5, n.id);
  });
  var f = plan({ platform: "emr", node: node("m6i.4xlarge"), cores: 8 });
  assert.equal(f.executor.cores, 8);
  assert.ok(codes(f).indexOf("cores_gt5") >= 0);
});

test("1-node EMR cluster: driver on the primary, all executors stay", function () {
  var r = plan({ platform: "emr", node: node("m6i.2xlarge"), nodes: 1 });
  assert.equal(r.cluster.workers, 1);
  assert.equal(r.cluster.executors, r.executor.perNode);
  assert.ok(codes(r).indexOf("single_node") >= 0);
});

test("1-node Kubernetes cluster too small for driver + executor is reported", function () {
  var r = plan({ platform: "k8s", node: node("m6i.xlarge"), nodes: 1, workload: "join" });
  assert.equal(r.ok, false);
  assert.ok(codes(r).indexOf("no_room_for_executors") >= 0);
});

test("Kubernetes vs YARN on the same node: K8s keeps the GKE reservation, YARN the 1 core + 1 GB", function () {
  var k = plan({ platform: "k8s", node: node("m6i.4xlarge") });
  var y = plan({ platform: "yarn", node: node("m6i.4xlarge") });
  // GKE: 25% of 4 + 20% of 4 + 10% of 8 + 6% of 48 GiB = 5.48 GiB = 5611.52 MiB, + 100 MiB eviction
  assert.equal(k.node.k8s.reservedMiB, Math.round(5.48 * 1024));
  assert.equal(k.node.memMiB, 65536 - Math.round(5.48 * 1024) - 100 - 512);
  assert.equal(y.node.memMiB, 65536 - 1024);
  assert.ok(conf(k, "spark.dynamicAllocation.shuffleTracking.enabled") === "true");
  assert.ok(conf(y, "spark.shuffle.service.enabled") === "true");
  assert.equal(conf(k, "spark.kubernetes.executor.request.cores"), String(k.executor.cores));
});

test("GKE CPU reservation: 6% + 1% + 2 x 0.5% + 0.25% per core above 4", function () {
  near(C.k8sReserved(16384, 4).cpu, 0.08, 1e-9);
  near(C.k8sReserved(65536, 16).cpu, 0.08 + 12 * 0.0025, 1e-9);
});

test("Databricks: one executor per worker using every core (platform fixed), info not warning", function () {
  var r = plan({ platform: "databricks", node: node("m5.4xlarge") });
  assert.equal(r.executor.perNode, 1);
  assert.equal(r.executor.cores, 16);
  var w = r.warnings.filter(function (x) { return x.code === "cores_gt5"; })[0];
  assert.equal(w.level, "info");
  assert.equal(conf(r, "spark.executor.memory"), undefined);
});

// ---------------------------------------------------------------- partitions
test("shuffle partitions: >= 2 x cores, a multiple of total cores, <= 128 MiB each", function () {
  [5, 500, 20000].forEach(function (gb) {
    var r = plan({ platform: "emr", node: node("m6i.4xlarge"), dataGB: gb, workload: "join" });
    var p = r.partitions;
    assert.ok(p.shuffle >= 2 * r.cluster.cores, gb);
    assert.equal(p.shuffle % r.cluster.cores, 0, gb);
    assert.ok(p.perShuffleBytes <= 128 * C.MIB, gb);
  });
});

test("small input: Spark shrinks the file split below 128 MiB to keep every core busy", function () {
  var r = plan({ platform: "emr", node: node("m6i.4xlarge"), dataGB: 1 });
  var p = r.partitions;
  // maxSplitBytes = min(128 MiB, max(4 MiB, 1e9 / parallelism))
  assert.equal(p.splitBytes, Math.min(128 * C.MIB, Math.max(4 * C.MIB, 1e9 / p.parallelism)));
  assert.ok(p.splitBytes < 128 * C.MIB);
  assert.equal(p.input, Math.ceil(1e9 / p.splitBytes));
});

test("gzip text is not splittable: warning and no input partition estimate", function () {
  var r = plan({ platform: "emr", node: node("m6i.2xlarge"), format: "csv_gz" });
  assert.ok(codes(r).indexOf("not_splittable") >= 0);
  assert.equal(r.partitions.input, null);
});

test("a measured shuffle size replaces the estimate", function () {
  var r = plan({ platform: "emr", node: node("m6i.2xlarge"), shuffleGB: 100, nodes: 4 });
  assert.equal(r.data.shuffleBytes, 100e9);
  var raw = Math.ceil(100e9 / (128 * C.MIB));
  assert.equal(r.partitions.shuffle, Math.ceil(raw / r.cluster.cores) * r.cluster.cores);
});

test("huge input raises maxPartitionBytes and flags the partition count", function () {
  var r = plan({ platform: "emr", node: node("m6i.4xlarge"), dataGB: 20000, nodes: 50 });
  assert.ok(r.partitions.input > 100000);
  assert.equal(conf(r, "spark.sql.files.maxPartitionBytes"), "512m");
});

// ---------------------------------------------------------------- driver, streaming, caching
test("collecting 3 GB to the driver raises maxResultSize and the driver heap", function () {
  var r = plan({ platform: "emr", node: node("r6i.4xlarge"), resultMB: 3000 });
  assert.ok(r.driver.maxResultMiB >= 3000 * 1e6 / C.MIB * 1.5);
  assert.ok(r.driver.memMiB >= r.driver.maxResultMiB * 2);
  assert.ok(conf(r, "spark.driver.maxResultSize"));
  assert.ok(codes(r).indexOf("driver_collect") >= 0);
});

test("streaming: no dynamic allocation, fixed instances, and a warning when the cluster cannot keep up", function () {
  var ok = plan({ platform: "emr", node: node("m6i.2xlarge"), workload: "stream", dataGB: 50, mode: "runtime" });
  assert.equal(conf(ok, "spark.dynamicAllocation.enabled"), "false");
  assert.equal(conf(ok, "spark.executor.instances"), String(ok.cluster.executors));
  assert.ok(ok.stream.utilization <= 1);
  var behind = plan({ platform: "emr", node: node("m6i.xlarge"), workload: "stream", dataGB: 2000, nodes: 1 });
  assert.ok(codes(behind).indexOf("stream_behind") >= 0);
  assert.equal(behind.cost.perRun, null);
  near(behind.cost.perMonth, behind.cost.perHour * 730, 1e-9);
});

test("ML / caching: Kryo, and a spill warning when the decoded data exceeds unified memory", function () {
  var r = plan({ platform: "emr", node: node("m6i.2xlarge"), workload: "ml", dataGB: 2000, nodes: 4 });
  assert.equal(conf(r, "spark.serializer"), "org.apache.spark.serializer.KryoSerializer");
  assert.ok(codes(r).indexOf("cache_spill") >= 0);
});

// ---------------------------------------------------------------- sizing modes
test("target runtime picks the smallest node count that meets it", function () {
  var r = plan({ platform: "emr", node: node("m6i.4xlarge"), mode: "runtime", targetMin: 20, dataGB: 2000, workload: "join" });
  assert.ok(r.runtime.seconds <= 20 * 60);
  var fewer = plan({ platform: "emr", node: node("m6i.4xlarge"), nodes: r.cluster.workers - 1, dataGB: 2000, workload: "join" });
  assert.ok(fewer.runtime.seconds > 20 * 60);
});

test("target runtime for ML also grows the cluster until the cache fits", function () {
  var r = plan({ platform: "emr", node: node("r6i.4xlarge"), mode: "runtime", targetMin: 600, dataGB: 500, workload: "ml" });
  assert.ok(r.cluster.unifiedMiB * C.MIB >= r.data.memBytes);
  assert.equal(codes(r).indexOf("cache_spill"), -1);
});

// ---------------------------------------------------------------- cost
test("EMR cost: (workers + primary) x (EC2 + EMR fee); spot discounts only the workers' EC2 part", function () {
  var n = node("m5.xlarge");
  var od = plan({ platform: "emr", node: n, nodes: 4, spotPct: 0 });
  near(od.cost.perHour, 5 * (0.192 + 0.048), 1e-9);
  var sp = plan({ platform: "emr", node: n, nodes: 4, spotPct: 100 });
  near(sp.cost.perHour, 4 * n.spot_hour + 1 * 0.192 + 5 * 0.048, 1e-9);
});

test("Dataproc fee = $0.01 per vCPU-hour on every node incl. master", function () {
  var n = node("n2-standard-16");
  var r = plan({ platform: "dataproc", node: n, nodes: 3 });
  near(r.cost.perHour, 4 * n.hour + 4 * 16 * 0.01, 1e-9);
});

test("Databricks cost = instances + DBU/h x $/DBU on driver and workers", function () {
  var n = node("m5.2xlarge");
  var r = plan({ platform: "databricks", node: n, nodes: 5 });
  assert.equal(n.dbu_hour, 1.37);
  near(r.cost.perHour, 6 * n.hour + 6 * 1.37 * 0.15, 1e-9);
});

test("EMR Serverless cost = (workers + driver) x (4 vCPU + 16 GB) at the per-unit rates", function () {
  var r = plan({ platform: "emr_serverless", node: null, nodes: 10, dataGB: 100 });
  near(r.cost.perHour, 11 * (4 * 0.052624 + 16 * 0.0057785), 1e-9);
  assert.equal(r.executor.heapMiB, 14 * 1024);
});

test("per run = hourly x (runtime + startup), with a 1-minute minimum; per month = per run x runs", function () {
  var r = plan({ platform: "emr", node: node("m6i.2xlarge"), dataGB: 0.001, runsPerMonth: 10, startupMin: 0 });
  near(r.cost.perRun, r.cost.perHour / 60, 1e-9);
  near(r.cost.perMonth, r.cost.perRun * 10, 1e-9);
});

// ---------------------------------------------------------------- outputs
test("spark-submit and spark-defaults.conf carry every computed setting", function () {
  var r = plan({ platform: "emr", node: node("m6i.2xlarge"), workload: "join" });
  var s = C.submitCommand(Object.assign({}, BASE, { platform: "emr" }), r);
  assert.ok(s.indexOf("--executor-memory " + C.sparkMem(r.executor.heapMiB)) > 0);
  assert.ok(s.indexOf("--conf spark.sql.shuffle.partitions=" + r.partitions.shuffle) > 0);
  assert.ok(s.indexOf("--deploy-mode client") > 0);
  var d = C.defaultsConf({}, r).split("\n");
  assert.equal(d.length, r.conf.length);
});

test("node memory bar adds up to the node's RAM", function () {
  ["emr", "k8s", "yarn", "dataproc", "databricks"].forEach(function (p) {
    var n = p === "dataproc" ? node("n2-standard-16") : node("m6i.4xlarge");
    var r = plan({ platform: p, node: n });
    var L = C.nodeLayout(r), sum = 0;
    L.parts.forEach(function (x) { sum += x.mib; });
    near(sum, n.mem_gib * 1024, 1, p);
  });
});

test("comparison lists same-size families on the same cloud, cheapest first, incl. the current one", function () {
  var inp = Object.assign({}, BASE, { platform: "emr", node: node("m6i.4xlarge") });
  var r = C.plan(inp, D);
  var rows = C.compare(inp, D, r);
  assert.ok(rows.length >= 10);
  assert.ok(rows.some(function (x) { return x.current; }));
  for (var i = 1; i < rows.length; i++) assert.ok(rows[i].perMonth >= rows[i - 1].perMonth);
  rows.forEach(function (x) { assert.equal(x.node.vcpu, 16); assert.equal(x.node.cloud, "aws"); });
});

// ---------------------------------------------------------------- data file
test("price data: every row priced, sourced and dated", function () {
  assert.match(D.updated, /^\d{4}-\d{2}-\d{2}$/);
  D.nodes.forEach(function (n) {
    assert.ok(n.hour > 0 && n.vcpu > 0 && n.mem_gib > 0, n.id);
    assert.ok(D.row_sources[n.src], n.id);
    D.row_sources[n.src].forEach(function (k) { assert.ok(D.sources[k], k); });
    if (n.cloud === "aws") assert.ok(n.emr_hour > 0, n.id);
  });
});
