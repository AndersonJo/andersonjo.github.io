/* Spark calculator page UI. Needs common.js (window.CalcUI), calc.js (window.SparkCalc), window.SPARK_CFG = { dataUrl }. */
(function () {
  "use strict";
  var U = window.CalcUI, C = window.SparkCalc, CFG = window.SPARK_CFG || {};
  var $ = U.$, esc = U.esc, L = U.LANG;
  var DATA = null;

  // ------------------------------------------------------------------ strings
  var T = {
    en: {
      platform: { emr: "Amazon EMR on EC2 (YARN)", emr_serverless: "Amazon EMR Serverless", databricks: "Databricks (classic jobs compute)", dataproc: "Google Cloud Dataproc (YARN)", yarn: "Self-managed YARN / Hadoop", k8s: "Spark on Kubernetes (EKS, GKE, AKS)" },
      workload: { etl: "ETL: scan, filter, write", join: "Wide joins / shuffle-heavy", agg: "Aggregation / group by", ml: "ML / caching (iterative)", stream: "Structured Streaming" },
      format: { parquet: "Parquet (snappy / zstd)", orc: "ORC", avro: "Avro", csv: "CSV (uncompressed)", csv_gz: "CSV .gz (not splittable)", json: "JSON lines", json_gz: "JSON .gz (not splittable)" },
      lang: { jvm: "Scala / Java / SQL", python: "PySpark (Python UDFs, pandas)" },
      kind: { general: "general purpose", memory: "memory optimised", compute: "compute optimised", storage: "storage optimised" },
      cloud: { aws: "AWS", gcp: "Google Cloud", azure: "Azure" },
      custom: "Type cores and memory", customGroup: "Other",
      dataLabel: "Input data size (GB, as stored)", dataLabelStream: "Data ingested per hour (GB)",
      nodesLabel: "Worker nodes", workersLabel: "Executors (workers)",
      cards: {
        perNode: "Executors per node", cores: "spark.executor.cores", mem: "spark.executor.memory", oh: "memoryOverhead",
        total: "Total executors", runtime: "Runtime (estimate)", perRun: "Cost per run (estimate)", perMonth: "Cost per month (estimate)",
        perHour: "Cost per hour", workers: "Worker nodes", streamUse: "Cluster load (estimate)"
      },
      sub: {
        perNode: function (r) { return r.executor.cores * r.executor.perNode + " of " + r.node.vcpu + " vCPU used"; },
        total: function (r) { return r.cluster.cores + " cores on " + r.cluster.workers + " worker" + (r.cluster.workers > 1 ? "s" : ""); },
        container: function (mib) { return "container " + U.gib(mib); },
        runs: function (n) { return n + " runs / month"; },
        stream: "24/7, " + 730 + " h / month"
      },
      msg: {
        node_too_small: function () { return "This node is too small for any Spark executor after the OS and daemons take their share. Pick a bigger node."; },
        no_room_for_executors: function (p) { return "With " + p.workers + " node(s), the driver takes all the room an executor needs. Add a node or use a bigger one."; },
        driver_capped: function (p) { return "The driver would want " + U.gib(p.want) + " but one node only fits " + U.gib(p.got) + ". It is capped; use a bigger primary/driver node if the driver is busy."; },
        driver_collect: function (p) { return "Collecting about " + U.num(p.mb) + " MB to the driver. spark.driver.maxResultSize is raised to " + C.sparkMem(p.maxResult) + " and the driver heap grown to match. Prefer writing results to storage over collect() / toPandas() on big data."; },
        cores_gt5: function (p) { return p.cores + " cores per executor. Above about 5 concurrent tasks per executor, HDFS/S3 client throughput and GC pauses get worse; most guides stay at 4-5."; },
        heap_gt31: function (p) { return "Executor heap is " + U.gib(p.heap) + ". Above ~32 GiB the JVM turns off compressed object pointers, so a 36 GiB heap holds less than a 31 GiB one, and full GCs get longer. Prefer more, smaller executors."; },
        one_big_executor: function (p) { return "One executor with " + p.cores + " cores per node. A single large JVM per node is slower to GC and wastes the node if it fails; split it."; },
        heap_small: function (p) { return "Executor heap is only " + U.gib(p.heap) + ". After the 300 MiB reserve there is little left for tasks; use a bigger node."; },
        mem_per_core_low: function (p) { return "Only about " + U.num(p.mib) + " MiB of execution memory per running task. Joins and aggregations will spill to disk. A memory-optimised node (r / highmem / E series) fixes this."; },
        not_splittable: function () { return "Gzip text is not splittable: each file becomes one task no matter how big it is. Many ~128 MB files, or Parquet, parallelise far better."; },
        partitions_many: function (p) { return U.num(p.n) + " shuffle partitions. Task scheduling and the driver's map-status memory grow with this; check the shuffle size or accept bigger (256 MiB) partitions."; },
        input_partitions_many: function (p) { return "About " + U.num(p.n) + " input splits at 128 MiB. spark.sql.files.maxPartitionBytes is raised to 512m so the scan has fewer, larger tasks."; },
        default_200_too_few: function (p) { return "With Spark's default of 200 shuffle partitions each would be about " + U.bytes(p.size) + ", which spills and can run out of memory. The value below fixes that."; },
        cache_spill: function (p) { return "The decoded data (" + U.bytes(p.need) + ") is larger than the cluster's unified memory (" + U.bytes(p.have) + "). Cached partitions will be evicted or go to disk; add nodes or use memory-optimised nodes."; },
        single_node: function () { return "One worker node: fine for small jobs, but there is no spare capacity if the node is lost."; },
        too_many_nodes: function (p) { return "Over " + U.num(p.n) + " nodes; the calculator stops here. Check the inputs or the throughput assumption."; },
        spot_streaming: function () { return "Spot nodes on a streaming job mean restarts from checkpoint when nodes are reclaimed. Keep streaming on on-demand capacity."; },
        spot_shuffle: function (p) { return p.pct + "% spot on a shuffle-heavy job: a reclaimed node loses its shuffle files and stages re-run. On EMR keep core nodes on-demand and use spot for task nodes; on Kubernetes the decommission settings below migrate shuffle blocks."; },
        python_overhead: function (p) { return "PySpark: Python worker processes live outside the JVM heap, in memoryOverhead. The overhead factor used here is " + p.factor + "."; },
        price_missing: function (p) { return "Part of the price is not published for this node type (" + p.what + "), so the cost is incomplete."; },
        yarn_shuffle_service: function () { return "Self-managed YARN: dynamic allocation needs the external shuffle service (spark_shuffle aux-service in yarn-site.xml on every NodeManager)."; },
        emr_yarn_estimated: function () { return "This instance is not in EMR's published YARN memory table; YARN memory is estimated from a same-size m5."; },
        stream_behind: function (p) { return "The input rate needs about " + p.need + " cores (with 2x headroom) but the cluster has " + p.have + ". Batches will fall behind."; }
      },
      levels: { error: "Error", warn: "Check", info: "Note" },
      why: {
        executor_cores: "Tasks that run at once in one executor. 4-5 keeps I/O throughput and GC healthy.",
        executor_memory: "JVM heap per executor, from the node memory left after the OS/daemons, split across executors.",
        executor_overhead: "Off-heap room per executor: JVM internals, network buffers, Python workers. Written out so the container size is exact.",
        driver_memory: "Driver heap. Grows for broadcast joins, ML, many tasks, or collect().",
        driver_cores: "Driver threads (cluster mode). Only used where the driver runs as a container/pod.",
        driver_overhead: "Off-heap room for the driver container.",
        max_result: "Upper limit on the serialized size of results sent back to the driver.",
        k8s_request_cores: "CPU request of each executor pod; matches executor.cores.",
        da: "Release idle executors, ask for more when tasks queue up.",
        da_min: "Spark's default floor.",
        da_initial: "Start at full size so the first stage does not wait for ramp-up.",
        da_max: "All executors that fit on the chosen nodes.",
        da_tracking: "Kubernetes has no external shuffle service; shuffle tracking keeps executors holding shuffle data alive.",
        shuffle_service: "Needed for dynamic allocation on YARN unless shuffle tracking is used.",
        da_off_stream: "Classic dynamic allocation does not suit long-running streaming queries.",
        instances: "Fixed executor count for the streaming query.",
        parallelism: "2 x total executor cores. Used by RDD operations only.",
        shuffle_partitions: "Shuffle size / 128 MiB, at least 2 x cores, rounded up to a multiple of the cores so the last wave is full.",
        shuffle_partitions_stream: "2 x cores. Stored in the checkpoint: it cannot change after the query first runs.",
        aqe: "Adaptive Query Execution. Default since Spark 3.2; written out for older or overridden setups.",
        aqe_coalesce: "Merge small shuffle partitions after each stage.",
        aqe_parallelism_first: "With true (default), AQE ignores the advisory size and only keeps partitions above 1 MB. False makes it honour the size below.",
        aqe_advisory: "Target partition size after coalescing, matched to the 128 MiB used above.",
        aqe_skew: "Split skewed partitions in sort-merge and shuffled-hash joins.",
        max_partition_bytes: "Fewer, larger input splits when the input is very large.",
        kryo: "Faster, smaller serialization for cached RDDs and ML.",
        decommission: "Graceful decommission: migrate shuffle and cached blocks off nodes that are being reclaimed (Spark 3.1+)."
      },
      layout: { os: "OS + Hadoop daemons", kube: "kube-reserved + eviction", daemon: "DaemonSets (logging, CNI)", heap: "executor heap", overhead: "memoryOverhead", unused: "unused", platform: "Databricks services + OS", reserved: "reserved (300 MiB)", user: "user memory (40%)", exec: "execution", storage: "storage (evictable)" },
      cost: {
        workers: "Worker instances", master: "Primary / master node", driver_node: "Driver node", emr_fee: "EMR fee", dataproc_fee: "Dataproc fee", dbu: "Databricks DBUs",
        serverless_vcpu: "vCPU-hours", serverless_mem: "GB-hours", serverless_disk: "Shuffle disk beyond 20 GB",
        od: "All on-demand", chosen: "Your spot share", spot: "All workers on spot"
      },
      th: { setting: "Setting", value: "Value", def: "Apache Spark default", why: "Why", item: "Item", qty: "Qty", unit: "Unit $/h", hour: "$/hour",
        variant: "Pricing", perHour: "$/hour", perRun: "Per run", perMonth: "Per month",
        node: "Node type", kind: "Type", workers: "Workers", execs: "Executors", heap: "Heap × per node", runtime: "Runtime", flags: "Notes" },
      h: { warnings: "Checks", layout: "Memory of one worker node", execLayout: "Inside one executor heap", settings: "Settings", submit: "spark-submit", defaults: "spark-defaults.conf", dbxConf: "Cluster Spark config (Databricks)", serverless: "EMR Serverless job run", cost: "Cost (estimate)", compare: "Same job on other node types" },
      layoutNote: function (r) {
        if (r.scheduler === "databricks") return "Databricks sets the executor heap itself and does not publish the share. The bar uses our estimate of 75% of node RAM; check the Environment tab of the Spark UI for the real spark.executor.memory.";
        if (r.scheduler === "serverless") return "One EMR Serverless worker (4 vCPU / 16 GB, the default size) runs one executor: 14g heap plus 10% overhead.";
        var src = { emr_table: "YARN memory from EMR's published per-instance table.", emr_estimate: "YARN memory estimated (instance not in EMR's table).", fraction: "YARN gets about 75% of VM memory on Dataproc.", fixed: "1 vCPU and 1 GB are kept for the OS and Hadoop daemons." }[r.node.source] || "Node allocatable after the GKE-style reservation and DaemonSets.";
        return src + " " + r.executor.perNode + " executor(s) of " + U.gib(r.executor.containerMiB) + " each.";
      },
      compareNote: "Same input, same runtime as your current setup, node count re-sized per type. Assumes every family processes the same MB per core per second; newer generations (m7i, m8g ...) are usually faster, so their real cost is lower than shown.",
      flagLowMem: "low memory per task", flagSpill: "cache will spill", current: "current",
      perRunStream: "always on",
      dbuNote: "DBU price: Jobs Compute, Premium tier.",
      dbuNoteEnt: "DBU price: Jobs Compute, Enterprise tier.",
      spotSnap: "Spot prices are a snapshot and change hourly.",
      spotEst: "No spot price for a typed-in node: assumed 60% off.",
      startup: function (m) { return "Includes " + m + " min of cluster start-up billed per run."; },
      serverlessWorker: "EMR Serverless sizes workers per executor (default 4 vCPU / 16 GB).",
      loading: "Loading…", loadFail: "Could not load the price data: ",
      copy: ["Copy", "Copied"], copyLink: ["Copy link", "Copied"],
      nodeOpt: function (n) { return n.id + " · " + n.vcpu + " vCPU · " + U.num(n.mem_gib) + " GiB · $" + n.hour.toFixed(n.hour < 1 ? 3 : 2) + "/h"; },
      counts: function (d) { return d.nodes.length + " node types · prices as of " + d.updated + " · AWS us-east-1, GCP us-central1, Azure East US · all costs are estimates"; }
    },
    ko: {
      platform: { emr: "Amazon EMR on EC2 (YARN)", emr_serverless: "Amazon EMR Serverless", databricks: "Databricks (classic jobs compute)", dataproc: "Google Cloud Dataproc (YARN)", yarn: "직접 운영하는 YARN / Hadoop", k8s: "Spark on Kubernetes (EKS, GKE, AKS)" },
      workload: { etl: "ETL: scan, filter, write", join: "큰 join / shuffle 많음", agg: "Aggregation / group by", ml: "ML / caching (반복 계산)", stream: "Structured Streaming" },
      format: { parquet: "Parquet (snappy / zstd)", orc: "ORC", avro: "Avro", csv: "CSV (압축 없음)", csv_gz: "CSV .gz (split 안 됨)", json: "JSON lines", json_gz: "JSON .gz (split 안 됨)" },
      lang: { jvm: "Scala / Java / SQL", python: "PySpark (Python UDF, pandas)" },
      kind: { general: "general purpose", memory: "memory optimised", compute: "compute optimised", storage: "storage optimised" },
      cloud: { aws: "AWS", gcp: "Google Cloud", azure: "Azure" },
      custom: "core와 memory 직접 입력", customGroup: "기타",
      dataLabel: "입력 데이터 크기 (GB, 저장된 크기)", dataLabelStream: "시간당 들어오는 데이터 (GB)",
      nodesLabel: "Worker node 수", workersLabel: "Executor(worker) 수",
      cards: {
        perNode: "Node당 executor", cores: "spark.executor.cores", mem: "spark.executor.memory", oh: "memoryOverhead",
        total: "전체 executor", runtime: "실행 시간 (추정)", perRun: "1회 비용 (추정)", perMonth: "월 비용 (추정)",
        perHour: "시간당 비용", workers: "Worker node", streamUse: "Cluster 부하 (추정)"
      },
      sub: {
        perNode: function (r) { return r.node.vcpu + " vCPU 중 " + r.executor.cores * r.executor.perNode + "개 사용"; },
        total: function (r) { return "worker " + r.cluster.workers + "대, core " + r.cluster.cores + "개"; },
        container: function (mib) { return "container " + U.gib(mib); },
        runs: function (n) { return "한 달 " + n + "회"; },
        stream: "24시간, 한 달 730시간"
      },
      msg: {
        node_too_small: function () { return "OS와 daemon 몫을 빼면 executor를 하나도 못 띄우는 node다. 더 큰 node를 고르면 된다."; },
        no_room_for_executors: function (p) { return "Node " + p.workers + "대로는 driver가 executor 자리를 다 차지한다. node를 늘리거나 더 큰 node를 쓰면 된다."; },
        driver_capped: function (p) { return "Driver는 " + U.gib(p.want) + "가 필요하지만 node 하나에 " + U.gib(p.got) + "까지만 들어간다. 그 값으로 줄였다. driver 일이 많으면 primary/driver node를 더 큰 것으로."; },
        driver_collect: function (p) { return "Driver로 약 " + U.num(p.mb) + " MB를 가져온다. spark.driver.maxResultSize를 " + C.sparkMem(p.maxResult) + "로 올리고 driver heap도 맞춰 늘렸다. 큰 데이터는 collect() / toPandas() 대신 저장소에 쓰는 편이 안전하다."; },
        cores_gt5: function (p) { return "Executor당 core " + p.cores + "개. 한 executor에서 동시에 도는 task가 5개를 넘으면 HDFS/S3 처리량과 GC가 나빠진다. 보통 4~5개로 맞춘다."; },
        heap_gt31: function (p) { return "Executor heap이 " + U.gib(p.heap) + "다. 32 GiB를 넘으면 JVM이 compressed oops를 끄기 때문에 36 GiB heap이 31 GiB보다 덜 담고 full GC도 길어진다. executor를 더 작게 여러 개로."; },
        one_big_executor: function (p) { return "Node마다 core " + p.cores + "개짜리 executor 하나. 큰 JVM 하나는 GC가 느리고, 죽으면 node 전체가 논다. 나누는 게 낫다."; },
        heap_small: function (p) { return "Executor heap이 " + U.gib(p.heap) + "뿐이다. 300 MiB reserve를 빼면 task가 쓸 몫이 거의 없다. 더 큰 node를 쓰면 된다."; },
        mem_per_core_low: function (p) { return "동시에 도는 task 하나당 execution memory가 약 " + U.num(p.mib) + " MiB다. join과 aggregation이 disk로 spill한다. memory optimised node(r / highmem / E 시리즈)로 바꾸면 풀린다."; },
        not_splittable: function () { return "Gzip 텍스트는 split이 안 된다. 파일 하나가 크기와 상관없이 task 하나가 된다. 128 MB 안팎 파일 여러 개나 Parquet가 훨씬 잘 나뉜다."; },
        partitions_many: function (p) { return "Shuffle partition이 " + U.num(p.n) + "개다. task scheduling과 driver의 map status 메모리가 같이 커진다. shuffle 크기를 확인하거나 partition을 256 MiB로 키우는 것도 방법이다."; },
        input_partitions_many: function (p) { return "128 MiB 기준 입력 split이 약 " + U.num(p.n) + "개다. spark.sql.files.maxPartitionBytes를 512m로 올려 scan task 수를 줄였다."; },
        default_200_too_few: function (p) { return "Spark 기본값 200개로 두면 shuffle partition 하나가 약 " + U.bytes(p.size) + "가 되어 spill이나 OOM이 난다. 아래 값으로 바로잡았다."; },
        cache_spill: function (p) { return "Decode한 데이터(" + U.bytes(p.need) + ")가 cluster의 unified memory(" + U.bytes(p.have) + ")보다 크다. cache한 partition이 밀려나거나 disk로 간다. node를 늘리거나 memory optimised node로."; },
        single_node: function () { return "Worker node 1대. 작은 job에는 괜찮지만 node가 죽으면 대신할 자리가 없다."; },
        too_many_nodes: function (p) { return U.num(p.n) + "대를 넘어서 계산을 멈췄다. 입력값이나 처리량 가정을 확인해 보면 된다."; },
        spot_streaming: function () { return "Streaming job을 spot에 두면 node가 회수될 때마다 checkpoint에서 다시 시작한다. streaming은 on-demand에 두는 편이 낫다."; },
        spot_shuffle: function (p) { return "Shuffle이 많은 job에 spot " + p.pct + "%. node가 회수되면 shuffle 파일이 사라져 stage를 다시 돈다. EMR은 core node를 on-demand로, spot은 task node에만. Kubernetes는 아래 decommission 설정이 shuffle block을 옮겨 준다."; },
        python_overhead: function (p) { return "PySpark: Python worker 프로세스는 JVM heap 밖, memoryOverhead 안에서 돈다. 여기서는 overhead factor를 " + p.factor + "로 잡았다."; },
        price_missing: function (p) { return "이 node type은 가격 일부(" + p.what + ")가 공개돼 있지 않아 비용이 빠져 있다."; },
        yarn_shuffle_service: function () { return "직접 운영하는 YARN: dynamic allocation을 쓰려면 모든 NodeManager의 yarn-site.xml에 external shuffle service(spark_shuffle aux-service)를 켜야 한다."; },
        emr_yarn_estimated: function () { return "EMR이 공개한 YARN memory 표에 없는 instance라서 같은 크기 m5 비율로 추정했다."; },
        stream_behind: function (p) { return "들어오는 속도를 따라가려면 core가 약 " + p.need + "개(여유 2배) 필요한데 cluster에는 " + p.have + "개뿐이다. batch가 밀린다."; }
      },
      levels: { error: "오류", warn: "확인", info: "참고" },
      why: {
        executor_cores: "한 executor에서 동시에 도는 task 수. 4~5개가 I/O 처리량과 GC 모두에 무난하다.",
        executor_memory: "Executor당 JVM heap. OS/daemon 몫을 뺀 node memory를 executor 수로 나눈 값.",
        executor_overhead: "Executor당 heap 밖 메모리: JVM 내부, network buffer, Python worker. container 크기가 정확하도록 직접 적었다.",
        driver_memory: "Driver heap. broadcast join, ML, task가 많을 때, collect()를 할 때 커져야 한다.",
        driver_cores: "Driver thread 수 (cluster mode). driver가 container/pod로 뜰 때만 쓰인다.",
        driver_overhead: "Driver container의 heap 밖 메모리.",
        max_result: "Driver로 돌려받는 결과의 serialize 크기 상한.",
        k8s_request_cores: "Executor pod의 CPU request. executor.cores와 같게.",
        da: "놀고 있는 executor는 반납하고, task가 밀리면 더 받는다.",
        da_min: "Spark 기본 하한.",
        da_initial: "처음부터 최대로 띄워 첫 stage가 늘어나기를 기다리지 않게.",
        da_max: "고른 node에 들어가는 executor 전부.",
        da_tracking: "Kubernetes에는 external shuffle service가 없다. shuffle tracking이 shuffle 데이터를 가진 executor를 살려 둔다.",
        shuffle_service: "Shuffle tracking을 안 쓰면 YARN에서 dynamic allocation에 필요하다.",
        da_off_stream: "오래 도는 streaming query에는 기존 dynamic allocation이 맞지 않는다.",
        instances: "Streaming query의 고정 executor 수.",
        parallelism: "전체 executor core × 2. RDD 연산에만 쓰인다.",
        shuffle_partitions: "Shuffle 크기 ÷ 128 MiB, 최소 core × 2, 마지막 wave가 꽉 차도록 core 수의 배수로 올림.",
        shuffle_partitions_stream: "Core × 2. checkpoint에 저장되어 query를 처음 돌린 뒤에는 바꿀 수 없다.",
        aqe: "Adaptive Query Execution. Spark 3.2부터 기본값이지만 옛 버전이나 덮어쓴 설정을 위해 적었다.",
        aqe_coalesce: "Stage가 끝날 때마다 작은 shuffle partition을 합친다.",
        aqe_parallelism_first: "기본값 true면 AQE가 advisory 크기를 무시하고 1 MB 이상만 맞춘다. false여야 아래 크기를 따른다.",
        aqe_advisory: "합친 뒤의 목표 partition 크기. 위에서 쓴 128 MiB와 맞췄다.",
        aqe_skew: "Sort-merge / shuffled-hash join에서 쏠린 partition을 나눈다.",
        max_partition_bytes: "입력이 아주 클 때 split을 더 크게, 더 적게.",
        kryo: "Cache한 RDD와 ML에서 더 빠르고 작은 serialization.",
        decommission: "회수되는 node의 shuffle·cache block을 다른 곳으로 옮기는 graceful decommission (Spark 3.1+)."
      },
      layout: { os: "OS + Hadoop daemon", kube: "kube-reserved + eviction", daemon: "DaemonSet (logging, CNI)", heap: "executor heap", overhead: "memoryOverhead", unused: "남는 몫", platform: "Databricks 서비스 + OS", reserved: "reserved (300 MiB)", user: "user memory (40%)", exec: "execution", storage: "storage (밀려날 수 있음)" },
      cost: {
        workers: "Worker instance", master: "Primary / master node", driver_node: "Driver node", emr_fee: "EMR 요금", dataproc_fee: "Dataproc 요금", dbu: "Databricks DBU",
        serverless_vcpu: "vCPU-hour", serverless_mem: "GB-hour", serverless_disk: "20 GB를 넘는 shuffle disk",
        od: "전부 on-demand", chosen: "고른 spot 비율", spot: "worker 전부 spot"
      },
      th: { setting: "설정", value: "값", def: "Apache Spark 기본값", why: "이유", item: "항목", qty: "수량", unit: "단가 $/h", hour: "$/hour",
        variant: "가격 조건", perHour: "$/hour", perRun: "1회", perMonth: "월",
        node: "Node type", kind: "종류", workers: "Worker", execs: "Executor", heap: "Heap × node당 개수", runtime: "실행 시간", flags: "참고" },
      h: { warnings: "확인할 것", layout: "Worker node 하나의 memory", execLayout: "Executor heap 하나의 안쪽", settings: "설정값", submit: "spark-submit", defaults: "spark-defaults.conf", dbxConf: "Cluster Spark config (Databricks)", serverless: "EMR Serverless job 실행", cost: "비용 (추정)", compare: "같은 job을 다른 node type으로" },
      layoutNote: function (r) {
        if (r.scheduler === "databricks") return "Databricks는 executor heap을 직접 정하고 비율을 공개하지 않는다. 막대는 node RAM의 75%로 잡은 추정이다. 실제 spark.executor.memory는 Spark UI의 Environment 탭에서 확인하면 된다.";
        if (r.scheduler === "serverless") return "EMR Serverless worker 하나(기본 4 vCPU / 16 GB)에 executor 하나: heap 14g + overhead 10%.";
        var src = { emr_table: "YARN memory는 EMR이 공개한 instance별 표의 값.", emr_estimate: "YARN memory는 추정값(EMR 표에 없는 instance).", fraction: "Dataproc에서 YARN은 VM memory의 약 75%를 받는다.", fixed: "OS와 Hadoop daemon 몫으로 1 vCPU, 1 GB를 남겼다." }[r.node.source] || "GKE 방식 reservation과 DaemonSet을 뺀 node allocatable.";
        return src + " " + U.gib(r.executor.containerMiB) + "짜리 executor " + r.executor.perNode + "개.";
      },
      compareNote: "입력과 실행 시간은 지금 설정과 같게 두고, node 수만 type별로 다시 맞췄다. 모든 family가 core당 같은 속도로 처리한다고 가정했다. 새 세대(m7i, m8g 등)는 보통 더 빨라서 실제 비용은 표보다 낮다.",
      flagLowMem: "task당 memory 부족", flagSpill: "cache가 spill", current: "지금 설정",
      perRunStream: "상시 실행",
      dbuNote: "DBU 단가: Jobs Compute, Premium tier.",
      dbuNoteEnt: "DBU 단가: Jobs Compute, Enterprise tier.",
      spotSnap: "Spot 가격은 시점 snapshot이고 매시간 바뀐다.",
      spotEst: "직접 입력한 node는 spot 가격이 없어 60% 할인으로 가정했다.",
      startup: function (m) { return "매 실행마다 cluster 시작 " + m + "분이 과금된다고 넣었다."; },
      serverlessWorker: "EMR Serverless는 executor마다 worker를 하나씩 잡는다 (기본 4 vCPU / 16 GB).",
      loading: "불러오는 중…", loadFail: "가격 데이터를 불러오지 못했다: ",
      copy: ["복사", "복사됨"], copyLink: ["링크 복사", "복사됨"],
      nodeOpt: function (n) { return n.id + " · " + n.vcpu + " vCPU · " + U.num(n.mem_gib) + " GiB · $" + n.hour.toFixed(n.hour < 1 ? 3 : 2) + "/h"; },
      counts: function (d) { return "Node type " + d.nodes.length + "종 · 가격 기준일 " + d.updated + " · AWS us-east-1, GCP us-central1, Azure East US · 비용은 모두 추정"; }
    }
  }[L];

  // ------------------------------------------------------------------ state
  var PLATS = ["emr", "emr_serverless", "databricks", "dataproc", "yarn", "k8s"];
  var schema = {
    p: { def: "emr", values: PLATS },
    n: { def: "m6i.4xlarge" },
    vc: { def: 16, type: "int", min: 1, max: 448, when: function (s) { return s.n === "custom"; } },
    mg: { def: 64, type: "num", min: 1, max: 24576, when: function (s) { return s.n === "custom"; } },
    hr: { def: 0.768, type: "num", min: 0, max: 1000, when: function (s) { return s.n === "custom"; } },
    d: { def: 500, type: "num", min: 0, max: 1e7 },
    f: { def: "parquet", values: ["parquet", "orc", "avro", "csv", "csv_gz", "json", "json_gz"] },
    w: { def: "join", values: ["etl", "join", "agg", "ml", "stream"] },
    l: { def: "jvm", values: ["jvm", "python"] },
    m: { def: "nodes", values: ["nodes", "runtime"] },
    nn: { def: 10, type: "int", min: 1, max: 2000 },
    t: { def: 30, type: "num", min: 1, max: 10080 },
    s: { def: 0, type: "int", min: 0, max: 100 },
    rm: { def: 30, type: "int", min: 0, max: 100000 },
    c: { def: 0, type: "int", min: 0, max: 64 },
    r: { def: 0, type: "num", min: 0, max: 100000 },
    su: { def: -1, type: "num", min: -1, max: 600 },
    res: { def: 0, type: "num", min: 0, max: 1e6 },
    sh: { def: 0, type: "num", min: 0, max: 1e8 },
    tier: { def: "premium", values: ["premium", "enterprise"] }
  };
  var url = new U.UrlState(schema);
  var st = null;

  function platformClouds(p) { return C.PLATFORMS[p].clouds; }
  function allowsCustom(p) { return !platformClouds(p); }

  function nodesFor(p) {
    var clouds = platformClouds(p), out = [];
    for (var i = 0; i < DATA.nodes.length; i++) {
      var n = DATA.nodes[i];
      if (clouds && clouds.indexOf(n.cloud) < 0) continue;
      if (p === "databricks" && n.dbu_hour == null) continue;
      out.push(n);
    }
    return out;
  }

  function normalize() {
    if (st.p === "emr_serverless") return;
    var list = nodesFor(st.p);
    if (st.n === "custom" && allowsCustom(st.p)) return;
    if (!C.byId(list, st.n)) {
      // keep the size, change the cloud's default
      var fallback = { emr: "m6i.4xlarge", databricks: "m6i.4xlarge", dataproc: "n2-standard-16", yarn: "m6i.4xlarge", k8s: "m6i.4xlarge" }[st.p];
      st.n = C.byId(list, fallback) ? fallback : list[0].id;
    }
  }

  function currentNode() {
    if (st.p === "emr_serverless") return null;
    if (st.n === "custom") return { id: "custom", cloud: null, vcpu: st.vc, mem_gib: st.mg, hour: st.hr };
    return C.byId(DATA.nodes, st.n);
  }

  function input() {
    return {
      platform: st.p, node: currentNode(), dataGB: st.d, format: st.f, workload: st.w, lang: st.l,
      mode: st.m, nodes: st.nn, targetMin: st.t, spotPct: st.s, cores: st.c, rate: st.r,
      startupMin: st.su >= 0 ? st.su : null, runsPerMonth: st.rm, resultMB: st.res, shuffleGB: st.sh, dbuTier: st.tier
    };
  }

  // ------------------------------------------------------------------ form
  function options(sel, pairs, value) {
    var h = "";
    for (var i = 0; i < pairs.length; i++) h += '<option value="' + esc(pairs[i][0]) + '">' + esc(pairs[i][1]) + "</option>";
    sel.innerHTML = h;
    if (value != null) sel.value = value;
  }
  function mapPairs(obj) { var a = [], k; for (k in obj) a.push([k, obj[k]]); return a; }

  function fillNodes() {
    var sel = $("sp-node"), list = nodesFor(st.p), html = "", last = null, i;
    var groups = {};
    var order = [];
    for (i = 0; i < list.length; i++) {
      var n = list[i], g = T.cloud[n.cloud] + " · " + T.kind[n.kind];
      if (!groups[g]) { groups[g] = []; order.push(g); }
      groups[g].push(n);
    }
    for (i = 0; i < order.length; i++) {
      html += '<optgroup label="' + esc(order[i]) + '">';
      var arr = groups[order[i]];
      for (var j = 0; j < arr.length; j++) html += '<option value="' + esc(arr[j].id) + '">' + esc(T.nodeOpt(arr[j])) + "</option>";
      html += "</optgroup>";
    }
    if (allowsCustom(st.p)) html += '<optgroup label="' + esc(T.customGroup) + '"><option value="custom">' + esc(T.custom) + "</option></optgroup>";
    sel.innerHTML = html;
    sel.value = st.n;
    last = null;
  }

  function syncForm() {
    $("sp-platform").value = st.p;
    fillNodes();
    var serverless = st.p === "emr_serverless";
    $("sp-node-field").hidden = serverless;
    $("sp-worker-note").hidden = !serverless;
    var custom = st.n === "custom" && !serverless;
    ["sp-vc-field", "sp-mg-field", "sp-hr-field"].forEach(function (id) { $(id).hidden = !custom; });
    $("sp-vc").value = st.vc; $("sp-mg").value = st.mg; $("sp-hr").value = st.hr;
    $("sp-data").value = st.d;
    $("sp-data-label").textContent = st.w === "stream" ? T.dataLabelStream : T.dataLabel;
    $("sp-format").value = st.f;
    $("sp-workload").value = st.w;
    $("sp-lang").value = st.l;
    var modeNodes = document.querySelector('input[name="sp-mode"][value="nodes"]');
    var modeRt = document.querySelector('input[name="sp-mode"][value="runtime"]');
    modeNodes.checked = st.m === "nodes"; modeRt.checked = st.m === "runtime";
    $("sp-nodes-field").hidden = st.m !== "nodes";
    $("sp-target-field").hidden = st.m !== "runtime" || st.w === "stream";
    $("sp-nodes-label").textContent = serverless ? T.workersLabel : T.nodesLabel;
    $("sp-nodes").value = st.nn; $("sp-target").value = st.t;
    $("sp-spot").value = st.s; $("sp-spot-out").textContent = st.s + "%";
    $("sp-spot-field").hidden = serverless;
    $("sp-runs").value = st.rm;
    $("sp-runs-field").hidden = st.w === "stream";
    $("sp-cores").value = st.c || "";
    $("sp-rate").value = st.r || "";
    $("sp-rate").placeholder = String(C.RULES.workloads[st.w].rate);
    $("sp-startup").value = st.su >= 0 ? st.su : "";
    $("sp-startup").placeholder = String(C.PLATFORMS[st.p].startupMin);
    $("sp-collect").value = st.res || "";
    $("sp-shuffle").value = st.sh || "";
    $("sp-tier").value = st.tier;
    $("sp-tier-field").hidden = st.p !== "databricks";
    $("sp-cores-field").hidden = st.p === "databricks" || serverless;
  }

  // ------------------------------------------------------------------ render
  function card(k, v, s, hl) {
    return '<div class="calc-card' + (hl ? " hl" : "") + '"><div class="k">' + k + '</div><div class="v">' + v + "</div>" + (s ? '<div class="s">' + s + "</div>" : "") + "</div>";
  }

  var FILL = { os: "fill-n1", kube: "fill-n1", daemon: "fill-n2", heap: "fill-s1", overhead: "fill-s2", unused: "fill-empty", platform: "fill-n2", reserved: "fill-n1", user: "fill-s3", exec: "fill-s1", storage: "fill-s1-soft" };
  var DARK_TEXT = { unused: 1, daemon: 1, platform: 1, overhead: 1, storage: 1, user: 1 };

  function bar(parts, total, label) {
    var h = '<div class="calc-bar" role="img" aria-label="' + esc(label) + '">', leg = '<ul class="calc-legend">', i;
    for (i = 0; i < parts.length; i++) {
      var p = parts[i], pct = p.mib / total * 100;
      if (p.mib <= 0) continue;
      var name = T.layout[p.kind] + (p.n > 1 ? " × " + p.n : "");
      h += '<div class="calc-seg-b ' + FILL[p.kind] + (DARK_TEXT[p.kind] ? " dark-text" : "") + '" style="flex:' + pct.toFixed(3) + ' 0 0" title="' + esc(name + " " + U.gib(p.mib)) + '">' +
        (pct >= 11 ? "<span>" + U.gib(p.mib) + "</span>" : "") + "</div>";
      leg += '<li><i class="calc-dot ' + FILL[p.kind] + '"></i>' + esc(name) + ' <span class="muted">' + U.gib(p.mib) + "</span></li>";
    }
    return h + "</div>" + leg + "</ul>";
  }

  function codeBlock(id, title, text) {
    return '<div class="calc-code"><div class="calc-code-h"><span>' + esc(title) + '</span><button type="button" class="calc-btn" data-copy-target="' + id + '">' + T.copy[0] + '</button></div><pre id="' + id + '">' + esc(text) + "</pre></div>";
  }

  function render() {
    normalize();
    syncForm();
    var inp = input(), r = C.plan(inp, DATA), h = "", i;
    var shareUrl = url.write(st);
    $("sp-share-url").value = shareUrl;

    // ---- messages first when the plan failed
    var msgs = "";
    var order = { error: 0, warn: 1, info: 2 };
    var ws = r.warnings.slice().sort(function (a, b) { return order[a.level] - order[b.level]; });
    for (i = 0; i < ws.length; i++) {
      var w = ws[i], fn = T.msg[w.code];
      if (!fn) continue;
      msgs += '<li class="calc-msg calc-msg-' + w.level + '"><b>' + T.levels[w.level] + "</b>" + esc(fn(w.p)) + "</li>";
    }
    if (!r.ok) {
      $("sp-result").innerHTML = '<ul class="calc-msgs">' + msgs + "</ul>";
      $("sp-after").hidden = true;
      return;
    }
    $("sp-after").hidden = false;
    var ex = r.executor, cl = r.cluster, cs = r.cost;

    // ---- headline cards
    h += '<div class="calc-cards">';
    h += card(T.cards.perNode, ex.perNode, esc(T.sub.perNode(r)));
    h += card(T.cards.cores, ex.cores, "");
    h += card(T.cards.mem, ex.platformSet ? "≈ " + C.sparkMem(ex.heapMiB) : C.sparkMem(ex.heapMiB), ex.platformSet ? "Databricks" : esc(T.sub.container(ex.containerMiB)));
    h += card(T.cards.oh, ex.platformSet ? "–" : C.sparkMem(ex.overheadMiB), ex.platformSet ? "" : "factor " + ex.overheadFactor);
    h += card(T.cards.total, U.num(cl.executors), esc(T.sub.total(r)));
    if (r.runtime.streaming) {
      h += card(T.cards.streamUse, U.num(Math.min(999, r.stream.utilization * 100)) + "%", esc(T.sub.stream));
      h += card(T.cards.perHour, U.money(cs.perHour), "");
    } else {
      h += card(T.cards.runtime, U.duration(r.runtime.seconds), st.m === "runtime" ? "≤ " + U.duration(st.t * 60) : "");
      h += card(T.cards.perRun, U.money(cs.perRun), U.money(cs.perHour) + "/h", true);
    }
    h += card(T.cards.perMonth, U.money(cs.perMonth), r.runtime.streaming ? "" : esc(T.sub.runs(cs.runsPerMonth)), r.runtime.streaming);
    h += "</div>";

    if (msgs) h += '<h3 class="sr-only">' + T.h.warnings + '</h3><ul class="calc-msgs">' + msgs + "</ul>";

    // ---- node layout
    var lay = C.nodeLayout(r);
    var nodeName = r.scheduler === "serverless" ? "EMR Serverless worker" : (inp.node.id === "custom" ? inp.node.vcpu + " vCPU / " + inp.node.mem_gib + " GiB" : inp.node.id);
    h += '<div class="calc-panel"><div class="calc-panel-h"><h3>' + T.h.layout + '</h3><span class="muted">' + esc(nodeName) + " · " + U.gib(lay.totalMiB) + "</span></div>";
    h += bar(lay.parts, lay.totalMiB, T.h.layout);
    h += '<p class="calc-sub">' + esc(T.layoutNote(r)) + "</p>";
    // executor inside
    var unified = ex.unifiedMiB;
    var inner = [
      { kind: "reserved", mib: ex.reservedMiB },
      { kind: "user", mib: ex.userMiB },
      { kind: "exec", mib: unified - ex.storageMiB },
      { kind: "storage", mib: ex.storageMiB }
    ];
    h += '<h3 style="margin-top:18px">' + T.h.execLayout + ' <span class="muted" style="font-weight:400">' + C.sparkMem(ex.heapMiB) + "</span></h3>";
    h += bar(inner, ex.heapMiB, T.h.execLayout);
    h += '<p class="calc-sub">spark.memory.fraction 0.6 · storageFraction 0.5 · ' + (L === "ko" ? "task 하나당 execution+storage 약 " : "per running task about ") + U.gib(ex.execPerCoreMiB, 2) + "</p>";
    h += "</div>";

    // ---- settings table
    h += '<div class="calc-panel"><h3>' + T.h.settings + '</h3><div class="calc-table-wrap"><table class="calc-table stack"><thead><tr><th>' + T.th.setting + "</th><th>" + T.th.value + "</th><th>" + T.th.def + "</th><th>" + T.th.why + "</th></tr></thead><tbody>";
    for (i = 0; i < r.conf.length; i++) {
      var c = r.conf[i];
      h += "<tr><td><code>" + esc(c.k) + "</code></td><td><code>" + esc(c.v) + '</code></td><td class="def">' + esc(c.d == null ? "–" : c.d) + '</td><td class="why">' + esc(T.why[c.why] || "") + "</td></tr>";
    }
    h += "</tbody></table></div>";
    var p = r.partitions;
    h += '<p class="calc-sub">';
    if (!r.runtime.streaming) {
      h += (L === "ko" ? "Shuffle 추정 " : "Estimated shuffle ") + U.bytes(r.data.shuffleBytes) + (r.data.shuffleMeasured ? (L === "ko" ? " (입력값)" : " (your number)") : "") +
        " → " + U.num(p.shuffle) + " × " + U.bytes(p.perShuffleBytes) + " · " + U.num(p.waves, 1) + (L === "ko" ? " wave" : " waves");
      if (p.input != null) h += " · " + (L === "ko" ? "입력 split " : "input splits ") + U.num(p.input) + " × " + U.bytes(p.splitBytes);
    }
    h += "</p></div>";

    // ---- code blocks
    var cmd = C.submitCommand(inp, r);
    h += '<div class="calc-panel">';
    if (r.scheduler === "databricks") {
      h += codeBlock("sp-code-submit", T.h.dbxConf, cmd);
    } else if (r.scheduler === "serverless") {
      h += codeBlock("sp-code-submit", T.h.serverless, cmd);
      h += codeBlock("sp-code-defaults", T.h.defaults, C.defaultsConf(inp, r));
    } else {
      h += codeBlock("sp-code-submit", T.h.submit, cmd);
      h += codeBlock("sp-code-defaults", T.h.defaults, C.defaultsConf(inp, r));
    }
    h += "</div>";

    // ---- cost
    h += '<div class="calc-panel"><h3>' + T.h.cost + "</h3>";
    h += '<div class="calc-table-wrap"><table class="calc-table"><thead><tr><th>' + T.th.item + '</th><th class="n">' + T.th.qty + '</th><th class="n">' + T.th.unit + '</th><th class="n">' + T.th.hour + "</th></tr></thead><tbody>";
    for (i = 0; i < cs.items.length; i++) {
      var it = cs.items[i];
      var unitDigits = it.unit < 0.01 ? 6 : 4;
      h += "<tr><td>" + esc(T.cost[it.kind]) + (it.kind === "workers" && it.spotShare > 0 ? ' <span class="muted">(' + Math.round(it.spotShare * 100) + "% spot)</span>" : "") +
        '</td><td class="n">' + U.num(it.qty, 2) + '</td><td class="n">$' + it.unit.toFixed(unitDigits) + '</td><td class="n">' + U.money(it.hour) + "</td></tr>";
    }
    h += '<tr><td><b>' + T.cards.perHour + '</b></td><td></td><td></td><td class="n"><b>' + U.money(cs.perHour) + "</b></td></tr>";
    h += "</tbody></table></div>";
    if (cs.spotApplies) {
      h += '<div class="calc-table-wrap" style="margin-top:12px"><table class="calc-table"><thead><tr><th>' + T.th.variant + '</th><th class="n">' + T.th.perHour + '</th><th class="n">' + T.th.perRun + '</th><th class="n">' + T.th.perMonth + "</th></tr></thead><tbody>";
      for (i = 0; i < cs.variants.length; i++) {
        var v = cs.variants[i];
        if (v.key === "chosen" && (st.s === 0 || st.s === 100)) continue;
        h += "<tr" + ((v.key === "chosen" || (v.key === "od" && st.s === 0) || (v.key === "spot" && st.s === 100)) ? ' class="is-current"' : "") + "><td>" + esc(T.cost[v.key]) + (v.key === "chosen" ? " (" + st.s + "%)" : "") +
          '</td><td class="n">' + U.money(v.perHour) + '</td><td class="n">' + (r.runtime.streaming ? T.perRunStream : U.money(v.perRun)) + '</td><td class="n">' + U.money(v.perMonth) + "</td></tr>";
      }
      h += "</tbody></table></div>";
    }
    var notes = [];
    if (!r.runtime.streaming) notes.push(T.startup(r.runtime.startupMin));
    if (st.p === "databricks") notes.push(st.tier === "enterprise" ? T.dbuNoteEnt : T.dbuNote);
    if (cs.spotApplies) notes.push(cs.spotEstimated ? T.spotEst : T.spotSnap);
    if (st.p === "emr_serverless") notes.push(T.serverlessWorker);
    h += '<p class="calc-sub">' + esc(notes.join(" ")) + "</p>";
    h += "</div>";

    // ---- comparison
    var rows = C.compare(inp, DATA, r);
    if (rows.length > 1) {
      h += '<div class="calc-panel"><h3>' + T.h.compare + '</h3><div class="calc-table-wrap"><table class="calc-table"><thead><tr><th>' + T.th.node + "</th><th>" + T.th.kind + '</th><th class="n">' + T.th.workers + '</th><th class="n">' + T.th.heap +
        '</th><th class="n">' + (r.runtime.streaming ? T.th.perHour : T.th.perRun) + '</th><th class="n">' + T.th.perMonth + "</th><th>" + T.th.flags + "</th></tr></thead><tbody>";
      var shown = 0;
      for (i = 0; i < rows.length && shown < 12; i++) {
        var row = rows[i], flags = [];
        if (row.current) flags.push(T.current);
        if (row.lowMem) flags.push(T.flagLowMem);
        if (row.cacheSpill) flags.push(T.flagSpill);
        h += "<tr" + (row.current ? ' class="is-current"' : "") + '><td><button type="button" class="calc-linkbtn" data-node="' + esc(row.node.id) + '">' + esc(row.node.id) + "</button></td><td class=\"nw\">" + esc(T.kind[row.node.kind]) +
          '</td><td class="n">' + row.workers + '</td><td class="n">' + C.sparkMem(row.heapMiB) + " × " + row.perNode + '</td><td class="n">' + U.money(r.runtime.streaming ? row.perHour : row.perRun) + '</td><td class="n">' + U.money(row.perMonth) + '</td><td class="muted">' + esc(flags.join(", ")) + "</td></tr>";
        shown++;
      }
      h += '</tbody></table></div><p class="calc-sub">' + esc(T.compareNote) + "</p></div>";
    }

    $("sp-result").innerHTML = h;
    U.bindCopyButtons($("sp-result"));
  }

  // ------------------------------------------------------------------ events
  function numVal(id, def) { var v = parseFloat($(id).value); return isFinite(v) ? v : def; }

  function bind() {
    function on(id, ev, fn) { $(id).addEventListener(ev, function () { fn.call(this); render(); }); }
    on("sp-platform", "change", function () { st.p = this.value; });
    on("sp-node", "change", function () { st.n = this.value; });
    on("sp-vc", "input", function () { var v = parseInt(this.value, 10); if (v >= 1 && v <= 448) st.vc = v; });
    on("sp-mg", "input", function () { var v = parseFloat(this.value); if (v >= 1 && v <= 24576) st.mg = v; });
    on("sp-hr", "input", function () { var v = parseFloat(this.value); if (v >= 0) st.hr = v; });
    on("sp-data", "input", function () { var v = parseFloat(this.value); if (v >= 0) st.d = v; });
    on("sp-format", "change", function () { st.f = this.value; });
    on("sp-workload", "change", function () { st.w = this.value; });
    on("sp-lang", "change", function () { st.l = this.value; });
    var radios = document.querySelectorAll('input[name="sp-mode"]');
    for (var i = 0; i < radios.length; i++) radios[i].addEventListener("change", function () { st.m = this.value; render(); });
    on("sp-nodes", "input", function () { var v = parseInt(this.value, 10); if (v >= 1 && v <= 2000) st.nn = v; });
    on("sp-target", "input", function () { var v = parseFloat(this.value); if (v >= 1) st.t = v; });
    on("sp-spot", "input", function () { st.s = parseInt(this.value, 10) || 0; });
    on("sp-runs", "input", function () { var v = parseInt(this.value, 10); if (v >= 0) st.rm = v; });
    on("sp-cores", "input", function () { st.c = Math.max(0, parseInt(this.value, 10) || 0); });
    on("sp-rate", "input", function () { st.r = Math.max(0, numVal("sp-rate", 0)); });
    on("sp-startup", "input", function () { st.su = this.value === "" ? -1 : Math.max(0, numVal("sp-startup", 0)); });
    on("sp-collect", "input", function () { st.res = Math.max(0, numVal("sp-collect", 0)); });
    on("sp-shuffle", "input", function () { st.sh = Math.max(0, numVal("sp-shuffle", 0)); });
    on("sp-tier", "change", function () { st.tier = this.value; });
    $("sp-result").addEventListener("click", function (ev) {
      var t = ev.target.closest ? ev.target.closest("[data-node]") : null;
      if (!t) return;
      st.n = t.getAttribute("data-node");
      render();
      $("sp-form").scrollIntoView({ behavior: "smooth", block: "start" });
    });
    $("sp-copy-link").addEventListener("click", function () { U.copy($("sp-share-url").value, this, T.copyLink); });
  }

  function buildStatic() {
    options($("sp-platform"), PLATS.map(function (k) { return [k, T.platform[k]]; }));
    options($("sp-workload"), mapPairs(T.workload));
    options($("sp-format"), mapPairs(T.format));
    options($("sp-lang"), mapPairs(T.lang));
    $("sp-counts").textContent = T.counts(DATA);
  }

  function start(data) {
    DATA = data;
    st = url.read();
    buildStatic();
    bind();
    render();
  }

  $("sp-result").innerHTML = '<p class="muted">' + T.loading + "</p>";
  fetch(CFG.dataUrl).then(function (res) {
    if (!res.ok) throw new Error("HTTP " + res.status);
    return res.json();
  }).then(start).catch(function (e) {
    $("sp-result").innerHTML = '<p class="calc-error">' + esc(T.loadFail + e.message) + "</p>";
  });
})();
