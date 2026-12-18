(() => {
  "use strict";

  const BASE = location.pathname.endsWith("/")
    ? location.pathname
    : location.pathname.replace(/[^/]*$/, "");
  const api = (p) => BASE + p.replace(/^\/+/, "");
  const $ = (id) => document.getElementById(id);

  const CAM_META = [
    { key: "head", label: "HEAD" },
    { key: "left_wrist", label: "LEFT WRIST" },
    { key: "right_wrist", label: "RIGHT WRIST" },
  ];
  const FPS = 25;
  const LANE_LBL_W = 74;

  const S = {
    runs: [],
    baselines: [],
    view: "replay",
    batch: "",
    railFilter: "all",
    cmpBatch: "",
    showBase: true,
    layout: "grid",
    mode: "wall",
    speed: 1,
    activeId: null,
    run: null,
    tl: null,
    tab: "planner",
    selTurn: 1,
    selValen: 0,
    execFilter: "all",
    execQuery: "",
    evKind: "",
    evQuery: "",
    eventsRendered: false,
    playing: false,
    curT: 0,       // seconds in active mode (wall or raw sim)
    rafId: 0,
    lastRaf: 0,
    videos: [],
    lastOvUrl: "",
  };

  function esc(v) {
    return String(v == null ? "" : v)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtS(v, d = 1) {
    return v == null || !isFinite(v) ? "—" : Number(v).toFixed(d) + "s";
  }

  function fmtMs(v) {
    if (v == null || !isFinite(v)) return "—";
    return v >= 1000 ? (v / 1000).toFixed(2) + "s" : Math.round(v) + "ms";
  }

  function fmtBytes(n) {
    if (!n) return "";
    return n >= 1048576 ? (n / 1048576).toFixed(1) + " MB" : (n / 1024).toFixed(1) + " KB";
  }

  function taskKey(r) {
    return r.seed != null ? `${r.task}__s${r.seed}` : r.task;
  }

  function taskLabel(r) {
    return r.seed != null ? `${r.task} s${r.seed}` : r.task;
  }

  function findBaseline(r) {
    return S.baselines.find((b) => taskKey(b) === taskKey(r)) || null;
  }

  function toneClass(t) {
    return t === "fail" ? "bad" : t === "ok" ? "ok" : t === "warn" ? "warn" : "";
  }

  function statusInfo(r) {
    if (r.running) return { cls: "run", dot: "run", text: "RUNNING" };
    if (r.success) return { cls: "ok", dot: "ok", text: "SUCCESS" };
    return { cls: "bad", dot: "bad", text: "FAIL" };
  }

  // ---- Theme ----
  function initTheme() {
    const saved = localStorage.getItem("ff_theme") || "light";
    applyTheme(saved);
  }
  function applyTheme(t) {
    document.documentElement.setAttribute("data-theme", t === "dark" ? "dark" : "light");
    $("btnTheme").textContent = t === "dark" ? "☀" : "☾";
    localStorage.setItem("ff_theme", t);
  }

  // ---- Data loading ----
  async function loadRuns(keepActive = true) {
    $("btnRefresh").disabled = true;
    try {
      const res = await fetch(api("api/runs"), { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      S.runs = data.runs || [];
      S.baselines = data.baselines || [];
      const ok = S.runs.filter((r) => r.success).length;
      const runN = S.runs.filter((r) => r.running).length;
      $("topCount").textContent = `${S.runs.length} 组 · ${ok} 成功` + (runN ? ` · ${runN} 运行中` : "");
      syncBatchSelects();
      renderRail();
      renderCompare();
      if (!S.runs.length) {
        S.activeId = null;
        $("emptyState").classList.remove("hidden");
        $("stageWrap").classList.add("hidden");
        return;
      }
      const next = (keepActive && S.activeId && S.runs.some((r) => r.id === S.activeId))
        ? S.activeId
        : (S.runs.find((r) => r.success) || S.runs[0]).id;
      await selectRun(next);
    } catch (err) {
      $("runList").innerHTML = `<div class="empty">加载失败: ${esc(err.message)}</div>`;
    } finally {
      $("btnRefresh").disabled = false;
    }
  }

  function syncBatchSelects() {
    const batches = [...new Set(S.runs.map((r) => r.batch))];
    for (const [id, key] of [["railBatch", "batch"], ["cmpBatch", "cmpBatch"]]) {
      const sel = $(id);
      if (batches.length <= 1) {
        sel.classList.add("hidden");
        S[key] = "";
        continue;
      }
      sel.classList.remove("hidden");
      sel.innerHTML = `<option value="">全部批次 (${batches.length})</option>` +
        batches.map((b) => `<option value="${esc(b)}">${esc(b)}</option>`).join("");
      sel.value = batches.includes(S[key]) ? S[key] : "";
      S[key] = sel.value;
    }
  }

  function renderRail() {
    const list = $("runList");
    const items = S.runs.filter((r) => {
      if (S.batch && r.batch !== S.batch) return false;
      if (S.railFilter === "ok" && !r.success) return false;
      if (S.railFilter === "fail" && (r.success || r.running)) return false;
      return true;
    });
    if (!items.length) {
      list.innerHTML = `<div class="empty">无匹配记录</div>`;
      return;
    }
    const batches = [...new Set(items.map((r) => r.batch))];
    const showGroup = batches.length > 1;
    let html = "";
    let curB = null;
    for (const r of items) {
      if (showGroup && r.batch !== curB) {
        curB = r.batch;
        html += `<div class="rail-group">${esc(curB)}</div>`;
      }
      const st = statusInfo(r);
      const act = r.id === S.activeId ? " active" : "";
      html += `
        <button class="run-item${act}" data-id="${esc(r.id)}">
          <span class="dot ${st.dot}"></span>
          <div class="ri-mid">
            <div class="ri-task">${esc(taskLabel(r))}</div>
            <div class="ri-sub">${esc(r.label)}</div>
          </div>
          <div class="ri-right">
            <div class="ri-time mono">${fmtS(r.wall_s)}</div>
            <div class="ri-meta mono">${r.turns}T${r.has_trace ? '<span class="io-dot" title="含全量 I/O">·IO</span>' : ""}</div>
          </div>
        </button>`;
    }
    list.innerHTML = html;
  }

  async function selectRun(id) {
    stopPlay();
    S.activeId = id;
    renderRail();
    try {
      const res = await fetch(api(`api/run/${encodeURIComponent(id)}`), { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      S.run = data.run;
      S.tl = data.timeline;
      S.curT = 0;
      S.lastOvUrl = "";
      S.selTurn = S.tl.turns.length ? S.tl.turns[0].turn : 0;
      S.selValen = 0;
      S.eventsRendered = false;
      $("emptyState").classList.add("hidden");
      $("stageWrap").classList.remove("hidden");
      renderHeader();
      renderCameras();
      renderGantt();
      renderInspector();
      applyTime(0);
    } catch (err) {
      $("emptyState").textContent = `加载 run 失败: ${err.message}`;
      $("emptyState").classList.remove("hidden");
      $("stageWrap").classList.add("hidden");
    }
  }

  // ---- Header + 5 KPIs + Latency bar ----
  function renderHeader() {
    const r = S.run;
    const st = statusInfo(r);
    const badge = $("rpStatus");
    badge.className = `badge ${st.cls}`;
    badge.textContent = st.text;
    $("rpTitle").textContent = `${taskLabel(r)} · ${r.label}`;

    const tp = $("rpTracePill");
    tp.className = `pill mono ${r.has_trace ? "plan" : ""}`;
    tp.textContent = r.has_trace ? "全量 I/O" : "基础日志";

    const sp = $("rpSpeedup");
    const base = findBaseline(r);
    if (base && r.wall_s > 0 && !r.running) {
      const ratio = base.wall_s / r.wall_s;
      sp.classList.remove("hidden");
      sp.className = `pill mono ${r.success && ratio >= 1 ? "ok" : ""}`;
      sp.textContent = `${ratio.toFixed(2)}× vs 基线`;
      sp.title = `${base.label}: ${fmtS(base.wall_s)}`;
    } else {
      sp.classList.add("hidden");
    }
    $("rpInst").textContent = r.instruction || r.summary_text || "";

    const stepSub = r.progress != null ? `${Math.round(r.progress)}%` : (r.step_limit ? `${Math.round(100 * r.steps / r.step_limit)}%` : "");
    const stepStr = r.step_limit ? `${r.steps} / ${r.step_limit}` : String(r.steps);
    const tok = r.tokens;
    const tokSub = tok && tok.reasoning ? `思考 ${tok.reasoning} tok` : (r.dropped_q ? `丢弃 ${r.dropped_q}` : "");
    const hzStr = r.e2e_hz != null ? `${r.e2e_hz.toFixed(2)}` : "—";
    const mhzSub = r.motion_hz != null ? `motion ${r.motion_hz.toFixed(2)} Hz` : "";
    const ttftMax = r.ttft_max != null ? `max ${fmtMs(r.ttft_max)}` : "";

    $("rpKpis").innerHTML = [
      { l: "墙钟耗时", v: fmtS(r.wall_s, 2), s: r.terminated_by ? `终止: ${r.terminated_by}` : "" },
      { l: "轮次 / 命令", v: `${r.turns}T · ${r.cmds}C`, s: tokSub },
      { l: "仿真步数", v: stepStr, s: stepSub },
      { l: "TTFT p50", v: fmtMs(r.ttft_p50), s: ttftMax },
      { l: "e2e Hz", v: hzStr, s: mhzSub },
    ].map((k) => `
      <div class="kpi">
        <div class="kpi-l">${k.l}</div>
        <div class="kpi-v mono">${esc(k.v)}</div>
        ${k.s ? `<div class="kpi-s mono">${esc(k.s)}</div>` : ""}
      </div>`).join("");

    const segs = latencySegments(r);
    const total = Math.max(r.wall_s || 0.1, segs.reduce((a, b) => a + b.v, 0));
    $("rpLatBar").innerHTML = segs.filter((s) => s.v > 0.02).map((s) =>
      `<div class="lat-seg" style="width:${(100 * s.v / total).toFixed(2)}%;background:var(--${s.c})" title="${s.l}: ${s.v.toFixed(2)}s"></div>`
    ).join("");
    const leg = segs.filter((s) => s.v > 0.02).map((s) =>
      `<span><i class="sw sw-${s.sw}"></i>${s.l} <b class="mono">${s.v.toFixed(1)}s</b></span>`
    );
    if (r.ov_s > 0.05) leg.push(`<span>Overlap <b class="mono">${r.ov_s.toFixed(1)}s</b></span>`);
    if (r.valen_calls > 0) leg.push(`<span>Valen <b class="mono">${r.valen_calls} 次</b></span>`);
    $("rpLatLegend").innerHTML = leg.join("");
  }

  function latencySegments(r) {
    const percep = Number(r.percep_s || 0);
    const planNet = Math.max(0, Number(r.plan_s || 0) - Number(r.ov_s || 0));
    const motion = Number(r.motion_s || 0);
    const valen = Number(r.valen_s || 0);
    const used = percep + planNet + motion + valen;
    const idle = Math.max(0, Number(r.wall_s || 0) - used);
    return [
      { l: "感知", v: percep, c: "percep", sw: "percep" },
      { l: "Plan", v: planNet, c: "plan", sw: "ttft" },
      { l: "Motion", v: motion, c: "motion", sw: "motion" },
      { l: "Valen", v: valen, c: "valen", sw: "valen" },
      { l: "其余", v: idle, c: "idle", sw: "idle" },
    ];
  }

  // ---- Cameras & Overlay ----
  function renderCameras() {
    const stage = $("camStage");
    const hasOv = (S.tl.overlays || []).length > 0;
    const avail = new Set(S.run.videos || []);
    const slots = CAM_META.filter((c) => avail.has(c.key));
    const list = slots.length ? slots : (hasOv ? [] : CAM_META.slice(0, 1));
    const count = list.length + (hasOv ? 1 : 0);
    stage.className = `cam-stage layout-${S.layout} n-${Math.max(1, Math.min(4, count))}`;

    let html = "";
    list.forEach((c, i) => {
      const hero = i === 0 ? " is-hero" : "";
      if (avail.has(c.key)) {
        const src = api(`api/video/${encodeURIComponent(S.run.id)}/${c.key}.mp4`);
        html += `
          <div class="cam-well${hero}">
            <video src="${src}" playsinline muted preload="auto" data-cam="${c.key}"></video>
            <span class="cam-tag">${c.label}</span>
          </div>`;
      } else {
        html += `<div class="cam-well${hero}"><span class="muted small">无视频</span><span class="cam-tag">${c.label}</span></div>`;
      }
    });
    if (hasOv) {
      html += `
        <div class="cam-well is-ov" id="ovWell">
          <img id="ovImg" alt="Overlay" />
          <span class="cam-tag sky" id="ovTag">OVERLAY</span>
          <span class="cam-sub" id="ovSub"></span>
        </div>`;
    }
    stage.innerHTML = html;
    S.videos = [...stage.querySelectorAll("video")];
    S.videos.forEach((v) => v.addEventListener("loadedmetadata", () => syncVideos(currentSimStep()), { once: true }));
    if (hasOv) {
      $("ovImg").addEventListener("click", () => {
        if (S.lastOvUrl) openLightbox(S.lastOvUrl, $("ovSub").textContent);
      });
    }
  }

  // ---- Time mapping & playback ----
  function maxDuration() {
    if (!S.tl) return 0.1;
    if (S.mode === "raw") return Math.max(0.04, (S.tl.total_steps || 1) / FPS);
    return Math.max(0.1, S.tl.wall_s || 0.1);
  }

  function wallToSimStep(wt) {
    const segs = S.tl ? S.tl.step_segs : [];
    let step = 0;
    for (const s of segs) {
      if (wt < s.start) break;
      if (wt >= s.end) { step = s.s1; continue; }
      const f = (wt - s.start) / Math.max(1e-6, s.end - s.start);
      return s.s0 + f * (s.s1 - s.s0);
    }
    return step;
  }

  function simStepToWall(step) {
    const segs = S.tl ? S.tl.step_segs : [];
    if (!segs.length) return 0;
    for (const s of segs) {
      if (step <= s.s0) return s.start;
      if (step <= s.s1) {
        const f = (step - s.s0) / Math.max(1e-6, s.s1 - s.s0);
        return s.start + f * (s.end - s.start);
      }
    }
    return segs[segs.length - 1].end;
  }

  function currentWallT() {
    return S.mode === "wall" ? S.curT : simStepToWall(S.curT * FPS);
  }

  function currentSimStep() {
    return S.mode === "wall" ? wallToSimStep(S.curT) : S.curT * FPS;
  }

  function syncVideos(step) {
    const simT = Math.max(0, step / FPS);
    for (const v of S.videos) {
      if (v.readyState < 1) continue;
      const cap = isFinite(v.duration) && v.duration > 0 ? Math.max(0, v.duration - 0.02) : simT;
      const target = Math.min(cap, simT);
      if (Math.abs(v.currentTime - target) > 0.03) {
        try { v.currentTime = target; } catch (_) {}
      }
    }
  }

  function updateOverlay(wt) {
    const ovs = S.tl && S.tl.overlays ? S.tl.overlays : [];
    if (!ovs.length) return;
    let pick = ovs[0];
    for (const o of ovs) {
      if (o.t <= wt + 0.05) pick = o;
      else break;
    }
    const url = api(pick.url.replace(/^\.\//, ""));
    if (url !== S.lastOvUrl) {
      S.lastOvUrl = url;
      const img = $("ovImg");
      if (img) img.src = url;
    }
    if ($("ovTag")) $("ovTag").textContent = pick.label || "OVERLAY";
    if ($("ovSub")) $("ovSub").textContent = pick.caption || "";
  }

  function updateCaption(wt) {
    const box = $("rpCaption");
    const tl = S.tl;
    const v = tl.valens.find((x) => wt >= x.start && wt <= x.end + 0.08);
    if (v) {
      const sc = v.value != null ? ` ${Number(v.value).toFixed(3)}` : "";
      box.innerHTML = `<span class="pill valen">Valen</span><span class="caption-txt mono">${esc(v.kind)}${sc} · ${esc(v.outcome)} — ${esc(v.command)}</span>`;
      return;
    }
    const ex = tl.execs.find((x) => wt >= x.start && wt <= x.end);
    if (ex) {
      const cls = ex.ok ? (ex.lane === "motion" ? "motion" : "percep") : "bad";
      const lbl = ex.ok ? (ex.lane === "motion" ? "执行" : "感知") : "失败";
      box.innerHTML = `<span class="pill ${cls}">${lbl}</span><span class="caption-txt mono">T${ex.turn} · ${esc(ex.command)}</span>`;
      return;
    }
    const bp = tl.perceps.find((x) => wt >= x.start && wt <= x.end);
    if (bp) {
      box.innerHTML = `<span class="pill percep">感知</span><span class="caption-txt mono">${esc(bp.label)}</span>`;
      return;
    }
    const tr = tl.turns.find((x) => wt >= x.start && wt <= x.stream_end);
    if (tr) {
      const phase = wt <= tr.ttft_end ? "思考 / TTFT" : "流式输出";
      box.innerHTML = `<span class="pill plan">T${tr.turn}</span><span class="caption-txt">${phase}（${fmtMs(tr.ttft_ms)}）</span>`;
      return;
    }
    box.innerHTML = `<span class="muted">${wt >= tl.wall_s - 0.05 ? "回放结束" : "等待中"}</span>`;
  }

  function applyTime(t) {
    if (!S.tl) return;
    const dur = maxDuration();
    S.curT = Math.max(0, Math.min(dur, t));
    const wt = currentWallT();
    const step = currentSimStep();
    $("scrub").value = String(Math.round((S.curT / dur) * 1000));
    $("timecode").textContent = `${S.curT.toFixed(1)} / ${dur.toFixed(1)}s`;
    $("rpStepPill").textContent = `Step ${Math.round(step)} / ${S.tl.total_steps}`;
    const curTr = S.tl.turns.find((x) => wt >= x.start && wt <= x.end + 0.05) ||
      [...S.tl.turns].reverse().find((x) => x.start <= wt);
    $("rpTurnPill").textContent = curTr ? `T${curTr.turn}` : "T—";
    const frac = Math.max(0, Math.min(1, wt / Math.max(0.1, S.tl.wall_s)));
    $("playhead").style.left = `calc(${LANE_LBL_W}px + (100% - ${LANE_LBL_W}px) * ${frac.toFixed(5)})`;
    syncVideos(step);
    updateOverlay(wt);
    updateCaption(wt);
  }

  function seekWall(wt) {
    if (!S.tl) return;
    applyTime(S.mode === "wall" ? wt : wallToSimStep(wt) / FPS);
  }

  function stepBy(delta) {
    stopPlay();
    if (!S.tl) return;
    const next = Math.max(0, Math.min(S.tl.total_steps, Math.round(currentSimStep()) + delta));
    applyTime(S.mode === "wall" ? simStepToWall(next) : next / FPS);
  }

  function jumpTurn(delta) {
    if (!S.tl || !S.tl.turns.length) return;
    const wt = currentWallT();
    const ts = S.tl.turns;
    let idx = ts.findIndex((x) => x.start > wt + 0.15);
    if (delta > 0) idx = idx === -1 ? ts.length - 1 : idx;
    else {
      const cur = idx === -1 ? ts.length - 1 : Math.max(0, idx - 1);
      idx = Math.abs(wt - ts[cur].start) > 0.35 ? cur : Math.max(0, cur - 1);
    }
    seekWall(ts[idx].start);
    S.selTurn = ts[idx].turn;
    renderPlannerTab();
  }

  function togglePlay() {
    if (S.playing) return stopPlay();
    if (!S.tl) return;
    if (S.curT >= maxDuration() - 0.02) applyTime(0);
    S.playing = true;
    S.lastRaf = performance.now();
    $("btnPlay").textContent = "⏸ 暂停";
    const tick = (now) => {
      if (!S.playing) return;
      const dt = Math.min(0.1, (now - S.lastRaf) / 1000) * S.speed;
      S.lastRaf = now;
      if (S.curT + dt >= maxDuration()) {
        applyTime(maxDuration());
        stopPlay();
        return;
      }
      applyTime(S.curT + dt);
      S.rafId = requestAnimationFrame(tick);
    };
    S.rafId = requestAnimationFrame(tick);
  }

  function stopPlay() {
    S.playing = false;
    if (S.rafId) cancelAnimationFrame(S.rafId);
    S.rafId = 0;
    $("btnPlay").textContent = "▶ 播放";
  }

  // ---- Gantt ----
  function renderGantt() {
    const tl = S.tl;
    const W = Math.max(0.1, tl.wall_s);
    const pct = (t) => (100 * Math.max(0, Math.min(W, t)) / W).toFixed(3) + "%";
    const wid = (a, b) => Math.max(0.25, 100 * Math.max(0, b - a) / W).toFixed(3) + "%";

    const step = W <= 20 ? 2 : W <= 60 ? 5 : W <= 180 ? 15 : W <= 400 ? 30 : 60;
    let axis = "";
    for (let t = 0; t <= W; t += step) {
      axis += `<span class="g-tick" style="left:${pct(t)}">${t}s</span>`;
    }
    $("laneAxis").innerHTML = axis;

    $("lanePercep").innerHTML = tl.perceps.map((p) =>
      `<div class="g-bar percep" style="left:${pct(p.start)};width:${wid(p.start, p.end)}"
        data-t="${p.start}" data-tip="${esc(p.label)} · ${fmtMs(p.dur_ms)}">${p.kind === "boot_perc" ? "SAM3" : esc(p.kind)}</div>`
    ).join("");

    let plan = "";
    for (const tr of tl.turns) {
      const tip = `T${tr.turn} · TTFT ${fmtMs(tr.ttft_ms)} · stream ${fmtMs(tr.stream_ms)} · ${tr.cmd_count} cmds`;
      plan += `<div class="g-bar ttft" style="left:${pct(tr.start)};width:${wid(tr.start, tr.ttft_end)}"
        data-t="${tr.start}" data-jump="turn" data-idx="${tr.turn}" data-tip="${esc(tip)}">T${tr.turn}</div>`;
      if (tr.stream_end > tr.ttft_end + 0.02) {
        plan += `<div class="g-bar stream" style="left:${pct(tr.ttft_end)};width:${wid(tr.ttft_end, tr.stream_end)}"
          data-t="${tr.ttft_end}" data-jump="turn" data-idx="${tr.turn}" data-tip="${esc(tip)}"></div>`;
      }
    }
    $("lanePlan").innerHTML = plan;

    $("laneMotion").innerHTML = tl.execs.filter((e) => e.lane === "motion").map((e) => {
      const cls = e.ok ? "motion" : "fail";
      const tip = `T${e.turn} ${e.command} · ${fmtMs(e.dur_ms)} (+${e.steps_delta}s)`;
      return `<div class="g-bar ${cls}" style="left:${pct(e.start)};width:${wid(e.start, e.end)}"
        data-t="${e.start}" data-jump="exec" data-idx="${e.idx}" data-tip="${esc(tip)}">${esc(e.verb)}</div>`;
    }).join("");

    $("laneValen").innerHTML = tl.valens.map((v) => {
      const sc = v.value != null ? ` ${Number(v.value).toFixed(3)}` : "";
      const tip = `#${v.idx + 1} ${v.kind}${sc} · ${v.outcome} · ${fmtMs(v.dur_ms)}`;
      return `<div class="g-bar valen" style="left:${pct(v.start)};width:${wid(v.start, v.end)}"
        data-t="${v.start}" data-jump="valen" data-idx="${v.idx}" data-tip="${esc(tip)}"></div>`;
    }).join("");
  }

  // ---- Inspector ----
  function renderInspector() {
    const tl = S.tl;
    $("tabPlanner").textContent = `Planner I/O (${tl.turns.length}T)`;
    $("tabValen").textContent = `Valen (${tl.valens.length})`;
    $("tabExec").textContent = `执行 (${tl.execs.length})`;
    $("tabEvents").textContent = `事件 (${tl.events.length})`;

    const kinds = [...new Set(tl.events.map((e) => e.kind).filter(Boolean))].sort();
    $("evKind").innerHTML = `<option value="">全部类型</option>` +
      kinds.map((k) => `<option value="${esc(k)}">${esc(k)}</option>`).join("");
    S.evKind = "";
    S.evQuery = "";
    $("evSearch").value = "";

    renderPlannerTab();
    renderValenTab();
    renderExecTab();
    if (S.tab === "events") renderEventsTab();
  }

  function switchTab(tab) {
    S.tab = tab;
    $("inspTabs").querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${tab}`));
    if (tab === "events" && !S.eventsRendered) renderEventsTab();
  }

  function renderPlannerTab() {
    const tl = S.tl;
    const list = $("turnList");
    const detail = $("turnDetail");
    if (!tl.turns.length) {
      list.innerHTML = `<div class="empty">无回合</div>`;
      detail.innerHTML = "";
      return;
    }
    list.innerHTML = tl.turns.map((t) => {
      const act = t.turn === S.selTurn ? " active" : "";
      const tok = t.prompt_tokens != null ? `${t.prompt_tokens}→${t.completion_tokens ?? "?"}` : `${t.cmd_count}C`;
      return `
        <button class="t-item${act}" data-turn="${t.turn}">
          <div class="t-hd mono"><span>T${t.turn}</span><span class="muted">${fmtS(t.start)}</span></div>
          <div class="t-meta mono">TTFT ${fmtMs(t.ttft_ms)} · ${tok}</div>
          <div class="t-meta mono">${t.cmd_count} cmds${t.dropped_cmds ? ` · 丢${t.dropped_cmds}` : ""}${t.trace ? " · 全量" : ""}</div>
        </button>`;
    }).join("");

    const tr = tl.turns.find((x) => x.turn === S.selTurn) || tl.turns[0];
    S.selTurn = tr.turn;
    const tt = tr.trace;

    const metaBits = [
      tr.images != null ? `${tr.images} 图${tr.images_bytes ? ` (${fmtBytes(tr.images_bytes)})` : ""}` : "",
      tr.messages_count != null ? `${tr.messages_count} msg` : "",
      tr.prompt_tokens != null ? `in ${tr.prompt_tokens}` : "",
      tr.completion_tokens != null ? `out ${tr.completion_tokens}` : "",
      tr.reasoning_tokens ? `reason ${tr.reasoning_tokens}` : "",
      tr.finish_reason ? tr.finish_reason : "",
    ].filter(Boolean).join(" · ");

    let html = tt ? "" : `<div class="io-note">未录制全量 I/O（历史 run），仅展示回合元信息与事件流重建结果。</div>`;
    html += `<div class="io-cols">`;

    // Left: Input
    html += `<div class="io-sec"><div class="io-sec-hd"><span>输入 · T${tr.turn}</span><span class="muted small mono">${esc(metaBits)}</span></div>`;
    if (tt) {
      html += renderThumbs(tt.images || [], "trace");
      for (const m of (tt.messages || [])) {
        const open = m.role !== "system" ? " open" : "";
        const txt = typeof m.content === "string" ? m.content : JSON.stringify(m.content, null, 2);
        html += `<details class="box"${open}><summary><span class="mono">${esc(m.role)}</span><span class="muted small mono">${txt.length} chars</span></summary><pre class="code">${esc(txt)}</pre></details>`;
      }
    } else {
      if (tr.turn === 1 && tl.task_start && (tl.task_start.text || tl.task_start.goal)) {
        html += `<details class="box" open><summary><span>任务指令</span></summary><pre class="code">${esc(tl.task_start.text || tl.task_start.goal)}</pre></details>`;
      }
      if (tr.turn === 1 && tl.boot_percs.length) {
        const bp = tl.boot_percs[0];
        html += `<details class="box" open><summary><span>SAM3 预扫描</span><span class="muted small mono">${fmtMs(bp.dur_ms)}</span></summary><pre class="code">${esc(JSON.stringify({ queries: bp.queries, query_hits: bp.query_hits, measured_ids: bp.measured_ids, summary: bp.summary }, null, 2))}</pre></details>`;
      }
      if (tr.turn > 1) {
        const prev = tl.turns.find((x) => x.turn === tr.turn - 1);
        if (prev && prev.reconstructed.length) {
          const lines = prev.reconstructed.map((c) => `${c.ok ? "OK" : "FAIL"}  ${c.command}${c.summary ? "  → " + c.summary : ""}`).join("\n");
          html += `<details class="box" open><summary><span>上一轮 (T${prev.turn}) 反馈</span><span class="muted small mono">${prev.reconstructed.length} 条</span></summary><pre class="code">${esc(lines)}</pre></details>`;
        }
      }
    }
    html += `</div>`;

    // Right: Output
    html += `<div class="io-sec"><div class="io-sec-hd"><span>输出 · T${tr.turn}</span><span class="muted small mono">stream ${fmtMs(tr.stream_ms)}</span></div>`;
    if (tt) {
      if (tt.reasoning_content) {
        html += `<details class="box"><summary><span>reasoning_content</span><span class="muted small mono">${tt.reasoning_content.length} chars</span></summary><pre class="code">${esc(tt.reasoning_content)}</pre></details>`;
      }
      html += `<pre class="code plain">${esc(tt.raw_output || "(空)")}</pre>`;
      if (tt.dropped_lines && tt.dropped_lines.length) {
        html += `<details class="box" open style="margin-top:6px"><summary><span>丢弃的排队命令</span><span class="pill warn mono">${tt.dropped_lines.length}</span></summary><pre class="code">${esc(tt.dropped_lines.join("\n"))}</pre></details>`;
      }
      if (tt.rejected && tt.rejected.length) {
        html += `<details class="box" open style="margin-top:6px"><summary><span>语法错误</span><span class="pill bad mono">${tt.rejected.length}</span></summary><pre class="code">${esc(JSON.stringify(tt.rejected, null, 2))}</pre></details>`;
      }
    } else {
      const items = tr.reconstructed || [];
      if (!items.length) {
        html += `<div class="empty">本轮无重建命令</div>`;
      } else {
        html += `<div class="recon-list">` + items.map((c) => {
          const cls = !c.ok ? "bad" : c.kind === "done" ? "valen" : c.kind === "motion" ? "motion" : "percep";
          const tag = !c.ok ? "FAIL" : c.kind;
          return `
            <div class="recon-row" data-seek="${c.t}">
              <div class="recon-top">
                <span class="pill ${cls} mono">${esc(tag)}</span>
                <span class="recon-cmd" title="${esc(c.command)}">${esc(c.command)}</span>
                <span class="muted small mono">${fmtS(c.t)}</span>
              </div>
              ${c.summary ? `<div class="recon-sum" title="${esc(c.summary)}">${esc(c.summary)}</div>` : ""}
            </div>`;
        }).join("") + `</div>`;
      }
    }
    html += `</div></div>`;
    detail.innerHTML = html;
  }

  function renderThumbs(imgs, kind) {
    if (!imgs || !imgs.length) return "";
    return `<div class="thumbs">` + imgs.map((im) => {
      const url = api(`api/asset/${encodeURIComponent(S.run.id)}/${kind}/${encodeURIComponent(im.file)}`);
      const cap = `${im.label || im.file}${im.bytes ? " · " + fmtBytes(im.bytes) : ""}`;
      return `<div class="thumb" data-lb="${esc(url)}" data-cap="${esc(cap)}"><img src="${url}" loading="lazy" alt="" /><span class="mono">${esc(im.label || im.file)}</span></div>`;
    }).join("") + `</div>`;
  }

  function renderValenTab() {
    const vs = S.tl.valens || [];
    const totalMs = vs.reduce((a, b) => a + (b.dur_ms || 0), 0);
    const byKind = {};
    let fails = 0;
    for (const v of vs) {
      byKind[v.kind] = (byKind[v.kind] || 0) + 1;
      if (v.tone === "fail") fails++;
    }
    const pills = [
      `<span class="pill mono">总计 ${vs.length}</span>`,
      `<span class="pill mono">耗时 ${fmtMs(totalMs)}</span>`,
      ...Object.entries(byKind).map(([k, n]) => `<span class="pill mono">${esc(k)}: ${n}</span>`),
    ];
    if (fails) pills.push(`<span class="pill bad mono">驳回/打断 ${fails}</span>`);
    $("valenPills").innerHTML = pills.join("");

    const body = $("valenBody");
    if (!vs.length) {
      body.innerHTML = `<tr><td colspan="9" class="empty">无 Valen 调用</td></tr>`;
      $("valenDetail").innerHTML = "";
      return;
    }
    body.innerHTML = vs.map((v) => {
      const sel = v.idx === S.selValen ? " sel-row" : "";
      const val = v.value != null ? Math.max(0, Math.min(1, Number(v.value))) : null;
      const thr = v.threshold != null ? Math.max(0, Math.min(1, Number(v.threshold))) : null;
      const bar = val != null ? `
        <span class="score-wrap">
          <span class="score-bar">
            <span class="score-fill ${toneClass(v.tone)}" style="width:${(val * 100).toFixed(1)}%"></span>
            ${thr != null ? `<span class="score-thr" style="left:${(thr * 100).toFixed(1)}%"></span>` : ""}
          </span>
          <span class="mono">${val.toFixed(4)}</span>
        </span>` : "—";
      return `
        <tr class="${sel}" data-vidx="${v.idx}">
          <td class="mono muted">${v.idx + 1}</td>
          <td class="mono">${fmtS(v.start, 2)}</td>
          <td class="mono">T${v.turn}</td>
          <td><span class="pill ${v.kind === "step_done" ? "valen" : v.kind === "grasp_secure" ? "percep" : ""} mono">${esc(v.kind)}</span></td>
          <td class="cmd-cell" title="${esc(v.command)}">${esc(v.command)}</td>
          <td>${bar}</td>
          <td><span class="pill ${toneClass(v.tone)}">${esc(v.outcome)}</span></td>
          <td class="num mono">${fmtMs(v.dur_ms)}</td>
          <td class="small muted">${esc(v.reason || "")}</td>
        </tr>`;
    }).join("");
    renderValenDetail();
  }

  function renderValenDetail() {
    const vs = S.tl.valens || [];
    const box = $("valenDetail");
    const v = vs.find((x) => x.idx === S.selValen);
    if (!v) { box.innerHTML = ""; return; }
    const vt = v.trace;
    let body = "";
    if (vt) {
      body += renderThumbs(vt.images || [], "trace");
      body += `<details class="box" open><summary><span>输入（questions / text / state）</span></summary><pre class="code">${esc(JSON.stringify({ questions: vt.questions, text: vt.text, state: vt.state }, null, 2))}</pre></details>`;
      body += `<details class="box" open><summary><span>输出（answers）</span></summary><pre class="code">${esc(JSON.stringify(vt.answers || v.raw, null, 2))}</pre></details>`;
    } else {
      body += `<div class="small muted" style="margin-bottom:6px">历史 run 未录 Valen 输入；以下为原始输出事件。</div>`;
      body += `<pre class="code plain">${esc(JSON.stringify(v.raw, null, 2))}</pre>`;
    }
    box.innerHTML = `
      <div class="detail-card">
        <div class="detail-hd">
          <div class="hd-left">
            <strong class="mono">#${v.idx + 1} · ${esc(v.kind)}</strong>
            <span class="pill ${toneClass(v.tone)}">${esc(v.outcome)}</span>
            <span class="small muted mono">T${v.turn} @ ${fmtS(v.start, 2)} · ${fmtMs(v.dur_ms)}</span>
          </div>
          <span class="small muted mono">${esc(v.rule || "")}</span>
        </div>
        ${body}
      </div>`;
  }

  function renderExecTab() {
    const q = S.execQuery.toLowerCase();
    const items = (S.tl.execs || []).filter((e) => {
      if (S.execFilter === "fail" && e.ok) return false;
      if (S.execFilter === "motion" && e.lane !== "motion") return false;
      if (S.execFilter === "percep" && e.lane !== "percep") return false;
      if (q && !(e.command.toLowerCase().includes(q) || e.summary.toLowerCase().includes(q))) return false;
      return true;
    });
    const box = $("execList");
    if (!items.length) { box.innerHTML = `<div class="empty">无匹配执行记录</div>`; return; }
    box.innerHTML = items.map((e) => {
      const cls = e.ok ? (e.lane === "motion" ? "motion" : "percep") : "bad";
      return `
        <div class="log-row" data-seek="${e.start}">
          <span class="log-t mono">${fmtS(e.start, 2)}</span>
          <span class="pill ${cls} mono">${e.ok ? "OK" : "FAIL"}</span>
          <span class="log-main mono" title="${esc(e.command + "\n" + e.summary)}"><b>${esc(e.command)}</b> <span class="muted">${esc(e.summary)}</span></span>
          <span class="log-r mono">T${e.turn} · ${fmtMs(e.dur_ms)}${e.steps_delta ? ` · +${e.steps_delta}` : ""}</span>
        </div>`;
    }).join("");
  }

  function renderEventsTab() {
    S.eventsRendered = true;
    const q = S.evQuery.toLowerCase();
    const all = S.tl.events || [];
    const items = all.filter((e) => {
      if (S.evKind && e.kind !== S.evKind) return false;
      if (q && !JSON.stringify(e.data || {}).toLowerCase().includes(q) && !String(e.kind || "").toLowerCase().includes(q)) return false;
      return true;
    });
    $("evHint").textContent = `${items.length} / ${all.length}`;
    const shown = items.slice(0, 600);
    $("evList").innerHTML = shown.map((e) => {
      const txt = JSON.stringify(e.data || {});
      return `
        <div class="log-row" data-seek="${e.t}">
          <span class="log-t mono">${fmtS(e.t, 2)}</span>
          <span class="pill mono">${esc(e.kind)}</span>
          <span class="log-main mono muted" title="${esc(txt)}">${esc(txt.slice(0, 260))}</span>
        </div>`;
    }).join("") || `<div class="empty">无匹配事件</div>`;
  }

  // ---- Compare View ----
  function renderCompare() {
    const runs = S.runs.filter((r) => (!S.cmpBatch || r.batch === S.cmpBatch) && !r.running);
    const groups = new Map();
    for (const r of runs) {
      const k = taskKey(r);
      if (!groups.has(k)) groups.set(k, { label: taskLabel(r), items: [] });
      groups.get(k).items.push(r);
    }

    let barsHtml = "";
    for (const [k, g] of groups) {
      const base = S.showBase ? S.baselines.find((b) => taskKey(b) === k) : null;
      const rows = [...g.items].sort((a, b) => (a.success === b.success ? a.wall_s - b.wall_s : a.success ? -1 : 1));
      if (base) rows.push({ ...base, isBase: true });
      const maxW = Math.max(1, ...rows.map((x) => Number(x.wall_s || 0)));
      barsHtml += `<div class="card"><div class="card-hd"><h2 class="mono">${esc(g.label)}</h2></div>` +
        rows.map((r) => {
          const segs = r.isBase && r.plan_s == null
            ? [{ v: r.wall_s, c: "idle" }]
            : latencySegments(r);
          const bar = segs.filter((s) => s.v > 0).map((s) =>
            `<div class="cmp-seg" style="width:${(100 * s.v / maxW).toFixed(2)}%;background:var(--${s.c})"></div>`
          ).join("");
          const dot = r.isBase ? "" : `<span class="dot ${r.success ? "ok" : "bad"}"></span>`;
          return `
            <div class="cmp-bar-row${r.isBase ? " is-base" : ""}" ${r.isBase ? "" : `data-open="${esc(r.id)}"`}>
              <span class="cmp-bar-lbl" title="${esc(r.label)}">${dot}${esc(r.label)}</span>
              <div class="cmp-track">${bar}</div>
              <span class="num mono">${fmtS(r.wall_s)}</span>
            </div>`;
        }).join("") + `</div>`;
    }
    $("cmpBars").innerHTML = barsHtml || `<div class="empty">暂无可对比的已完成记录</div>`;

    let tbody = "";
    for (const [k, g] of groups) {
      const base = S.baselines.find((b) => taskKey(b) === k);
      const rows = [...g.items];
      if (S.showBase && base) rows.push({ ...base, isBase: true });
      for (const r of rows) {
        const sp = !r.isBase && base && r.wall_s > 0 ? `${(base.wall_s / r.wall_s).toFixed(2)}×` : "—";
        const spCls = !r.isBase && base && r.success && base.wall_s >= r.wall_s ? "ok" : "";
        const st = r.isBase ? `<span class="pill">基线</span>` : `<span class="badge ${r.success ? "ok" : "bad"}">${r.success ? "OK" : "FAIL"}</span>`;
        const io = r.isBase ? "—" : `<span class="pill ${r.has_trace ? "plan" : ""} mono">${r.has_trace ? "全量" : "基础"}</span>`;
        const hz = `${r.e2e_hz != null ? r.e2e_hz.toFixed(2) : "—"} / ${r.motion_hz != null ? r.motion_hz.toFixed(2) : "—"}`;
        tbody += `
          <tr class="${r.isBase ? "base-row" : ""}" ${r.isBase ? "" : `data-open="${esc(r.id)}"`}>
            <td class="mono">${esc(g.label)}</td>
            <td>${esc(r.label)}</td>
            <td>${st}</td>
            <td>${io}</td>
            <td class="num mono">${fmtS(r.wall_s, 2)}</td>
            <td>${sp === "—" ? "—" : `<span class="pill ${spCls} mono">${sp}</span>`}</td>
            <td class="num mono">${r.steps}</td>
            <td class="num mono">${r.turns}</td>
            <td class="num mono">${fmtMs(r.ttft_p50)}</td>
            <td class="num mono">${hz}</td>
          </tr>`;
      }
    }
    $("cmpBody").innerHTML = tbody;
  }

  function setView(v) {
    S.view = v;
    if (v !== "replay") stopPlay();
    $("viewNav").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === v));
    document.querySelectorAll(".view").forEach((m) => m.classList.toggle("active", m.id === `view-${v}`));
  }

  // ---- Lightbox & Tooltip ----
  function openLightbox(src, cap) {
    $("lbImg").src = src;
    $("lbCap").textContent = cap || "";
    $("lightbox").classList.remove("hidden");
  }
  function closeLightbox() {
    $("lightbox").classList.add("hidden");
    $("lbImg").src = "";
  }

  // ---- Events ----
  function bind() {
    $("btnTheme").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      applyTheme(cur === "dark" ? "light" : "dark");
    });
    $("btnRefresh").addEventListener("click", () => loadRuns(true));
    $("viewNav").addEventListener("click", (e) => {
      const b = e.target.closest("[data-view]");
      if (b) setView(b.dataset.view);
    });
    $("railBatch").addEventListener("change", (e) => { S.batch = e.target.value; renderRail(); });
    $("railFilter").addEventListener("click", (e) => {
      const b = e.target.closest("[data-rf]");
      if (!b) return;
      S.railFilter = b.dataset.rf;
      $("railFilter").querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      renderRail();
    });
    $("runList").addEventListener("click", (e) => {
      const b = e.target.closest("[data-id]");
      if (b && b.dataset.id !== S.activeId) selectRun(b.dataset.id);
    });
    $("layoutGrp").addEventListener("click", (e) => {
      const b = e.target.closest("[data-layout]");
      if (!b) return;
      S.layout = b.dataset.layout;
      $("layoutGrp").querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      if (S.tl) {
        const st = $("camStage");
        st.classList.remove("layout-grid", "layout-focus");
        st.classList.add(`layout-${S.layout}`);
      }
    });
    $("modeGrp").addEventListener("click", (e) => {
      const b = e.target.closest("[data-mode]");
      if (!b || b.dataset.mode === S.mode) return;
      const wt = currentWallT();
      stopPlay();
      S.mode = b.dataset.mode;
      $("modeGrp").querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      seekWall(wt);
    });
    $("selSpeed").addEventListener("change", (e) => { S.speed = Number(e.target.value) || 1; });
    $("btnPlay").addEventListener("click", togglePlay);
    $("btnPrevStep").addEventListener("click", () => stepBy(-1));
    $("btnNextStep").addEventListener("click", () => stepBy(1));
    $("btnPrevTurn").addEventListener("click", () => jumpTurn(-1));
    $("btnNextTurn").addEventListener("click", () => jumpTurn(1));
    $("scrub").addEventListener("input", (e) => {
      stopPlay();
      applyTime((Number(e.target.value) / 1000) * maxDuration());
    });

    const gantt = $("gantt");
    const tip = $("tip");
    gantt.addEventListener("mousemove", (e) => {
      const bar = e.target.closest("[data-tip]");
      if (!bar) { tip.classList.add("hidden"); return; }
      tip.textContent = bar.dataset.tip;
      tip.classList.remove("hidden");
      tip.style.left = Math.min(innerWidth - tip.offsetWidth - 12, e.clientX + 12) + "px";
      tip.style.top = Math.max(8, e.clientY - tip.offsetHeight - 10) + "px";
    });
    gantt.addEventListener("mouseleave", () => tip.classList.add("hidden"));
    gantt.addEventListener("click", (e) => {
      if (!S.tl) return;
      const bar = e.target.closest(".g-bar");
      if (bar) {
        seekWall(Number(bar.dataset.t));
        const j = bar.dataset.jump;
        if (j === "turn") { S.selTurn = Number(bar.dataset.idx); switchTab("planner"); renderPlannerTab(); }
        else if (j === "valen") { S.selValen = Number(bar.dataset.idx); switchTab("valen"); renderValenTab(); }
        else if (j === "exec") { switchTab("exec"); }
        return;
      }
      const lane = e.target.closest(".g-lane");
      if (!lane) return;
      const rect = lane.getBoundingClientRect();
      const f = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
      seekWall(f * S.tl.wall_s);
    });

    $("inspTabs").addEventListener("click", (e) => {
      const b = e.target.closest("[data-tab]");
      if (b) switchTab(b.dataset.tab);
    });
    $("turnList").addEventListener("click", (e) => {
      const b = e.target.closest("[data-turn]");
      if (!b) return;
      S.selTurn = Number(b.dataset.turn);
      renderPlannerTab();
      const tr = S.tl.turns.find((x) => x.turn === S.selTurn);
      if (tr) seekWall(tr.start);
    });
    $("valenBody").addEventListener("click", (e) => {
      const tr = e.target.closest("[data-vidx]");
      if (!tr) return;
      S.selValen = Number(tr.dataset.vidx);
      renderValenTab();
      const v = S.tl.valens.find((x) => x.idx === S.selValen);
      if (v) seekWall(v.start);
    });
    $("execFilter").addEventListener("click", (e) => {
      const b = e.target.closest("[data-ef]");
      if (!b) return;
      S.execFilter = b.dataset.ef;
      $("execFilter").querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      renderExecTab();
    });
    $("execSearch").addEventListener("input", (e) => { S.execQuery = e.target.value; renderExecTab(); });
    $("evKind").addEventListener("change", (e) => { S.evKind = e.target.value; renderEventsTab(); });
    $("evSearch").addEventListener("input", (e) => { S.evQuery = e.target.value; renderEventsTab(); });

    $("inspCard").addEventListener("click", (e) => {
      const th = e.target.closest("[data-lb]");
      if (th) { openLightbox(th.dataset.lb, th.dataset.cap); return; }
      const sk = e.target.closest("[data-seek]");
      if (sk) seekWall(Number(sk.dataset.seek));
    });

    $("cmpBatch").addEventListener("change", (e) => { S.cmpBatch = e.target.value; renderCompare(); });
    $("chkBase").addEventListener("change", (e) => { S.showBase = e.target.checked; renderCompare(); });
    $("view-compare").addEventListener("click", (e) => {
      const el = e.target.closest("[data-open]");
      if (!el) return;
      setView("replay");
      selectRun(el.dataset.open);
    });

    $("lbClose").addEventListener("click", closeLightbox);
    $("lightbox").addEventListener("click", (e) => { if (e.target.id === "lightbox") closeLightbox(); });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { closeLightbox(); return; }
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (S.view !== "replay" || !S.tl) return;
      if (e.code === "Space") { e.preventDefault(); togglePlay(); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); stepBy(-1); }
      else if (e.key === "ArrowRight") { e.preventDefault(); stepBy(1); }
    });
  }

  initTheme();
  bind();
  loadRuns(false);
})();
