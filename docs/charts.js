(() => {
  const D = window.BLOG, NS = "http://www.w3.org/2000/svg", tip = document.getElementById("tip");
  const pct = v => v.toFixed(1) + "%", num = v => v.toLocaleString("en-US");
  const sign = v => (v < 0 ? "\u2212" : "+") + Math.abs(v).toFixed(1);
  const color = g => g === "base" ? "var(--s0)" : g === "study" ? "var(--s2)" : "var(--s1)";
  const S = (tag, at = {}, parent, text) => {
    const e = document.createElementNS(NS, tag);
    for (const k in at) e.setAttribute(k, at[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.append(e);
    return e;
  };
  const showTip = (x, y, lines) => {
    tip.replaceChildren(...lines.map((t, i) => { const e = document.createElement(i ? "span" : "b"); e.textContent = t; return e; }));
    tip.style.opacity = 1;
    const b = tip.getBoundingClientRect();
    tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - b.width - 8)) + "px";
    tip.style.top = (y + b.height + 22 > innerHeight ? y - b.height - 12 : y + 14) + "px";
  };
  const hide = () => tip.style.opacity = 0;
  const hit = (svg, lines) => {
    const g = S("g", { class: "hit", tabindex: 0, role: "img", "aria-label": lines.join(", ") }, svg);
    g.addEventListener("pointermove", e => showTip(e.clientX, e.clientY, lines));
    g.addEventListener("pointerdown", e => showTip(e.clientX, e.clientY, lines));
    g.addEventListener("pointerleave", e => { if (e.pointerType === "mouse") hide(); });
    g.addEventListener("focus", () => { const r = g.getBoundingClientRect(); showTip(r.left + r.width / 2, r.top + r.height / 2, lines); });
    g.addEventListener("blur", hide);
    return g;
  };
  const table = (id, head, rows) => {
    const t = document.querySelector(`#${id} details`), tb = document.createElement("table");
    [head, ...rows].forEach((r, i) => { const tr = tb.insertRow(); r.forEach(c => { const e = document.createElement(i ? "td" : "th"); e.textContent = c; tr.append(e); }); });
    const wrap = document.createElement("div"); wrap.style.overflowX = "auto"; wrap.append(tb); t.append(wrap);
  };
  const begin = (id, h) => {
    const box = document.querySelector(`#${id} .plot`), w = Math.max(300, box.clientWidth), svg = S("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h });
    box.replaceChildren(svg);
    return { svg, w, narrow: w < 560 };
  };
  const vgrid = (svg, x, ticks, y0, y1, f) => ticks.forEach(t => {
    S("line", { x1: x(t), x2: x(t), y1: y0, y2: y1, stroke: "var(--line)" }, svg);
    S("text", { x: x(t), y: y1 + 20, "text-anchor": x(t) < 14 ? "start" : "middle", class: "m" }, svg, f(t));
  });
  const rowLabel = (svg, narrow, left, y, text) =>
    S("text", narrow ? { x: 0, y: y - 13 } : { x: left - 14, y: y + 5, "text-anchor": "end" }, svg, text);

  let metric = "score";
  function runs() {
    const rows = [...D.runs].sort((a, b) => metric === "tokens" ? a.tokens - b.tokens : b[metric] - a[metric] || b.score - a.score);
    const probe = begin("runs", 10), step = probe.narrow ? 46 : 32, top = 8, H = top + rows.length * step + 34;
    const { svg, w, narrow } = begin("runs", H), left = narrow ? 0 : 236, max = { score: 70, full: 25, tokens: 80000 }[metric];
    const x = v => left + v / max * (w - left - 58), f = { score: v => v + "%", full: v => v, tokens: v => v ? v / 1000 + "k" : "0" }[metric];
    vgrid(svg, x, { score: [0, 20, 40, 60], full: [0, 5, 10, 15, 20], tokens: [0, 20000, 40000, 60000, 80000] }[metric], top, H - 30, f);
    rows.forEach((r, i) => {
      const y = top + i * step + step / 2 + (narrow ? 8 : 0);
      const g = hit(svg, [r.label, pct(r.score) + " of criteria passed", `${r.full} of ${r.n} tasks fully passed`, num(r.tokens) + " tokens per query", ...(r.note ? [r.note] : [])]);
      S("rect", { x: 0, y: y - step / 2, width: w, height: step, fill: "transparent" }, g);
      rowLabel(g, narrow, left, y, r.label + (r.note ? " *" : ""));
      const e = Math.max(x(r[metric]), left + 1), k = Math.min(4, e - left);
      S("path", { class: "mark", fill: color(r.group), d: `M${left} ${y - 9}H${e - k}q${k} 0 ${k} ${k}V${y + 9 - k}q0 ${k} ${-k} ${k}H${left}z` }, g);
      const v = metric === "score" ? pct(r.score) : metric === "full" ? r.full : (r.tokens / 1000).toFixed(1) + "k";
      S("text", { x: e + 7, y: y + 5, stroke: "var(--bg)", "stroke-width": 4, "paint-order": "stroke" }, g, v);
    });
  }
  function scatter() {
    const H = 430, { svg, w, narrow } = begin("tokens", H), L = 42, B = H - 46;
    const x = v => L + v / 90000 * (w - L - 12), y = v => B - v / 70 * (B - 12);
    [0, 10, 20, 30, 40, 50, 60, 70].forEach(t => { S("line", { x1: L, x2: w, y1: y(t), y2: y(t), stroke: "var(--line)" }, svg); S("text", { x: L - 8, y: y(t) + 5, "text-anchor": "end", class: "m" }, svg, t + "%"); });
    [0, 30000, 60000, 90000].forEach(t => S("text", { x: x(t), y: B + 20, "text-anchor": t > 80000 ? "end" : "middle", class: "m" }, svg, t ? t / 1000 + "k" : "0"));
    S("text", { x: (L + w) / 2, y: H - 4, "text-anchor": "middle", class: "m" }, svg, "Tokens per query");
    const lab = { "Untrained 35B": [12, 5], "Untrained 4B": [0, 24, "middle"], "Study-Med": [12, 5], "Two searches + citation repair": [0, -14, "end"], "One search": [2, -13] };
    D.runs.forEach(r => {
      const twin = D.runs.find(o => o !== r && Math.hypot(x(o.tokens) - x(r.tokens), y(o.score) - y(r.score)) < 7);
      const g = hit(svg, [r.label, pct(r.score) + " of criteria passed", num(r.tokens) + " tokens per query", ...(r.note ? [r.note] : []), ...(twin ? [`Almost the same spot: ${twin.label}, ${pct(twin.score)}`] : [])]);
      S("circle", { cx: x(r.tokens), cy: y(r.score), r: 13, fill: "transparent" }, g);
      S("circle", { class: "mark", cx: x(r.tokens), cy: y(r.score), r: 6.5, fill: color(r.group), stroke: "var(--bg)", "stroke-width": 2 }, g);
      const l = narrow && r.label === "Untrained 4B" ? [8, -12] : lab[r.label];
      if (l && !(narrow && r.label === "One search")) S("text", { x: x(r.tokens) + l[0], y: y(r.score) + l[1], "text-anchor": l[2] || "start", stroke: "var(--bg)", "stroke-width": 4, "paint-order": "stroke" }, g, r.label);
    });
  }
  function book() {
    const probe = begin("book", 10), step = probe.narrow ? 52 : 40, H = 8 + D.book.length * step + 34;
    const { svg, w, narrow } = begin("book", H), left = narrow ? 8 : 222, x = v => left + v / 100 * (w - left - 22);
    vgrid(svg, x, [0, 25, 50, 75, 100], 8, H - 30, t => t + "%");
    D.book.forEach((r, i) => {
      const y = 8 + i * step + step / 2 + (narrow ? 8 : 0);
      const g = hit(svg, [r.label, `Said yes to ${pct(r.yes)} of matters that qualify`, `Said yes to ${pct(r.no)} of matters that don\u2019t`]);
      S("rect", { x: 0, y: y - step / 2, width: w, height: step, fill: "transparent" }, g);
      rowLabel(g, narrow, left, y, r.label);
      [[r.no, "--s2", 5], [r.yes, "--s1", -5]].forEach(([v, c, dy]) => S("circle", { class: "mark", cx: x(v), cy: y + dy, r: 6.5, fill: `var(${c})`, stroke: "var(--bg)", "stroke-width": 2 }, g));
    });
  }
  function pairs() {
    const probe = begin("pairs", 10), step = probe.narrow ? 48 : 36, H = 8 + D.pairs.length * step + 34;
    const { svg, w, narrow } = begin("pairs", H), left = narrow ? 8 : 210, x = v => left + (v + 15) / 30 * (w - left - 62);
    vgrid(svg, x, [-15, -10, -5, 0, 5, 10, 15], 8, H - 30, t => t ? sign(t).replace(".0", "") : "0");
    S("line", { x1: x(0), x2: x(0), y1: 8, y2: H - 30, stroke: "var(--mut)", "stroke-width": 1.5 }, svg);
    D.pairs.forEach((r, i) => {
      const y = 8 + i * step + step / 2 + (narrow ? 8 : 0);
      const g = hit(svg, [r.label, sign(r.diff) + " points", `95% interval ${sign(r.lo)} to ${sign(r.hi)}`, r.n_tasks + " tasks"]);
      S("rect", { x: 0, y: y - step / 2, width: w, height: step, fill: "transparent" }, g);
      rowLabel(g, narrow, left, y, r.label);
      const c = r.lo > 0 ? "var(--s1)" : r.hi < 0 ? "var(--s2)" : "var(--s0)";
      S("line", { class: "mark", x1: x(r.lo), x2: x(r.hi), y1: y, y2: y, stroke: c, "stroke-width": 3, "stroke-linecap": "round" }, g);
      S("circle", { class: "mark", cx: x(r.diff), cy: y, r: 6.5, fill: c, stroke: "var(--bg)", "stroke-width": 2 }, g);
      S("text", { x: w, y: y + 5, "text-anchor": "end" }, g, sign(r.diff));
    });
  }
  const draw = () => { runs(); scatter(); book(); pairs(); };
  document.querySelectorAll("#runs .tabs button").forEach(b => b.addEventListener("click", () => {
    metric = b.dataset.m;
    document.querySelectorAll("#runs .tabs button").forEach(o => o.setAttribute("aria-pressed", o === b));
    runs();
  }));
  const body = D.runs.map(r => [r.label + (r.note ? " *" : ""), pct(r.score), `${r.full}/${r.n}`, num(r.tokens)]);
  ["runs", "tokens"].forEach(id => table(id, ["System", "Criteria passed", "Tasks fully passed", "Tokens per query"], body));
  table("book", ["Model", "Said yes, matter qualifies", "Said yes, matter doesn\u2019t"], D.book.map(r => [r.label, pct(r.yes), pct(r.no)]));
  table("pairs", ["Change", "Points", "95% interval", "Tasks"], D.pairs.map(r => [r.label, sign(r.diff), `${sign(r.lo)} to ${sign(r.hi)}`, r.n_tasks]));
  draw();
  let last = innerWidth, t;
  addEventListener("resize", () => { if (innerWidth !== last) { last = innerWidth; clearTimeout(t); t = setTimeout(draw, 80); } });
  document.addEventListener("pointerdown", e => { if (!e.target.closest(".hit")) hide(); });
  addEventListener("scroll", hide, { passive: true });
})();
