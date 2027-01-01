// The planner's page. `ol` and `proj4` are defined above this when the widget loads.
// Python holds the plan; every change is sent there and the page draws what comes back.

const LAMBERT = "+proj=lcc +lat_1=33 +lat_2=45 +lat_0=39 +lon_0=-96 +datum=WGS84 +units=m";
/** PROJ texts in use, by number. OpenLayers never changes a code it knows, so each text gets its own. */
const OWN = [];
function ownCode(text) {
  if (!OWN.includes(text)) OWN.push(text);
  return `HYPLAN:${OWN.indexOf(text)}`;
}
const RAD = Math.PI / 180, NM = 1852, R_NMI = 3440.065;
const SVG = "http://www.w3.org/2000/svg";
function h(tag, props, ...kids) {
  const [name, ...cls] = tag.split(".");
  const e = document.createElement(name || "div");
  if (cls.length) e.className = cls.join(" ");
  for (const [k, v] of Object.entries(props ?? {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(e.style, v);
    else if (k === "value" || k === "checked" || k === "disabled" || k === "selected") e[k] = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat(9).filter((k) => k !== null && k !== undefined && k !== false));
  return e;
}
/** Replace what an element holds, leaving out anything empty. */
const refill = (e, ...kids) => e.replaceChildren(...kids.flat(9).filter((k) => k !== null && k !== undefined && k !== false));
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const wrap = (lon) => ((lon + 180) % 360 + 360) % 360 - 180;
const whole = (deg) => (Math.round(deg) % 360 + 360) % 360; // a direction from 0 to 359
const two = (n) => String(n).padStart(2, "0");

// ---- sphere: only for drawing and readouts; the plan itself is worked out in Python
function leg(a, b) {
  const dl = (b[1] - a[1]) * RAD, p = a[0] * RAD, q = b[0] * RAD;
  const s = Math.sin((q - p) / 2) ** 2 + Math.cos(p) * Math.cos(q) * Math.sin(dl / 2) ** 2;
  const brg = Math.atan2(Math.sin(dl) * Math.cos(q), Math.cos(p) * Math.sin(q) - Math.sin(p) * Math.cos(q) * Math.cos(dl));
  return { nmi: 2 * R_NMI * Math.asin(Math.min(1, Math.sqrt(s))), brg: (brg / RAD + 360) % 360 };
}
function between(a, b, t) { // point a share t of the way along the great circle
  const d = leg(a, b).nmi / R_NMI;
  if (d < 1e-9) return a;
  const A = Math.sin((1 - t) * d) / Math.sin(d), B = Math.sin(t * d) / Math.sin(d);
  const [p, l, q, m] = [a[0] * RAD, a[1] * RAD, b[0] * RAD, b[1] * RAD];
  const x = A * Math.cos(p) * Math.cos(l) + B * Math.cos(q) * Math.cos(m), y = A * Math.cos(p) * Math.sin(l) + B * Math.cos(q) * Math.sin(m);
  const z = A * Math.sin(p) + B * Math.sin(q);
  return [Math.atan2(z, Math.hypot(x, y)) / RAD, Math.atan2(y, x) / RAD];
}
const interp = (x, xs, ys) => {
  if (x <= xs[0]) return ys[0];
  let a = 0, b = xs.length - 1;
  if (x >= xs[b]) return ys[b];
  while (b - a > 1) { const m = (a + b) >> 1; if (xs[m] <= x) a = m; else b = m; }
  return xs[b] === xs[a] ? ys[b] : ys[a] + (ys[b] - ys[a]) * (x - xs[a]) / (xs[b] - xs[a]);
};

const UNITS = {
  aviation: { nmi: ["nmi", 1, 1], ft: ["ft", 1, 0], kt: ["kt", 1, 0], fpm: ["ft/min", 1, 0] },
  metric: { nmi: ["km", 1.852, 1], ft: ["m", 0.3048, 0], kt: ["m/s", 0.514444, 1], fpm: ["m/s", 0.00508, 2] },
};
const KIND_UNIT = { length: "nmi", distance: "nmi", altitude: "ft", speed: "kt" };
const PROJECTIONS = { "EPSG:3857": "World (Web Mercator)", "EPSG:4326": "Latitude and longitude", "EPSG:3413": "North polar", "EPSG:3031": "South polar", custom: "Your own" };
const ICONS = {
  select: "M5 3l6.5 15 2.2-6.3L20 9.5z", point: "M12 5v14M5 12h14", line: "M4 18L9 7l5 8 6-10", area: "M4 6h16v12H4zM4 12h16",
  pattern: "M7 4v9a3.5 3.5 0 007 0v-3a3 3 0 016 0v9", mark: "M12 4l6 8-6 8-6-8z", measure: "M4 16L16 4l4 4L8 20zM8 12l2 2M11 9l2 2M14 6l2 2",
  in: "M12 5v14M5 12h14", out: "M5 12h14", fit: "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5", full: "M14 4h6v6M20 4l-7 7M10 20H4v-6M4 20l7-7", back: "M14 6l-6 6 6 6", next: "M10 6l6 6-6 6",
};
const icon = (d) => { const s = document.createElementNS(SVG, "svg"); s.setAttribute("viewBox", "0 0 24 24"); s.setAttribute("aria-hidden", "true"); s.innerHTML = `<path d="${ICONS[d]}"/>`; return s; };
const TABS = ["Waypoints", "Maneuvers", "Survey", "Layers", "Flights", "Export"];
const PLOTS = ["Altitude", "Sun", "Altitude by latitude", "Weather slice", "Separation"];
const COLUMNS = { leg_nmi: "Leg", total_nmi: "Total", leg_min: "Leg min", course: "Course", ground_kt: "Ground", headwind_kt: "Headwind", sun_elevation: "Sun up", sun_azimuth: "Sun az", comment: "Comment" };

function render({ model, el }) {
  const root = h("div.hpl", { role: "application", "aria-label": "HyPlan flight planner" });
  el.append(h("style", {}, STYLES), root);
  const me = Math.random().toString(36).slice(2, 8);
  let count = 0, closed = false;

  // ---- talking to Python
  const waiting = new Map();
  const busy = h("div.busy", { role: "status", hidden: true }, "Working…");
  let busyTimer = null;
  function call(op, args = {}, done = true) {
    const id = `${me}-${++count}`;
    return new Promise((answer) => {
      waiting.set(id, answer);
      if (!busyTimer) busyTimer = setTimeout(() => { busy.hidden = false; }, 700);
      model.send({ id, op, args, done });
    });
  }
  function settle(m) {
    const answer = waiting.get(m.id);
    if (!answer) return;
    waiting.delete(m.id);
    if (!waiting.size) { clearTimeout(busyTimer); busyTimer = null; busy.hidden = true; }
    answer(m);
  }
  /** Ask for a change; shows any problem and selects what Python says to. */
  async function run(op, args = {}, { quiet = false } = {}) {
    sendMoves();
    const m = await call(op, args);
    if (m.problem) { if (!quiet) tell(m.problem, true); return quiet ? m : null; }
    take(m.result);
    return m;
  }
  function take(r) {
    if (!r) return;
    if (r.flight && S.doc.flights.some((f) => f.id === r.flight)) { choose(r.flight); setTimeout(() => fit(), 0); }
    if (r.select) { S.sel = new Set(r.select); S.steps = new Set(r.select.map(stepOf).filter((i) => i !== null)); }
    if (r.steps) S.steps = new Set(r.steps);
    if (r.box) S.box = r.box;
    if (r.layer) S.layer = r.layer;
    if (r.message) tell(r.message);
    draw();
  }

  // ---- what is on the page
  const S = {
    doc: null, F: {}, pos: {}, patterns: {}, checks: [], weather: {}, winds: [], cat: null, flight: null, sel: new Set(), steps: new Set(),
    layer: null, box: null, tab: "Waypoints", plot: "Altitude", tool: "select", when: Date.now(), timed: false, content: {}, ground: {}, slice: null,
    live: {}, sunOf: "elevation", columns: new Set(), zone: "UTC", reports: {}, passes: null, sort: null, wms: {}, msg: null, undo: false, redo: false, file: "", changed: false, markKind: "point",
  };
  /** Choose a flight. A step's number means another point there, so nothing stays picked or half moved. */
  const choose = (id) => { S.flight = id; S.sel.clear(); S.steps.clear(); S.live = {}; };
  const active = () => S.doc?.flights.find((f) => f.id === S.flight) ?? null;
  const facts = () => S.F[S.flight] ?? null;
  const stepOf = (ref) => (ref?.startsWith("s:") ? Number(ref.split(":")[1]) : null);
  const kindOf = (s) => S.cat.steps[s.do] ?? { label: s.do, settings: [] };
  const unit = (u) => UNITS[S.doc?.units === "metric" ? "metric" : "aviation"][u];
  const unitOf = (spec) => KIND_UNIT[spec.kind] ?? spec.key?.match(/_(nmi|ft|kt|fpm)$/)?.[1] ?? null;
  const shown = (v, u, digits) => {
    if (v === null || v === undefined || v === "") return "";
    if (typeof v !== "number") return String(v);
    const d = digits ?? (u ? unit(u)[2] : 3);
    return (u ? v * unit(u)[1] : v).toLocaleString("en-US", { maximumFractionDigits: d });
  };
  const withUnit = (v, u, digits) => (v === null || v === undefined ? "" : `${shown(v, u, digits)} ${unit(u)[0]}`);
  /** What was typed, in HyPlan's units; text such as =level+2000 is passed on. */
  const parsed = (text, u) => {
    const t = String(text).trim().replace(/(\d),(?=\d{3}\b)/g, "$1");
    if (t === "") return null;
    const n = Number(t);
    return Number.isFinite(n) ? (u && unit(u)[1] !== 1 ? Number((n / unit(u)[1]).toPrecision(9)) : n) : t;
  };
  const label = (spec) => { const u = unitOf(spec); return u ? `${spec.label.replace(/ \((ft|nmi|kt|ft\/min)\)$/, "")} (${unit(u)[0]})` : spec.label; };
  const clock = (ms, seconds) => new Date(ms).toLocaleTimeString("en-GB", { timeZone: S.zone, hour: "2-digit", minute: "2-digit", ...(seconds ? { second: "2-digit" } : {}) });
  const day = (ms) => { const p = Object.fromEntries(new Intl.DateTimeFormat("en-GB", { timeZone: S.zone, year: "numeric", month: "2-digit", day: "2-digit" }).formatToParts(ms).map((x) => [x.type, x.value])); return `${p.year}-${p.month}-${p.day}`; };
  const zoneName = () => (S.zone === "UTC" ? "UTC" : new Intl.DateTimeFormat("en-US", { timeZone: S.zone, timeZoneName: "short" }).formatToParts(S.when).find((p) => p.type === "timeZoneName").value);
  /** Milliseconds for a date and time typed in the chosen time zone. */
  const fromZone = (text) => {
    const m = text.trim().match(/^(\d{4})-(\d\d)-(\d\d)[T ](\d\d?):(\d\d)(?::\d\d)?$/);
    if (!m) return null;
    let guess = Date.UTC(m[1], m[2] - 1, m[3], m[4], m[5]);
    if (new Date(guess).toISOString().slice(0, 16) !== `${m[1]}-${m[2]}-${m[3]}T${two(Number(m[4]))}:${m[5]}`) return null; // such as 30 February
    const want = guess;
    for (let i = 0; i < 2; i++) guess += want - Date.parse(`${day(guess)}T${clock(guess, true)}Z`);
    return guess;
  };
  const hm = (min) => { const m = Math.round(min); return `${Math.floor(m / 60)} h ${two(m % 60)} min`; };
  const COORDS = { decimal: "36.214", minutes: "36° 12.84′ N", seconds: "36° 12′ 50″ N" };
  /** A latitude or longitude in the chosen form, which Python also reads. */
  const degrees = (v, lon, digits = 3) => {
    if (v === null || v === undefined) return "";
    const form = S.doc?.view.coords ?? "decimal"; if (lon) v = wrap(v);
    if (form === "decimal") return v.toFixed(digits);
    const side_ = lon ? (v < 0 ? "W" : "E") : v < 0 ? "S" : "N", a = Math.abs(v);
    if (form === "minutes") { const m = Math.round(a * 6000); return `${Math.floor(m / 6000)}° ${((m % 6000) / 100).toFixed(2).padStart(5, "0")}' ${side_}`; }
    const t = Math.round(a * 3600); return `${Math.floor(t / 3600)}° ${two(Math.floor(t / 60) % 60)}' ${two(t % 60)}" ${side_}`;
  };
  const spot = (p) => (S.doc?.view.coords ?? "decimal") !== "decimal" ? `${degrees(p[0], false)}, ${degrees(p[1], true)}` : `${Math.abs(p[0]).toFixed(3)}° ${p[0] < 0 ? "S" : "N"}, ${Math.abs(wrap(p[1])).toFixed(3)}° ${wrap(p[1]) < 0 ? "W" : "E"}`;
  const placeText = (v) => (Array.isArray(v) ? `${Number(v[0]).toFixed(4)}, ${Number(v[1]).toFixed(4)}` : v ?? "");

  // ---- page
  const top = h("div.top"), sums = h("div.sums"), note = h("div.note", { role: "status", hidden: true });
  const mapEl = h("div.map", { tabindex: 0, role: "region", "aria-label": "Map. Arrow keys move the selected points." });
  const read = h("div.read"), legend = h("div.legend");
  const toolbar = h("div.tools", { role: "toolbar", "aria-label": "Map tools" });
  const viewbar = h("div.tools.r", { role: "toolbar", "aria-label": "Map view" });
  const mapBox = h("div.mapbox", { style: { height: `${model.get("height")}px` } }, mapEl, toolbar, viewbar, read, legend);
  const plotTabs = h("div.tabs", { role: "tablist", "aria-label": "Plots" }), plotEl = h("div.plot"), slider = h("div.slider");
  const sideTabs = h("div.tabs", { role: "tablist", "aria-label": "Panels" }), panel = h("div.panel", { role: "tabpanel" });
  const side = h("div.side", {}, sideTabs, panel);
  root.append(top, sums, note, h("div.body", {}, h("div.left", {}, mapBox, h("div.plots", {}, plotTabs, plotEl, slider)), side), busy);
  root.addEventListener("keydown", (e) => e.stopPropagation()); // keep keys from the notebook
  let noteTimer = null;
  function tell(text, bad) {
    clearTimeout(noteTimer);
    note.hidden = !text; note.className = bad ? "note bad" : "note";
    refill(note, h("span", {}, text ?? ""), h("button.link", { onclick: () => tell("") }, "Close"));
    if (text && !bad) noteTimer = setTimeout(() => tell(""), 12000);
  }

  // ---- forms
  let fieldNo = 0;
  /** One input for a setting. `change` gets the value in HyPlan's units. */
  function field(spec, value, change, key) {
    const u = unitOf(spec), id = `${me}f${++fieldNo}`, now = value ?? spec.default ?? null;
    const choose = (options, v, blank) => h("select", { id, "data-key": key, onchange: (e) => change(e.target.value || null) },
      blank !== undefined && h("option", { value: "" }, blank),
      options.map((o) => { const [val, text] = Array.isArray(o) ? o : [o, o]; return h("option", { value: val, selected: String(val) === String(v ?? "") }, text); }));
    let input, wide = false;
    const kind = spec.kind;
    if (kind === "yes_no") {
      return h("label.check", {}, h("input", { type: "checkbox", "data-key": key, checked: !!now, onchange: (e) => change(e.target.checked) }), spec.label);
    }
    if (kind === "many") {
      const on = new Set((now ?? []).map(String));
      return h("fieldset.wide.field", { style: { border: 0, padding: 0, margin: 0 } }, h("legend", { style: { padding: 0 } }, spec.label), h("div.many", {}, spec.choices.map((c) =>
        h("label.check", {}, h("input", { type: "checkbox", checked: on.has(String(c)), onchange: (e) => { if (e.target.checked) on.add(String(c)); else on.delete(String(c)); change(spec.choices.filter((x) => on.has(String(x)))); } }), String(c)))));
    }
    if (kind === "choice" || kind === "side") {
      const options = kind === "side" ? ["left", "right"] : spec.choices;
      input = choose(options, now, spec.default === undefined || spec.default === null ? (spec.blank ?? "usual") : undefined);
    } else if (kind === "flight") input = choose(S.doc.flights.map((f) => [f.id, f.name]), now, spec.blank);
    else if (kind === "aircraft") input = choose(Object.entries(S.cat.aircraft), now);
    else if (kind === "sensor") input = choose(S.cat.sensors, now, spec.blank ?? "none");
    else if (kind === "satellite") input = choose(S.cat.satellites, now);
    else if (kind === "weather") input = choose(Object.keys(S.weather), now, Object.keys(S.weather).length ? "choose" : "nothing loaded yet");
    else if (kind === "field") { const w = S.weather[spec.of]; input = choose(Object.entries(w?.fields ?? {}).map(([n, un]) => [n, un ? `${n} (${un})` : n]), now, w ? "first" : "choose the data first"); }
    else if (kind === "marked") input = choose([...S.doc.annotations.filter((a) => a.kind === "area").map((a) => [a.id, a.name]), ...S.doc.boxes.map((b) => [b.id, b.name])], now, "choose");
    else if (kind === "file") {
      input = h("input", { id, type: "file", accept: spec.accept, onchange: async (e) => { const f = e.target.files[0]; if (f) change({ name: f.name, data: await base64(f) }); } });
      if (value?.name) return h("div.field.wide", {}, h("label", { for: id }, `${spec.label}: ${value.name}`), input);
      wide = true;
    } else if (kind === "service") {
      const list = `${id}l`; wide = true;
      input = h("input", { id, list, "data-key": key, value: now ?? "", placeholder: "https://…/wms", onchange: (e) => change(e.target.value.trim()) });
      input = h("div.in", {}, input, h("datalist", { id: list }, Object.entries(S.cat.services).map(([n, url]) => h("option", { value: url }, n))));
    } else if (kind === "area_text") { input = h("textarea", { id, "data-key": key, value: now ?? "", onchange: (e) => change(e.target.value) }); wide = true; }
    else if (kind === "color") input = h("input", { id, type: "color", value: now ?? "#1f6fd0", onchange: (e) => change(e.target.value) });
    else if (kind === "time") input = h("input", { id, type: "datetime-local", value: now ?? "", onchange: (e) => change(e.target.value) });
    else {
      const number = kind === "number" || u, text = kind === "place" || kind === "value" ? placeText(now) : number ? (typeof now === "number" ? String(Number((now * (u ? unit(u)[1] : 1)).toFixed(4))) : now ?? "") : now ?? "";
      const places = kind === "place" || spec.places;
      input = h("input", { id, "data-key": key, value: text, inputmode: number && !spec.key ? "decimal" : undefined, list: places ? `${me}places` : undefined, placeholder: spec.placeholder ?? (places ? "place or 36.5, -119.2" : undefined),
        onchange: (e) => change(number ? parsed(e.target.value, u) : e.target.value.trim() === "" ? null : e.target.value.trim()) });
    }
    return h(`div.field${wide || spec.wide ? ".wide" : ""}`, {}, h("label", { for: id }, label(spec)), input, spec.help && h("small", {}, spec.help));
  }
  const base64 = (file) => new Promise((ok) => { const r = new FileReader(); r.onload = () => ok(String(r.result).split(",")[1] ?? ""); r.readAsDataURL(file); });

  let dialogNow = null;
  /** Ask for values. `submit` returns null or a problem to show, or false to stay open. */
  function dialog({ title, specs = [], values = {}, ok = "OK", intro, submit, extra, watch }) {
    closeDialog();
    const held = { ...values }, before = root.getRootNode().activeElement;
    for (const s of specs) if (held[s.key] === undefined) held[s.key] = s.default ?? null;
    const warn = h("div.warn", { role: "alert", hidden: true }), form = h("div.form");
    const fill = () => refill(form, ...specs.filter((s) => !s.when || s.when(held)).map((s) => field(s, held[s.key], (v) => { held[s.key] = v; if (watch?.(s.key, v, held) || specs.some((x) => x.when)) fill(); }, `dlg-${s.key}`)));
    fill();
    const go = h("button.main", { onclick: async () => {
      form.querySelector(":focus")?.blur();
      go.disabled = true; warn.hidden = true;
      box.focus(); // a disabled button would drop the focus, and Escape with it
      const problem = await submit(held);
      go.disabled = false;
      if (dialogNow?.veil !== veil) return;
      if (problem === false) { go.focus(); return; }
      if (problem) { warn.textContent = problem; warn.hidden = false; go.focus(); } else closeDialog();
    } }, ok);
    const box = h("div.dialog", { tabindex: -1, role: "dialog", "aria-modal": "true", "aria-label": title }, h("h3", {}, title), intro && h("p.soft", {}, intro), form, extra?.(held, fill), warn, h("div.row", {}, h("button", { onclick: closeDialog }, "Cancel"), go));
    const veil = h("div.veil", { onkeydown: (e) => {
      if (e.key === "Escape") closeDialog();
      else if (e.key === "Enter" && e.target.tagName === "INPUT") { e.target.blur(); go.click(); }
      else if (e.key === "Tab") {
        const all = [...box.querySelectorAll("button,input,select,textarea")].filter((x) => !x.disabled), at = root.getRootNode().activeElement;
        if (e.shiftKey && at === all[0]) { all.at(-1).focus(); e.preventDefault(); } else if (!e.shiftKey && at === all.at(-1)) { all[0].focus(); e.preventDefault(); }
      }
    } }, box);
    root.append(veil);
    dialogNow = { veil, before };
    (form.querySelector("input,select,textarea") ?? go).focus();
    return held;
  }
  function closeDialog() { if (!dialogNow) return; dialogNow.veil.remove(); dialogNow.before?.focus?.(); dialogNow = null; }
  /** A dialog whose answer is one request. `args` may return a text instead: the problem to show. */
  const ask = (title, specs, op, args, more = {}) => dialog({ title, specs, ...more, submit: async (v) => {
    const given = typeof args === "function" ? args(v) : { ...args, ...v };
    if (typeof given === "string") return given;
    const m = await run(op, given, { quiet: true });
    if (!m.problem && (op === "meet" || op === "arrive")) tell(`${active().name} now takes off at ${clock(facts().takeoff_ms)} ${zoneName()} on ${day(facts().takeoff_ms)}.`);
    return m.problem || null;
  } });
  let menuNow = null;
  function menu(button, groups) {
    const was = menuNow?.button; menuNow?.el.remove(); menuNow = null;
    if (was === button) return;
    const a = button.getBoundingClientRect(), b = root.getBoundingClientRect();
    const e = h("div.menu", { role: "menu", style: { left: `${Math.max(4, Math.min(a.left - b.left, b.width - 290))}px`, top: `${a.bottom - b.top + 4}px` }, onkeydown: (ev) => {
      const all = [...e.querySelectorAll("button")], i = all.indexOf(ev.target);
      if (ev.key === "Escape") { menu(button); button.focus(); } else if (ev.key === "ArrowDown") all[(i + 1) % all.length].focus(); else if (ev.key === "ArrowUp") all[(i + all.length - 1) % all.length].focus(); else return;
      ev.preventDefault();
    } }, groups.map(([name, items]) => [name && h("h4", {}, name), items.map(([text, act]) => h("button", { role: "menuitem", onclick: () => { menu(button); act(); } }, text))]));
    root.append(e); menuNow = { el: e, button }; e.querySelector("button")?.focus({ preventScroll: true });
  }
  root.addEventListener("pointerdown", (e) => { if (menuNow && !menuNow.el.contains(e.target) && e.target !== menuNow.button) menu(menuNow.button); });
  function download(file) {
    const bytes = Uint8Array.from(atob(file.data), (c) => c.charCodeAt(0)), url = URL.createObjectURL(new Blob([bytes]));
    h("a", { href: url, download: file.name }).click();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  }

  // ---- map
  // Both polar maps, which NASA's polar services also need on other maps.
  const POLAR = { "EPSG:3413": "90 +lat_ts=70 +lon_0=-45", "EPSG:3031": "-90 +lat_ts=-71 +lon_0=0" };
  for (const [code, pole] of Object.entries(POLAR)) proj4.defs(code, `+proj=stere +lat_0=${pole} +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs`);
  ol.proj.proj4.register(proj4);
  const { Style, Stroke, Fill, Circle: Dot, RegularShape, Text, Icon } = ol.style;
  const src = () => new ol.source.Vector();
  const landSrc = src(), trackSrc = src(), pointSrc = src(), bandSrc = src(), areaSrc = src(), planeSrc = src();
  const plain = (color, width, dash) => new Style({ stroke: new Stroke({ color, width, lineDash: dash }) });
  const words = (text, color = "#17212b", y = -14, x = 0) => new Text({ text, offsetY: y, offsetX: x, font: "600 12px system-ui,sans-serif", fill: new Fill({ color }), stroke: new Stroke({ color: "#fff", width: 3.5 }), overflow: true });
  const LAND = { land: new Style({ fill: new Fill({ color: "#f4f1ea" }), stroke: new Stroke({ color: "#8b98a3", width: 1 }) }), lake: new Style({ fill: new Fill({ color: "#dbe7ee" }), stroke: new Stroke({ color: "#a9b6c0", width: 0.6 }) }), border: plain("#a9a294", 1), state: plain("#cfc8b8", 0.8) };
  const EDGES = { land: plain("#17212b", 1), lake: null, border: plain("#17212b99", 0.8), state: plain("#17212b55", 0.6) };
  const landLayer = new ol.layer.Vector({ source: landSrc, style: (f) => LAND[f.get("kind")] });
  const edgeLayer = new ol.layer.Vector({ source: landSrc, visible: false, style: (f) => EDGES[f.get("kind")] });
  const imagery = new ol.layer.Image({ visible: false });
  const user = new ol.layer.Group({ layers: [] });
  const trackLayer = new ol.layer.Vector({ source: trackSrc, style: trackStyle });
  const areaLayer = new ol.layer.Vector({ source: areaSrc, style: areaStyle });
  const bandLayer = new ol.layer.Vector({ source: bandSrc, style: [plain("#fff", 3), plain("#17212b", 1.5, [5, 5])] });
  const pointLayer = new ol.layer.Vector({ source: pointSrc, style: pointStyle, declutter: true });
  const planeLayer = new ol.layer.Vector({ source: planeSrc, style: planeStyle });
  // The notebook scrolls past the map until the map is clicked.
  const inMap = () => root.getRootNode().activeElement === mapEl;
  const wheelZooms = (e) => {
    if (e.type !== "wheel") return false; // asked about every event, and the text below would cover what is under the pointer
    if (inMap() || e.originalEvent.ctrlKey || e.originalEvent.metaKey) return true;
    read.textContent = "Click the map to zoom with the wheel, or hold Ctrl.";
    return false;
  };
  mapEl.addEventListener("pointerdown", () => mapEl.focus({ preventScroll: true }));
  const map = new ol.Map({ target: mapEl, controls: ol.control.defaults.defaults({ zoom: false, rotate: false, attributionOptions: { collapsible: false } }).extend([new ol.control.ScaleLine({ units: "nautical" })]),
    interactions: ol.interaction.defaults.defaults({ doubleClickZoom: false, altShiftDragRotate: false, pinchRotate: false, mouseWheelZoom: false })
      .extend([new ol.interaction.MouseWheelZoom({ condition: wheelZooms })]),
    layers: [landLayer, imagery, user, edgeLayer, areaLayer, trackLayer, bandLayer, pointLayer, planeLayer], view: new ol.View({ center: [0, 0], zoom: 2 }) });
  let grid = null, crs = null, crsText = "";

  function setProjection(view) {
    const wanted = view.projection ?? "EPSG:3857", text = `${wanted}|${view.proj4 ?? ""}`;
    if (text === crsText) return;
    let old = crs ? centerLatLon() : null;
    const pole = { "EPSG:3413": 1, "EPSG:3031": -1 }[wanted];
    if (pole && old && old[0] * pole < 15) { old = null; if (facts()?.track) tell(`This map shows the ${pole > 0 ? "Arctic" : "Antarctic"}, and the flight is far from it.`); }
    const code = wanted === "custom" ? ownCode(view.proj4 || LAMBERT) : wanted;
    try {
      if (wanted === "custom") proj4.defs(code, view.proj4 || LAMBERT);
      ol.proj.proj4.register(proj4);
      crs = ol.proj.get(code);
      const e = wanted === "EPSG:3857" || wanted === "EPSG:4326" ? null : [-9e6, -9e6, 9e6, 9e6];
      if (e) { crs.setExtent(e); crs.setWorldExtent(wanted === "EPSG:3413" ? [-180, 40, 180, 90] : wanted === "EPSG:3031" ? [-180, -90, 180, -40] : [-179.99, -85, 179.99, 85]); }
      if (!xy([45, -100]) && !xy([60, 0]) && !xy([-60, 0])) throw new Error("nothing can be drawn in it");
    } catch (error) { tell(`This projection does not work: ${error.message ?? error}`, true); crs = ol.proj.get("EPSG:3857");
      if (wanted === "custom") { delete proj4.defs[code]; OWN[OWN.indexOf(view.proj4)] = null; } // or it would spoil the next one
    }
    crsText = text;
    const flat = crs.getCode() === "EPSG:3857" || crs.getCode() === "EPSG:4326";
    map.setView(new ol.View({ projection: crs, center: (old && xy(old)) || [0, 0], zoom: old ? map.getView().getZoom() : pole ? 3 : 2, minZoom: 1, maxZoom: 19, multiWorld: flat, constrainResolution: false }));
    map.getView().on("change", viewChanged);
    drawLand();
    if (grid) map.removeControl(grid), map.removeLayer(grid);
    grid = new ol.layer.Graticule({ strokeStyle: new Stroke({ color: "#17212b2e", width: 1 }), showLabels: flat, wrapX: flat, lonLabelPosition: 0.975, latLabelPosition: 0.995,
      lonLabelStyle: words("", "#55626e", -6), latLabelStyle: new Text({ textAlign: "end", font: "11px system-ui", fill: new Fill({ color: "#55626e" }), stroke: new Stroke({ color: "#fff", width: 3 }) }) });
    map.getLayers().insertAt(3, grid);
    imagery.setSource(null); S.content = {}; layerKeys = {}; userLayers.clear();
  }
  function xy(p) {
    const lat = crs.getCode() === "EPSG:3857" ? Math.max(-85, Math.min(85, p[0])) : p[0];
    const c = crs.getCode() === "EPSG:4326" ? [p[1], lat] : ol.proj.fromLonLat([p[1], lat], crs);
    return c.every(Number.isFinite) ? c : null;
  }
  /** A map coordinate in the copy of the world nearest to x. Tracks run on past 180 degrees, positions do not. */
  const near = (c, x) => {
    if (!c || !["EPSG:3857", "EPSG:4326"].includes(crs.getCode())) return c;
    const world = ol.extent.getWidth(crs.getExtent());
    return [c[0] + world * Math.round((x - c[0]) / world), c[1]];
  };
  const back = (c) => { const q = ol.proj.toLonLat(c, crs); return [q[1], wrap(q[0])]; };
  const centerLatLon = () => back(map.getView().getCenter());
  let landData = null;
  function drawLand() {
    if (!landData) return;
    landSrc.clear();
    const polar = crs.getCode() === "EPSG:3413" ? 1 : crs.getCode() === "EPSG:3031" ? -1 : 0, flat = crs.getCode() === "EPSG:3857";
    const ring = (r) => r.map(([x, y]) => xy([flat ? Math.max(-85, y) : y, x]));
    const good = (r) => r.length > 1 && r.every((c) => c && Math.abs(c[0]) < 3e7 && Math.abs(c[1]) < 3e7);
    const out = [];
    for (const f of landData.features) {
      const g = f.geometry, parts = g.type.startsWith("Multi") ? g.coordinates : [g.coordinates], area = g.type.endsWith("Polygon");
      const keep = [];
      for (const part of parts) {
        const rings = area ? part : [part];
        if (polar && rings[0].some(([, y]) => y * polar < 5)) {
          const cut = rings[0].filter(([, y]) => y * polar >= 5); // the far hemisphere cannot be drawn
          if (cut.length < 4) continue;
          const r = ring(cut); if (good(r)) keep.push(area ? [r] : r);
          continue;
        }
        const made = rings.map(ring);
        if (made.every(good)) keep.push(area ? made : made[0]);
      }
      if (keep.length) out.push(new ol.Feature({ geometry: area ? new ol.geom.MultiPolygon(keep) : new ol.geom.MultiLineString(keep), kind: f.properties.kind }));
    }
    landSrc.addFeatures(out);
  }
  /** Map coordinates of a path along great circles, unbroken at the date line. */
  function path(points) {
    const out = []; let lon = null;
    const add = (p) => { let x = p[1]; if (lon !== null) x += 360 * Math.round((lon - x) / 360); lon = x; const c = xy([p[0], x]); if (c) out.push(c); };
    points.forEach((p, i) => {
      if (i) { const n = Math.min(60, Math.floor(leg(points[i - 1], p).nmi / 40)); for (let k = 1; k <= n; k++) add(between(points[i - 1], p, k / (n + 1))); }
      add(p);
    });
    return out;
  }
  const at = (t, min) => [interp(min, t.min, t.lat), interp(min, t.min, t.unlon), interp(min, t.min, t.ft)];
  function part(t, a, b) { // track between two times
    const out = [at(t, a)];
    for (let i = 0; i < t.min.length; i++) if (t.min[i] > a && t.min[i] < b) out.push([t.lat[i], t.unlon[i]]);
    out.push(at(t, b));
    return out;
  }
  function trackStyle(f) {
    const on = f.get("flight") === S.flight, c = f.get("color");
    if (f.get("hit")) return plain("#e0a800", 13);
    if (f.get("line")) return [plain("#fff", on ? 9 : 5), plain(on ? c : `${c}99`, on ? 6 : 3)];
    const styles = [plain("#fff", on ? 5 : 3), plain(on ? c : `${c}99`, on ? 2.5 : 1.5, f.get("stale") ? [6, 6] : undefined)];
    const arrows = f.get("arrows");
    if (arrows && on) f.getGeometry().forEachSegment((a, b) => {
      const px = Math.hypot(b[0] - a[0], b[1] - a[1]) / map.getView().getResolution();
      if (px > 46) styles.push(new Style({ geometry: new ol.geom.Point([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]), image: new RegularShape({ points: 3, radius: 7, fill: new Fill({ color: c }), stroke: new Stroke({ color: "#fff", width: 1 }), rotation: Math.PI / 2 - Math.atan2(b[1] - a[1], b[0] - a[0]), scale: [0.75, 1.15] }) }));
    });
    return styles;
  }
  function pointStyle(f) {
    const on = S.sel.has(f.get("ref")), kind = f.get("kind"), c = f.get("color") ?? "#17212b";
    const ring = new Stroke({ color: on ? "#e0a800" : "#fff", width: on ? 4 : 2 }), fill = new Fill({ color: c }), r = on ? 8 : 6;
    const image = kind === "place" || kind === "airport" ? new RegularShape({ declutterMode: "none", points: 4, radius: r + 3, angle: Math.PI / 4, fill: new Fill({ color: kind === "place" ? "#fff" : c }), stroke: new Stroke({ color: on ? "#e0a800" : c, width: on ? 4 : 2 }) })
      : kind === "dropsonde" ? new RegularShape({ declutterMode: "none", points: 3, radius: r + 3, rotation: Math.PI, fill, stroke: ring })
        : kind === "mark" ? new RegularShape({ declutterMode: "none", points: 4, radius: r + 3, fill, stroke: ring })
          : kind === "corner" ? new RegularShape({ declutterMode: "none", points: 4, radius: r + 1, angle: Math.PI / 4, fill: new Fill({ color: "#fff" }), stroke: new Stroke({ color: on ? "#e0a800" : "#1a56b0", width: on ? 4 : 2 }) })
            : kind === "center" ? new Dot({ declutterMode: "none", radius: r + 1, fill: new Fill({ color: "#ffffffcc" }), stroke: new Stroke({ color: on ? "#e0a800" : c, width: on ? 4 : 2.5 }) })
              : new Dot({ declutterMode: "none", radius: r, fill, stroke: ring });
    return new Style({ image, text: f.get("name") ? words(f.get("name"), "#17212b", -17) : undefined, zIndex: kind === "corner" ? 4 : on ? 3 : kind === "place" ? 2 : 1 });
  }
  function areaStyle(f) {
    const on = f.get("on"), box = f.get("box");
    return new Style({ fill: new Fill({ color: box ? "#1a56b00d" : "#8a4fc722" }), stroke: new Stroke({ color: on ? "#e0a800" : box ? "#1a56b0" : "#8a4fc7", width: on ? 3 : 1.5, lineDash: [7, 5] }), text: words(f.get("name"), box ? "#1a56b0" : "#8a4fc7", 0) });
  }
  const PLANE = `data:image/svg+xml,${encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" width="30" height="30" viewBox="0 0 24 24"><path fill="COLOR" stroke="#fff" stroke-width="1.2" d="M12 1.5c-.9 0-1.5 1.2-1.5 2.8v4.6L2 14v2l8.5-2.4v4.8L8 20.3V22l4-1.1 4 1.1v-1.7l-2.5-1.9v-4.8L22 16v-2l-8.5-5.1V4.3c0-1.6-.6-2.8-1.5-2.8z"/></svg>')}`;
  function planeStyle(f) {
    if (f.get("pin")) return new Style({ image: new Dot({ radius: 5, fill: new Fill({ color: "#e0a800" }), stroke: new Stroke({ color: "#17212b", width: 1.5 }) }) });
    return new Style({ image: new Icon({ src: PLANE.replace("COLOR", encodeURIComponent(f.get("color"))), rotation: f.get("turn"), rotateWithView: true }), text: words(f.get("name"), "#17212b", 22) });
  }
  const feature = (geometry, props) => new ol.Feature({ geometry, ...props });
  const posOf = (ref) => S.live[ref] ?? base(ref);
  function base(ref) {
    if (!ref) return null;
    const [kind, a, b] = ref.split(":");
    if (kind === "p") return S.pos[ref.slice(2)] ?? null;
    if (kind === "b") return S.doc.boxes.find((x) => x.id === a)?.area[Number(b)] ?? null;
    if (kind === "a") return S.doc.annotations.find((x) => x.id === a)?.points[Number(b)] ?? null;
    const i = facts()?.handles.find((x) => x.ref === ref);
    return i ? [i.lat, i.lon] : null;
  }
  const fixed = (ref) => ref?.startsWith("p:") && !!S.doc.places[ref.slice(2)]?.formula;

  function drawMap() {
    if (!S.doc || !crs) return;
    const tracks = [], points = [], areas = [];
    const view = S.doc.view;
    for (const f of [...S.doc.flights].sort((a, b) => (a.id === S.flight) - (b.id === S.flight))) {
      const d = S.F[f.id], t = d?.track;
      if (!t || (!f.visible && f.id !== S.flight)) continue;
      const line = (pts, more) => { const c = path(pts); if (c.length > 1) tracks.push(feature(new ol.geom.LineString(c), { flight: f.id, color: f.color, ...more })); };
      if (f.id === S.flight) for (const [step, a, b] of d.marks) if (S.steps.has(step) && b > a && !d.stale) line(part(t, a, b), { hit: true });
      line(t.lat.map((lat, i) => [lat, t.unlon[i]]), { stale: d.stale, arrows: view.arrows });
      for (const [a, b] of t.lines) line(part(t, a, b), { line: true });
    }
    const add = (p, props) => { const c = p && xy(p); if (c) points.push(feature(new ol.geom.Point(c), props)); };
    const f = active(), d = facts();
    if (f && d) {
      for (const r of d.rows) if (!r.ref && r.step === null && r.lat !== null) add([r.lat, r.lon], { name: r.name, kind: "airport", color: "#17212b" });
      const names = new Set();
      for (const x of d.handles) add(posOf(x.ref), { ref: x.ref, name: view.labels === false ? "" : x.name, kind: x.kind, color: f.color }), names.add(x.ref);
    }
    for (const n of Object.keys(S.pos)) add(posOf(`p:${n}`), { ref: `p:${n}`, name: n, kind: "place" });
    const ring = (pts) => { const c = path([...pts, pts[0]]); return c.length > 3 ? new ol.geom.Polygon([c]) : null; };
    for (const b of S.doc.boxes) {
      if (S.doc.flights.find((x) => x.id === b.flight)?.visible === false && b.flight !== S.flight) continue;
      const pts = b.area.map((_, i) => posOf(`b:${b.id}:${i}`)), g = ring(pts);
      if (g) areas.push(feature(g, { box: b.id, name: b.name, on: S.box === b.id }));
      if (S.box === b.id) pts.forEach((p, i) => add(p, { ref: `b:${b.id}:${i}`, kind: "corner" }));
    }
    for (const a of S.doc.annotations) {
      const pts = a.points.map((_, i) => posOf(`a:${a.id}:${i}`));
      const color = S.doc.flights.find((x) => x.id === a.flight)?.color ?? "#8a4fc7";
      if (a.kind === "area") { const g = ring(pts); if (g) areas.push(feature(g, { mark: a.id, name: a.name })); pts.forEach((p, i) => add(p, { ref: `a:${a.id}:${i}`, kind: "mark", color: "#8a4fc7" })); }
      else add(pts[0], { ref: `a:${a.id}:0`, name: a.name, kind: a.kind === "dropsonde" ? "dropsonde" : "mark", color });
    }
    trackSrc.clear(); trackSrc.addFeatures(tracks); areaSrc.clear(); areaSrc.addFeatures(areas); pointSrc.clear(); pointSrc.addFeatures(points);
    drawPlanes();
  }
  let pin = null;
  function drawPlanes() {
    planeSrc.clear();
    for (const f of S.doc?.flights ?? []) {
      const d = S.F[f.id]; if (!d?.track || (!f.visible && f.id !== S.flight)) continue;
      const min = (S.when - d.takeoff_ms) / 60000;
      if (min < 0 || min > d.total_min) continue;
      const a = xy(at(d.track, Math.max(0, min - 0.1))), b = xy(at(d.track, Math.min(d.total_min, min + 0.1))), c = xy(at(d.track, min));
      if (c && a && b) planeSrc.addFeature(feature(new ol.geom.Point(c), { color: f.color, name: clock(S.when), turn: Math.PI / 2 - Math.atan2(b[1] - a[1], b[0] - a[0]) }));
    }
    const c = pin && xy(pin); if (c) planeSrc.addFeature(feature(new ol.geom.Point(c), { pin: true }));
  }
  /** Show the chosen flight, or everything. */
  function extentOf(all) {
    const e = ol.extent.createEmpty(), mine = trackSrc.getFeatures().filter((f) => all || f.get("flight") === S.flight);
    for (const f of mine) ol.extent.extend(e, f.getGeometry().getExtent());
    if (all || !mine.length) for (const s of [pointSrc, areaSrc]) for (const f of s.getFeatures()) ol.extent.extend(e, f.getGeometry().getExtent());
    return e;
  }
  let fitted = null;
  function fit(all = false) {
    const e = extentOf(all), pole = { "EPSG:3413": 1, "EPSG:3031": -1 }[crs.getCode()], t = facts()?.track;
    if (pole && t && !t.lat.some((v) => v * pole > 15)) return;
    if (ol.extent.isEmpty(e) && !(e[0] === e[2] && Number.isFinite(e[0]))) return;
    map.getView().fit(e, { padding: [50, 70, 60, 70], maxZoom: 10 });
    fitted = all ? null : map.getView().getCenter().join();
  }

  // ---- view history
  const past = []; let ahead = [], quiet = false, viewTimer = null;
  const where = () => ({ center: map.getView().getCenter(), resolution: map.getView().getResolution() });
  function viewChanged() {
    clearTimeout(viewTimer);
    viewTimer = setTimeout(() => {
      if (closed) return;
      const w = where(), last = past.at(-1);
      if (!quiet && (!last || last.center[0] !== w.center[0] || last.center[1] !== w.center[1] || last.resolution !== w.resolution)) { past.push(w); if (past.length > 60) past.shift(); ahead = []; drawBars(); }
      quiet = false; refreshLayers("view");
    }, 260);
  }
  function goTo(w) { quiet = true; map.getView().setCenter(w.center); map.getView().setResolution(w.resolution); }
  const goBack = () => { if (past.length > 1) { ahead.push(past.pop()); goTo(past.at(-1)); drawBars(); } };
  const goNext = () => { if (ahead.length) { past.push(ahead.pop()); goTo(past.at(-1)); drawBars(); } };

  const TOOLS = { select: "Select and move", point: "Add points", line: "Draw a flight line", area: "Draw a flight box", pattern: "Place a pattern", mark: "Mark a point, dropsonde or area", measure: "Measure" };
  const HELP = { select: "Drag a point, or click one to select it. Shift adds to the selection; Shift and drag on the map selects an area.", point: "Click to add points to the flight.", line: "Click the start and the end of the line.", area: "Click the corners of the area. Click the first corner again, or press Enter, to finish.", pattern: "Click the middle of the pattern.", measure: "Click positions to measure. Press Esc to finish." };
  const markHelp = () => ({ point: "Click to mark a point.", dropsonde: "Click near the track to mark a dropsonde release.", area: "Click the corners of the area. Click the first corner again, or press Enter, to finish." })[S.markKind];
  function drawBars() {
    refill(toolbar, ...Object.entries(TOOLS).map(([t, text]) => h("button", { title: text, "aria-label": text, "aria-pressed": String(S.tool === t), onclick: (e) => {
      if (t === "mark") menu(e.currentTarget, [["Mark on the map", [["Point", () => { S.markKind = "point"; setTool("mark"); }], ["Dropsonde release", () => { S.markKind = "dropsonde"; setTool("mark"); }], ["Area", () => { S.markKind = "area"; setTool("mark"); }]]]]);
      else setTool(t);
    } }, icon(t))));
    refill(viewbar, ...[["in", "Zoom in", () => zoom(1)], ["out", "Zoom out", () => zoom(-1)], ["fit", "Show this flight; press again for everything", () => fit(fitted === map.getView().getCenter().join())], ["back", "Previous view", goBack, past.length < 2], ["next", "Next view", goNext, !ahead.length],
      ["full", "Full screen", () => (root.getRootNode().fullscreenElement || document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen?.())]].map(([i, text, act, off]) => h("button", { title: text, "aria-label": text, onclick: act, disabled: !!off }, icon(i))));
  }
  const zoom = (d) => map.getView().animate({ zoom: map.getView().getZoom() + d, duration: 150 });
  function setTool(t) { S.tool = t; sketch = []; bandSrc.clear(); drawBars(); say(); if (root.contains(root.getRootNode().activeElement)) mapEl.focus({ preventScroll: true }); }
  const say = (text) => { read.textContent = text ?? (S.tool === "mark" ? markHelp() : HELP[S.tool]); };

  // ---- pointing
  let sketch = [];
  // A name can lie over another point, so the nearest point wins over whatever is drawn on top.
  const pointsAt = (pixel) => {
    const x = map.getCoordinateFromPixel(pixel)[0], far = (f) => { const at = map.getPixelFromCoordinate(near(f.getGeometry().getCoordinates(), x)); return Math.hypot(at[0] - pixel[0], at[1] - pixel[1]); };
    const close = pointSrc.getFeatures().filter((f) => f.getGeometry().getType() === "Point").map((f) => [far(f), f]).filter(([d]) => d <= 11).sort((a, b) => a[0] - b[0]);
    // Crowded points may not be drawn, so they are looked up; away from all points a name counts.
    return close.length ? close.map(([, f]) => f) : map.getFeaturesAtPixel(pixel, { layerFilter: (l) => l === pointLayer });
  };
  // The corners of the chosen box lie over the ends of its lines, so they come first.
  const refAt = (pixel) => { const found = pointsAt(pixel).filter((f) => f.get("ref")); return (found.find((f) => f.get("kind") === "corner") ?? found[0])?.get("ref"); };
  const knownAt = (pixel) => { const f = pointsAt(pixel).find((x) => ["place", "airport"].includes(x.get("kind"))); return f && (f.get("kind") === "place" ? f.get("ref").slice(2) : f.get("name")); };
  const finishSketch = () => {
    const pts = sketch.map((s) => s.p); sketch = []; bandSrc.clear();
    if (pts.length < 3) { say("An area needs at least three corners."); return; }
    if (S.tool === "area") boxDialog(pts); else { run("add_annotation", { kind: "area", points: pts, flight: S.flight }); setTool("select"); }
  };
  function needFlight() { if (active()) return true; flightDialog(); return false; }
  const nextStep = () => (S.steps.size ? Math.max(...S.steps) + 1 : null);
  function clickMap(e) {
    const p = back(e.coordinate), known = knownAt(e.pixel), val = known ?? [Number(p[0].toFixed(5)), Number(p[1].toFixed(5))], spotHere = known && S.pos[known] ? S.pos[known] : p;
    if (S.tool === "point") { if (needFlight()) run("add_steps", { flight: S.flight, steps: [{ do: "waypoint", at: val }], at: nextStep() }); }
    else if (S.tool === "line") {
      if (!needFlight()) return;
      sketch.push({ p: spotHere, val });
      if (sketch.length === 2) { const [a, b] = sketch; sketch = []; bandSrc.clear(); run("add_steps", { flight: S.flight, steps: [{ do: "line", from: a.val, to: b.val }], at: nextStep() }); }
    } else if (S.tool === "area" || (S.tool === "mark" && S.markKind === "area")) {
      if (S.tool === "area" && !needFlight()) return;
      const first = sketch[0] && map.getPixelFromCoordinate(near(xy(sketch[0].p), e.coordinate[0]));
      if (sketch.length > 2 && Math.hypot(first[0] - e.pixel[0], first[1] - e.pixel[1]) < 12) finishSketch(); else sketch.push({ p: spotHere });
    } else if (S.tool === "pattern") { if (needFlight()) patternDialog(spotHere); }
    else if (S.tool === "mark") run("add_annotation", { kind: S.markKind, points: [spotHere], flight: S.flight });
    else if (S.tool === "measure") sketch.push({ p: spotHere });
  }
  function band(points, closedRing) {
    bandSrc.clear();
    const c = path(closedRing && points.length > 2 ? [...points, points[0]] : points);
    if (c.length > 1) bandSrc.addFeature(new ol.Feature(new ol.geom.LineString(c)));
  }
  const timeFor = (nmi) => { const d = facts(); const kt = d?.rows?.map((r) => r.ground_kt).filter(Boolean).sort((a, b) => a - b); return kt?.length ? `, ${(nmi / kt[kt.length >> 1] * 60).toFixed(0)} min` : ""; };
  function legText(a, b, name) {
    const l = leg(a, b), sun = facts()?.sun, rel = sun && S.doc.view.sun_bearing ? `, ${whole(l.brg - interp((S.when - facts().takeoff_ms) / 60000, sun.min, sun.turn))}° from the sun` : "";
    return `${withUnit(l.nmi, "nmi")} at ${String(Math.round(l.brg) % 360).padStart(3, "0")}°${name ? ` from ${name}` : ""}${timeFor(l.nmi)}${rel}`;
  }
  let drag = null;
  map.addInteraction(new ol.interaction.Pointer({
    handleDownEvent(e) {
      if (S.tool !== "select" || e.originalEvent.button > 0) return false;
      const ref = refAt(e.pixel), shift = e.originalEvent.shiftKey;
      if (!ref) {
        if (shift) { drag = { frame: e.coordinate }; return true; }
        return false;
      }
      if (shift && S.sel.has(ref)) S.sel.delete(ref); else { if (!shift && !S.sel.has(ref)) S.sel.clear(); S.sel.add(ref); }
      syncSteps();
      const movable = [...S.sel].filter((r) => !fixed(r));
      drag = { ref, start: e.coordinate, from: Object.fromEntries(movable.map((r) => [r, posOf(r)])), moved: false, pixel: e.pixel };
      mapEl.focus({ preventScroll: true });
      draw();
      return true;
    },
    handleDragEvent(e) {
      if (drag.frame) { const [a, b] = [drag.frame, e.coordinate]; drag.end = b; bandSrc.clear(); bandSrc.addFeature(new ol.Feature(new ol.geom.LineString([a, [b[0], a[1]], b, [a[0], b[1]], a]))); return; }
      if (!drag.moved && Math.hypot(e.pixel[0] - drag.pixel[0], e.pixel[1] - drag.pixel[1]) < 4) return;
      drag.moved = true;
      for (const [r, p] of Object.entries(drag.from)) { const c = xy(p); if (c) S.live[r] = back([c[0] + e.coordinate[0] - drag.start[0], c[1] + e.coordinate[1] - drag.start[1]]); }
      preview(drag.ref); drawMap(); sendMove(Object.keys(drag.from), false);
    },
    handleUpEvent() {
      const d = drag; drag = null; bandSrc.clear();
      if (d.frame) {
        if (!d.end) return false;
        const ext = ol.extent.boundingExtent([d.frame, d.end]), x = (d.frame[0] + d.end[0]) / 2;
        for (const f of pointSrc.getFeatures()) if (f.get("ref") && ol.extent.containsCoordinate(ext, near(f.getGeometry().getCoordinates(), x))) S.sel.add(f.get("ref"));
        syncSteps(); draw();
      } else if (d.moved) sendMove(Object.keys(d.from), true);
      return false;
    },
  }));
  for (const i of map.getInteractions().getArray()) if (i instanceof ol.interaction.DragZoom) i.setActive(false);
  const syncSteps = () => { S.steps = new Set([...S.sel].map(stepOf).filter((i) => i !== null)); };
  // While dragging only the newest position is sent; the last one ends the undo step.
  let moving = false; const moves = [];
  async function sendMove(wanted, done) {
    const refs = wanted.filter((r) => S.live[r]); if (!refs.length) return;
    const args = { refs, to: refs.map((r) => S.live[r]), flight: S.flight }, last = moves.at(-1);
    if (last && last.args.flight === args.flight && last.args.refs.join() === refs.join()) { last.args = args; last.done ||= done; } else moves.push({ args, done });
    if (moving) return;
    moving = true;
    while (moves.length) { const n = moves.shift(), m = await call("move", n.args, n.done); if (n.done) endMove(m); }
    moving = false;
  }
  /** Send the waiting moves at once. After another change, such as a delete, their numbers could mean other points. */
  function sendMoves() { for (const n of moves.splice(0)) call("move", n.args, n.done).then((m) => { if (n.done) endMove(m); }); }
  /** The plan now holds what was moved; only points still moving keep a position of their own. */
  function endMove(m) {
    const still = new Set([...moves.flatMap((n) => n.args.refs), ...(drag?.moved ? Object.keys(drag.from) : [])]);
    for (const r of Object.keys(S.live)) if (!still.has(r)) delete S.live[r];
    if (m.problem) tell(m.problem, true);
    draw();
  }
  function preview(ref) {
    const order = facts()?.rows.filter((r) => r.lat !== null) ?? [], i = order.findIndex((r) => r.ref === ref), p = posOf(ref);
    const spotOf = (r) => (r ? posOf(r.ref) ?? [r.lat, r.lon] : null), a = spotOf(order[i - 1]), b = i >= 0 ? spotOf(order[i + 1]) : null;
    if (i >= 0) band([a, p, b].filter(Boolean));
    say(`${spot(p)}${a ? `   ${legText(a, p, order[i - 1].name)}` : ""}${b ? `\n${legText(p, b)} to ${order[i + 1].name}` : ""}`);
  }
  map.on("singleclick", (e) => {
    if (S.tool !== "select") return;
    if (refAt(e.pixel)) return;
    const hit = map.forEachFeatureAtPixel(e.pixel, (f) => f, { layerFilter: (l) => l === trackLayer, hitTolerance: 5 }), area = map.forEachFeatureAtPixel(e.pixel, (f) => f, { layerFilter: (l) => l === areaLayer });
    if (!e.originalEvent.shiftKey) { S.sel.clear(); S.steps.clear(); S.box = null; }
    if (hit && hit.get("flight") !== S.flight) { pick(hit.get("flight")); return; }
    if (hit) { const min = nearestMinute(back(e.coordinate)), m = facts().marks.find(([, a, b]) => min >= a && min <= b && b > a); if (m) S.steps = new Set([m[0]]); }
    else if (area?.get("box")) { S.box = area.get("box"); S.tab = "Survey"; }
    draw();
  });
  map.on("click", (e) => { if (S.tool !== "select") clickMap(e); });
  // Two quick clicks on different points are not a double click.
  const clicks = [];
  map.on("click", (e) => { clicks.push(e.pixel); if (clicks.length > 2) clicks.shift(); });
  map.on("dblclick", (e) => { const [a, b] = clicks; if (S.tool === "select" && b && Math.hypot(a[0] - b[0], a[1] - b[1]) < 6 && !refAt(e.pixel)) { map.getView().animate({ zoom: map.getView().getZoom() + 1, center: e.coordinate, duration: 150 }); } });
  /** Where the step before a new point leaves the aircraft, which is not the middle of a pattern. */
  function lastPoint() {
    const d = facts(), rows = (d?.rows ?? []).filter((r) => r.lat !== null);
    const last = rows.filter((r) => r.step !== null && (!S.steps.size || r.step <= Math.max(...S.steps))).at(-1) ?? rows[0];
    if (!last) return null;
    const mark = d.track && !d.stale && d.marks.filter(([step]) => step === last.step).at(-1);
    return { name: last.name, at: mark ? at(d.track, mark[2]).slice(0, 2) : [last.lat, last.lon] };
  }
  function nearestMinute(p) {
    const t = facts()?.track; if (!t) return 0;
    let best = Infinity, when = 0;
    for (let k = 0; k <= 600; k++) { const m = t.min.at(-1) * k / 600, d = leg(p, at(t, m)).nmi; if (d < best) { best = d; when = m; } }
    return when;
  }
  map.on("pointermove", (e) => {
    if (e.dragging || !S.doc) return;
    const p = back(e.coordinate), ref = refAt(e.pixel);
    mapEl.style.cursor = S.tool !== "select" ? "crosshair" : ref ? (fixed(ref) ? "pointer" : "move") : "";
    if (!p.every(Number.isFinite)) return;
    if (sketch.length) {
      const pts = [...sketch.map((s) => s.p), p], total = pts.slice(1).reduce((n, q, i) => n + leg(pts[i], q).nmi, 0);
      band(pts, S.tool === "area" || S.tool === "mark");
      say(`${legText(sketch.at(-1).p, p)}${pts.length > 2 ? `\n${withUnit(total, "nmi")} in all` : ""}`);
      return;
    }
    const mine = user.getLayersArray(), title = map.forEachFeatureAtPixel(e.pixel, (x) => x.get("title"), { layerFilter: (l) => mine.includes(l), hitTolerance: 3 });
    if (title) { say(`${spot(p)}   ${title}`); return; }
    const t = facts()?.track, last = S.tool === "point" && active() ? lastPoint() : null;
    if (last) { band([last.at, p]); say(`${spot(p)}   ${legText(last.at, p, last.name)}`); return; }
    if (S.tool === "select") {
      const hit = t && map.forEachFeatureAtPixel(e.pixel, (x) => x.get("flight"), { layerFilter: (l) => l === trackLayer, hitTolerance: 4 });
      if (hit === S.flight) { const m = nearestMinute(p), q = at(t, m); say(`${spot(p)}   ${clock(facts().takeoff_ms + m * 60000)} ${zoneName()}, ${withUnit(q[2], "ft")}`); } else say(spot(p));
    }
  });
  mapEl.addEventListener("keydown", (e) => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key], mod = e.ctrlKey || e.metaKey;
    if (d) {
      const r = map.getView().getResolution();
      if (S.sel.size) { const k = r * (e.shiftKey ? 10 : 1); for (const ref of S.sel) { if (fixed(ref)) continue; const c = xy(posOf(ref)); if (c) S.live[ref] = back([c[0] + d[0] * k, c[1] + d[1] * k]); } preview([...S.sel][0]); bandSrc.clear(); drawMap(); sendMove([...S.sel], true); }
      else { const c = map.getView().getCenter(); map.getView().setCenter([c[0] + d[0] * r * 60, c[1] + d[1] * r * 60]); }
    } else if (e.key === "Delete" || e.key === "Backspace") removePicked();
    else if (e.key === "Enter" && sketch.length) { if (S.tool === "measure") setTool("select"); else finishSketch(); }
    else if (e.key === "Escape") { if (S.tool === "select") { S.sel.clear(); S.steps.clear(); S.box = null; draw(); } setTool("select"); }
    else if (mod && e.key.toLowerCase() === "z") run(e.shiftKey ? "redo" : "undo");
    else if (mod && e.key.toLowerCase() === "y") run("redo");
    else if (mod && e.key.toLowerCase() === "a") { S.sel = new Set(facts()?.handles.map((x) => x.ref)); syncSteps(); draw(); }
    else if (e.key === "+" || e.key === "=") zoom(1); else if (e.key === "-") zoom(-1); else return;
    e.preventDefault();
  });
  const ofPlace = (r) => r.step !== null && !!r.ref?.startsWith("p:"); // a table row at a named place
  let removing = false;
  /** Delete once: a second press before the answer would hit whatever then has the same number. */
  async function remove(args) {
    if (removing) return;
    removing = true; const m = await run("delete", { flight: S.flight, ...args }); removing = false;
    if (m) { S.sel.clear(); S.steps.clear(); draw(); }
  }
  function removePicked() {
    // A row at a place stands for its step; the place itself stays.
    const rows = new Set((facts()?.rows ?? []).filter((r) => ofPlace(r) && S.steps.has(r.step)).map((r) => r.ref));
    const refs = [...S.sel].filter((r) => !rows.has(r)), steps = [...S.steps].filter((i) => !refs.some((r) => stepOf(r) === i));
    if (refs.length || steps.length) remove({ refs, steps });
  }

  // ---- layers on the map
  let layerKeys = {}; const userLayers = new Map(), pending = new Set();
  function viewNow() {
    const size = map.getSize() ?? [800, 500], e = map.getView().calculateExtent(size), pts = [];
    for (let i = 0; i <= 8; i++) for (let j = 0; j <= 8; j++) { const p = back([e[0] + (e[2] - e[0]) * i / 8, e[1] + (e[3] - e[1]) * j / 8]); if (p.every(Number.isFinite)) pts.push(p); }
    const flat = crs.getCode() === "EPSG:3857" || crs.getCode() === "EPSG:4326", lat = pts.map((p) => p[0]);
    let [w, east] = [-180, 180];
    if (flat) { w = back([e[0], 0])[1]; east = back([e[2], 0])[1]; if (e[2] - e[0] >= ol.extent.getWidth(crs.getExtent())) [w, east] = [-180, 180]; }
    else if (pts.length) { const lon = pts.map((p) => p[1]); [w, east] = [Math.min(...lon), Math.max(...lon)]; }
    return { when: S.when / 1000, bounds: [w, Math.max(-90, Math.min(...lat, 90)), east, Math.min(90, Math.max(...lat, -90))], extent: e, size, crs: crs.getCode().startsWith("HYPLAN:") ? OWN[crs.getCode().slice(7)] : crs.getCode() };
  }
  async function refreshLayers() {
    if (!S.doc || !S.cat || !map.getSize()?.[0]) return;
    drawImagery();
    const view = viewNow(), slow = Math.round(S.when / 60000);
    const order = [];
    for (const l of S.doc.layers) {
      const k = S.cat.layers[l.kind]; if (!k) continue;
      const shownLayer = userLayers.get(l.id);
      if (shownLayer) { shownLayer.setVisible(l.visible); shownLayer.setOpacity(l.opacity); order.push(shownLayer); }
      if (!l.visible) continue;
      const needs = k.needs, key = JSON.stringify([l.settings, l.stamp, crs.getCode(), needs.includes("time") && slow, needs.includes("view") && view.extent.map((v) => v.toPrecision(8)), needs.includes("view") && view.size,
        needs.includes("flight") && [S.flight, ...(l.kind === "swaths" ? S.doc.flights.map((f) => [S.F[f.id]?.rev, f.sensor, f.color]) : [facts()?.rev, active()?.aircraft])], needs.includes("places") && S.pos, l.kind === "weather" && Object.keys(S.weather)]);
      if (layerKeys[l.id] === key || pending.has(l.id)) continue;
      pending.add(l.id); layerKeys[l.id] = key; const asked = crs;
      call("layer", { layer: l.id, view, flight: S.flight }).then((m) => {
        pending.delete(l.id);
        if (closed || !S.doc.layers.some((x) => x.id === l.id)) return;
        if (asked !== crs) { delete layerKeys[l.id]; refreshLayers(); return; }
        S.content[l.id] = m.content ?? { type: "problem", note: m.problem };
        showLayer(l.id); drawLegend(); if (S.tab === "Layers") drawPanel();
        refreshLayers();
      });
    }
    // Forget removed layers, so that undo draws them again.
    for (const id of new Set([...userLayers.keys(), ...Object.keys(layerKeys)])) if (!S.doc.layers.some((l) => l.id === id)) { userLayers.delete(id); delete layerKeys[id]; delete S.content[id]; }
    const held = user.getLayers(), same = held.getLength() === order.length && order.every((l, i) => held.item(i) === l);
    if (!same) user.setLayers(new ol.Collection(order));
    drawLegend();
  }
  /** The projection to ask a map service for: this map's if it has it. The browser bends the picture to fit. */
  function offered(l) {
    const has = l.settings.supports?.length ? l.settings.supports : ["EPSG:3857", "EPSG:4326"], code = crs.getCode();
    return has.includes(code) ? undefined : ["EPSG:4326", "EPSG:3857"].find((c) => has.includes(c)) ?? has[0];
  }
  function showLayer(id) {
    const l = S.doc.layers.find((x) => x.id === id), c = S.content[id], made = [];
    if (!l || !c) return;
    const picture = (x) => new ol.layer.Image({ source: new ol.source.ImageStatic({ url: x.url, imageExtent: x.extent, projection: x.crs === "EPSG:4326" ? "EPSG:4326" : x.crs === "EPSG:3857" ? "EPSG:3857" : crs, interpolate: true }) });
    // A picture past 180 degrees is drawn a second time one world to the west. Weather is drawn for the view as it is.
    const pictures = (x) => {
      const world = { "EPSG:4326": 360, "EPSG:3857": 2 * Math.PI * 6378137 }[x.crs], [w, s, e, n] = x.extent;
      return world && l.kind !== "weather" && e > world / 2 + 1e-6 ? [picture(x), picture({ ...x, extent: [w - world, s, e - world, n] })] : [picture(x)];
    };
    if (c.type === "picture") made.push(...pictures(c));
    else if (c.type === "wms") made.push(new ol.layer.Image({ source: new ol.source.ImageWMS({ url: c.url, params: c.params, ratio: 1, projection: offered(l) }) }));
    else if (c.type === "shapes") {
      for (const p of c.pictures ?? []) made.push(...pictures(p));
      made.push(new ol.layer.Vector({ source: new ol.source.Vector({ features: shapesOf(c.data) }), style: shapeStyle }));
    }
    const layer = new ol.layer.Group({ layers: made, visible: l.visible, opacity: l.opacity });
    userLayers.set(id, layer);
    user.setLayers(new ol.Collection(S.doc.layers.map((x) => userLayers.get(x.id)).filter(Boolean)));
  }
  function shapesOf(data) {
    const line = (pts) => path(pts.map(([x, y]) => [y, x]));
    // Areas have edges straight in longitude and latitude. On a polar map the other pole is infinitely far away.
    const polar = { "EPSG:3413": 1, "EPSG:3031": -1 }[crs.getCode()] ?? 0;
    const edge = (ring) => ring.flatMap(([x, y], i) => {
      const [u, v] = ring[i + 1] ?? [x, y], n = Math.max(1, Math.ceil(Math.max(Math.abs(u - x), Math.abs(v - y)) / 3));
      return Array.from({ length: n }, (_, k) => { const lat = y + (v - y) * k / n; return xy([polar && lat * polar < -50 ? -50 * polar : lat, x + (u - x) * k / n]); });
    }).filter(Boolean);
    return data.features.flatMap((f) => {
      const g = f.geometry; let made = null;
      if (g.type === "Point") { const c = xy([g.coordinates[1], g.coordinates[0]]); made = c && new ol.geom.Point(c); }
      else if (g.type === "MultiPoint") made = new ol.geom.MultiPoint(g.coordinates.map(([x, y]) => xy([y, x])).filter(Boolean));
      else if (g.type === "LineString") made = new ol.geom.LineString(line(g.coordinates));
      else if (g.type === "MultiLineString") made = new ol.geom.MultiLineString(g.coordinates.map(line).filter((l) => l.length > 1));
      else if (g.type === "Polygon" || g.type === "MultiPolygon") made = new ol.geom.MultiPolygon((g.type === "Polygon" ? [g.coordinates] : g.coordinates).map((p) => p.map(edge).filter((r) => r.length > 3)).filter((p) => p.length));
      return made ? [new ol.Feature({ geometry: made, ...f.properties })] : [];
    });
  }
  function shapeStyle(f, res) {
    const g = f.getGeometry(), dot = g.getType().endsWith("Point"), name = f.get("label"), big = dot || ol.extent.getWidth(g.getExtent()) / res > 60;
    return new Style({ stroke: f.get("stroke") ? new Stroke({ color: f.get("stroke"), width: Number(f.get("width") ?? 1.3), lineDash: f.get("dash") }) : undefined, fill: f.get("fill") ? new Fill({ color: f.get("fill") }) : undefined,
      image: dot ? new Dot({ radius: f.get("radius") ?? 4, fill: new Fill({ color: f.get("color") ?? "#55626e" }), stroke: new Stroke({ color: "#fff", width: 1 }) }) : undefined, text: name && big ? words(name, dot ? "#17212b" : f.get("stroke"), dot ? -11 : 0) : undefined });
  }
  function drawLegend() {
    const parts = [];
    for (const l of S.doc.layers) { const g = l.visible && S.content[l.id]?.legend; if (g) parts.push(ramp(g)); }
    refill(legend, ...parts);
  }
  const ramp = (g) => h("div", {}, g.title, g.colors.length ? h("div.ramp", {}, g.colors.map((c) => h("i", { style: { background: c } }))) : null, h("div.lims", {}, g.limits.filter((_, i) => i % Math.ceil(g.limits.length / 5) === 0).map((v) => h("span", {}, String(v)))));
  let imageryKey = "";
  function drawImagery() {
    const v = S.doc.view, code = crs.getCode().split(":")[1], can = ["3857", "4326", "3413", "3031"].includes(code), on = v.base === "satellite";
    const date = new Date(Math.min(S.when, Date.now() - 864e5)).toISOString().slice(0, 10), layer = v.base === "daily" ? "VIIRS_SNPP_CorrectedReflectance_TrueColor" : "BlueMarble_ShadedRelief_Bathymetry";
    const show = on || v.base === "daily", key = `${show}${can ? code : 3857}${layer}${v.base === "daily" ? date : ""}`;
    imagery.setVisible(show); edgeLayer.setVisible(show || v.edges === true);
    if (!show || key === imageryKey && imagery.getSource()) return;
    imageryKey = key;
    imagery.setSource(new ol.source.ImageWMS({ url: `https://gibs.earthdata.nasa.gov/wms/epsg${can ? code : 3857}/best/wms.cgi`, params: { LAYERS: layer, FORMAT: "image/jpeg", ...(v.base === "daily" ? { TIME: date } : {}) }, ratio: 1.1, projection: `EPSG:${can ? code : 3857}`, attributions: "Imagery: NASA GIBS" }));
  }

  // ---- plots
  let W = 900;
  const H = 200, L = 50, R = 14, T = 12, B = 26;
  const ticks = (a, b, n) => { const s = (b - a) / n, p = 10 ** Math.floor(Math.log10(s)), k = [1, 2, 2.5, 5, 10].find((m) => m * p >= s) * p; const out = []; for (let v = Math.ceil(a / k - 1e-9) * k; v <= b + k * 1e-9; v += k) out.push(Number(v.toPrecision(12))); return out; };
  function timeTicks(a, b) { const s = [1, 2, 5, 10, 15, 30, 60, 120, 180, 360, 720, 1440].find((m) => (b - a) / (m * 60000) <= 9) ?? 2880, k = s * 60000, out = []; for (let v = Math.ceil(a / k) * k; v <= b; v += k) out.push(v); return out; }
  let plotX = null;
  function frame({ x0, x1, y0, y1, yLabel, xLabel, time, body, picture, aria }) {
    const X = (v) => L + (W - L - R) * (v - x0) / (x1 - x0 || 1), Y = (v) => H - B - (H - T - B) * (v - y0) / (y1 - y0 || 1);
    let s = picture ? `<image href="${esc(picture)}" x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" preserveAspectRatio="none"/>` : "";
    for (const v of ticks(y0, y1, 5)) s += `<path d="M${L} ${Y(v).toFixed(1)}H${W - R}" stroke="#17212b22"/><text x="${L - 7}" y="${Y(v) + 4}" text-anchor="end">${v.toLocaleString("en-US")}</text>`;
    for (const v of time ? timeTicks(x0, x1) : ticks(x0, x1, 8)) s += `<text x="${X(v)}" y="${H - 8}" text-anchor="middle">${time ? clock(v) : v}</text>`;
    s += body(X, Y);
    if (time && S.when >= x0 && S.when <= x1) s += `<path class="now" d="M${X(S.when)} ${T}V${H - B}" stroke="#17212b" stroke-width="1.5"/>`;
    plotEl.innerHTML = `<div class="soft">${esc(yLabel)}${xLabel ? ` by ${esc(xLabel)}` : ""}</div><svg role="img" aria-label="${esc(aria ?? yLabel)}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${s}<path class="cross" stroke="#55626e" stroke-dasharray="3 3"/></svg>`;
    plotX = { X, Y, x0, x1, y0, y1, time };
    return plotEl.querySelector("svg");
  }
  const toData = (svg, e) => { const r = svg.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * W, y = (e.clientY - r.top) / r.height * H; return [plotX.x0 + (x - L) / (W - L - R) * (plotX.x1 - plotX.x0), plotX.y0 + (H - B - y) / (H - T - B) * (plotX.y1 - plotX.y0)]; };
  function hover(svg, text) { // crosshair, and the same moment on the map
    svg.addEventListener("pointermove", (e) => {
      if (svg.dataset.drag) return;
      const [x] = toData(svg, e), d = facts(), cross = svg.querySelector(".cross");
      if (x < plotX.x0 || x > plotX.x1) return;
      cross.setAttribute("d", `M${plotX.X(x)} ${T}V${H - B}`);
      if (plotX.time && d?.track) { const m = (x - d.takeoff_ms) / 60000; if (m >= 0 && m <= d.total_min) { pin = at(d.track, m); drawPlanes(); } }
      say(text(x));
    });
    svg.addEventListener("pointerleave", () => { pin = null; drawPlanes(); say(); svg.querySelector(".cross")?.setAttribute("d", ""); });
    if (plotX.time) svg.addEventListener("click", (e) => { if (!svg.dataset.moved) setWhen(toData(svg, e)[0]); delete svg.dataset.moved; });
  }
  const visible = () => S.doc.flights.filter((f) => S.F[f.id]?.track && (f.visible || f.id === S.flight));
  const order = () => visible().sort((a, b) => (a.id === S.flight) - (b.id === S.flight));
  const poly = (pts) => pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
  function drawPlotTabs() {
    refill(plotTabs, ...PLOTS.map((p) => h("button", { role: "tab", "aria-selected": String(S.plot === p), onclick: () => { S.plot = p; drawPlot(); } }, p)),
      h("span.push.soft", {}, { Altitude: "Drag a point up or down to change its altitude", "Weather slice": "" }[S.plot] ?? ""),
      S.plot === "Sun" && h("span.row", {}, ["elevation", "azimuth"].map((k) => h("button", { "aria-pressed": String(S.sunOf === k), onclick: () => { S.sunOf = k; drawPlot(); } }, k[0].toUpperCase() + k.slice(1)))),
      S.plot === "Weather slice" && sliceLayers().length > 1 && h("select", { "aria-label": "Layer", style: { width: "auto" }, onchange: (e) => { S.sliceOf = e.target.value; drawPlot(); } }, sliceLayers().map((l) => h("option", { value: l.id, selected: l.id === sliceLayer()?.id }, l.name))));
  }
  const sliceLayers = () => S.doc.layers.filter((l) => l.kind === "weather" || (l.kind === "wms" && l.settings.url));
  const sliceLayer = () => sliceLayers().find((l) => l.id === S.sliceOf) ?? sliceLayers().find((l) => l.visible) ?? sliceLayers()[0];
  const kft = () => unit("ft")[1] / 1000, kftName = () => (unit("ft")[0] === "ft" ? "thousand ft" : "km");
  function drawPlot() {
    if (!S.doc || plotEl.querySelector("svg[data-drag]")) return;
    if (pin) { pin = null; drawPlanes(); }
    W = Math.max(320, plotEl.clientWidth || 900);
    drawPlotTabs();
    const d = facts(), t = d?.track;
    const empty = (text) => { refill(plotEl, h("div.empty", {}, text)); plotX = null; };
    if (!t) { empty(S.doc.flights.length ? "Add points to see the flight here." : "Add a flight to begin."); return; }
    const x0 = d.takeoff_ms, x1 = x0 + d.total_min * 60000;
    if (S.plot === "Altitude" || S.plot === "Weather slice") {
      const topFt = Math.ceil((Math.max(10000, ...t.ft) * 1.12) / 5000) * 5000, k = kft(), slice = S.plot === "Weather slice";
      let picture = null;
      if (slice) {
        const l = sliceLayer();
        if (!l) { empty("Add a weather layer in the Layers panel to see it under the flight."); return; }
        const key = JSON.stringify([l.id, l.settings, d.rev, topFt, l.kind === "wms" && Math.round(S.when / 60000), Object.keys(S.weather), l.stamp]);
        if (S.slice?.key !== key) {
          const mine = { key, wait: true }; S.slice = mine;
          call("slice", { layer: l.id, view: viewNow(), top_ft: topFt, flight: S.flight }).then((m) => { if (S.slice !== mine) return; S.slice = { key, ...(m.slice ?? { note: m.problem }) }; if (S.plot === "Weather slice") drawPlot(); });
          empty("Drawing…"); return;
        }
        if (S.slice.wait) { empty("Drawing…"); return; }
        if (S.slice.section) { refill(plotEl, h("img", { src: S.slice.section, alt: "Vertical section along the flight", onerror: () => empty("The service did not return a section. It needs a layer made for vertical sections.") })); plotX = null; return; }
        picture = S.slice.url;
      }
      const ground = S.ground[S.flight];
      if (!slice && ground?.rev !== d.rev && !S.ground.wait && !drag) { const id = S.flight, rev = d.rev; S.ground.wait = true; call("ground", { flight: id }).then((m) => { S.ground.wait = false; S.ground[id] = { ...m.ground, rev }; if (S.plot === "Altitude") drawPlot(); }); }
      const svg = frame({ x0, x1, y0: 0, y1: topFt * k, yLabel: `Altitude (${kftName()})`, xLabel: zoneName(), time: true, picture, aria: "Altitude by time", body: (X, Y) => {
        let s = "";
        if (!slice && ground?.ft?.some((v) => v !== null)) s += `<polygon points="${poly([[X(x0), Y(0)], ...ground.min.map((m, i) => [X(x0 + m * 60000), Y((ground.ft[i] ?? 0) * k)]), [X(x1), Y(0)]])}" fill="#b9a98a88"/>`;
        if (!slice) for (const [step, a, b] of d.marks) if (S.steps.has(step) && !d.stale && b > a) s += `<rect x="${X(x0 + a * 60000)}" y="${T}" width="${Math.max(2, X(x0 + b * 60000) - X(x0 + a * 60000))}" height="${H - T - B}" fill="#fdf3d7" style="mix-blend-mode:multiply"/>`;
        for (const f of order()) {
          const g = S.F[f.id], on = f.id === S.flight, pts = [];
          g.track.min.forEach((m, i) => { const ms = g.takeoff_ms + m * 60000; if (ms >= x0 - 1 && ms <= x1 + 1) pts.push([X(ms), Y(g.track.ft[i] * k)]); });
          if (on && slice) s += `<polyline points="${poly(pts)}" fill="none" stroke="#fff" stroke-width="5"/>`;
          s += `<polyline points="${poly(pts)}" fill="none" stroke="${esc(f.color)}" stroke-width="${on ? 2.5 : 1.5}" opacity="${on ? 1 : 0.55}" vector-effect="non-scaling-stroke"/>`;
        }
        d.rows.forEach((r, i) => { if (r.min === null || r.min === undefined || r.alt_ft === null || typeof r.alt_ft !== "number") return; const on = r.ref && S.sel.has(r.ref), can = r.edit?.includes("alt_ft") && !slice; s += `<circle ${can ? `class="pt" data-row="${i}"` : ""} cx="${X(x0 + r.min * 60000)}" cy="${Y(r.alt_ft * k)}" r="${on ? 6 : 4}" fill="${esc(active().color)}" stroke="${on ? "#e0a800" : "#fff"}" stroke-width="2"/>`; });
        return s;
      } });
      hover(svg, (ms) => { const m = (ms - x0) / 60000, q = at(t, m), g = !slice && ground?.ft ? interp(m, ground.min, ground.ft.map((v) => v ?? 0)) : null; return `${clock(ms)} ${zoneName()}   ${withUnit(q[2], "ft")}${g !== null ? `, ${withUnit(q[2] - g, "ft")} above ground` : ""}   ${spot(q)}`; });
      svg.addEventListener("pointerdown", (e) => {
        const c = e.target.closest?.(".pt"); if (!c) return;
        const r = d.rows[Number(c.dataset.row)], u = unit("ft")[1] === 1 ? 100 : 100 / 3.048; let ft = r.alt_ft;
        svg.dataset.drag = "1"; svg.setPointerCapture(e.pointerId);
        const move = (ev) => { ft = Math.max(0, Math.round(toData(svg, ev)[1] / k / u) * u); c.setAttribute("cy", plotX.Y(ft * k)); say(`${r.name}: ${withUnit(ft, "ft")}`); svg.dataset.moved = "1"; };
        svg.addEventListener("pointermove", move);
        svg.addEventListener("pointerup", () => { svg.removeEventListener("pointermove", move); delete svg.dataset.drag; if (ft === r.alt_ft) { drawPlot(); return; } if (r.step === null) run("set_start", { flight: S.flight, values: { altitude_ft: ft } }); else run("set_step", { flight: S.flight, step: r.step, values: { altitude_ft: Math.round(ft) } }); }, { once: true });
      });
      if (slice && S.slice) plotEl.append(h("div.row.soft", {}, S.slice.legend ? h("div", { style: { width: "320px" } }, ramp(S.slice.legend)) : null, S.slice.note));
    } else if (S.plot === "Sun") {
      const el = S.sunOf === "elevation", vals = (g) => g.sun?.[S.sunOf] ?? [], all = order().flatMap((f) => vals(S.F[f.id]));
      if (!all.length) { empty("The sun is worked out when the drag ends."); return; }
      const svg = frame({ x0, x1, y0: el ? Math.min(0, ...all) : 0, y1: el ? Math.max(10, ...all) * 1.05 : 360, yLabel: el ? "Sun elevation (deg)" : "Sun azimuth (deg true)", xLabel: zoneName(), time: true, body: (X, Y) => order().map((f) => {
        const g = S.F[f.id]; if (!g.sun) return ""; const on = f.id === S.flight;
        const runs = []; let last = null;
        g.sun.min.forEach((m, i) => { const ms = g.takeoff_ms + m * 60000, v = vals(g)[i]; if (ms < x0 || ms > x1) return; if (last === null || (!el && Math.abs(v - last) > 180)) runs.push([]); runs.at(-1).push([X(ms), Y(v)]); last = v; }); // the azimuth starts again at north
        return runs.map((pts) => `<polyline points="${poly(pts)}" fill="none" stroke="${esc(f.color)}" stroke-width="${on ? 2.5 : 1.5}" opacity="${on ? 1 : 0.55}"/>`).join("");
      }).join("") });
      hover(svg, (ms) => { const m = (ms - x0) / 60000; return d.sun ? `${clock(ms)} ${zoneName()}   sun ${interp(m, d.sun.min, d.sun.elevation).toFixed(1)}° up at ${whole(interp(m, d.sun.min, d.sun.turn))}°` : clock(ms); });
    } else if (S.plot === "Altitude by latitude") {
      const k = kft(), fs = order(), lat = fs.flatMap((f) => S.F[f.id].track.lat), ft = fs.flatMap((f) => S.F[f.id].track.ft), pad = Math.max(0.05, (Math.max(...lat) - Math.min(...lat)) * 0.04);
      const svg = frame({ x0: Math.min(...lat) - pad, x1: Math.max(...lat) + pad, y0: 0, y1: Math.max(10000, ...ft) * 1.1 * k, yLabel: `Altitude (${kftName()})`, xLabel: "latitude (deg)", body: (X, Y) => fs.map((f) => { const g = S.F[f.id].track, on = f.id === S.flight; return `<polyline points="${poly(g.lat.map((v, i) => [X(v), Y(g.ft[i] * k)]))}" fill="none" stroke="${esc(f.color)}" stroke-width="${on ? 2.5 : 1.5}" opacity="${on ? 1 : 0.55}"/>`; }).join("") + d.rows.filter((r) => r.lat !== null && typeof r.alt_ft === "number").map((r) => `<circle cx="${X(r.lat)}" cy="${Y(r.alt_ft * k)}" r="4" fill="${esc(active().color)}" stroke="#fff" stroke-width="2"/>`).join("") });
      hover(svg, (v) => `Latitude ${v.toFixed(2)}°`);
    } else {
      const others = visible().filter((f) => f.id !== S.flight), pairs = [];
      for (const f of others) {
        const g = S.F[f.id], a = Math.max(x0, g.takeoff_ms), b = Math.min(x1, g.takeoff_ms + g.total_min * 60000);
        if (b <= a) continue;
        const apart = (ms) => { const p = at(t, (ms - x0) / 60000), q = at(g.track, (ms - g.takeoff_ms) / 60000); return [ms, leg(p, q).nmi, Math.abs(p[2] - q[2])]; };
        const pts = Array.from({ length: 241 }, (_, i) => apart(a + (b - a) * i / 240)), closest = [];
        // Aircraft that meet head-on are closest for a moment only, so look between the samples too.
        for (let i = 1; i < 240; i++) if (pts[i][1] <= pts[i - 1][1] && pts[i][1] <= pts[i + 1][1]) {
          let lo = pts[i - 1][0], hi = pts[i + 1][0];
          while (hi - lo > 500) { const third = (hi - lo) / 3; if (apart(lo + third)[1] < apart(hi - third)[1]) hi -= third; else lo += third; }
          closest.push(apart((lo + hi) / 2));
        }
        pairs.push({ f, pts: [...pts, ...closest].sort((p, q) => p[0] - q[0]) });
      }
      if (!pairs.length) { empty(others.length ? "These flights are never in the air together." : "Add a second flight to see how far apart they are."); return; }
      const u = unit("nmi"), topN = Math.max(...pairs.flatMap((p) => p.pts.map((q) => q[1]))) * u[1] * 1.05;
      const svg = frame({ x0, x1, y0: 0, y1: topN || 1, yLabel: `Distance from ${active().name} (${u[0]})`, xLabel: zoneName(), time: true, body: (X, Y) => pairs.map(({ f, pts }) => { const min = pts.reduce((a, b) => (b[1] < a[1] ? b : a)); return `<polyline points="${poly(pts.map((p) => [X(p[0]), Y(p[1] * u[1])]))}" fill="none" stroke="${esc(f.color)}" stroke-width="2.5"/><circle cx="${X(min[0])}" cy="${Y(min[1] * u[1])}" r="5" fill="${esc(f.color)}" stroke="#fff" stroke-width="2"/>`; }).join("") });
      hover(svg, (ms) => `${clock(ms)} ${zoneName()}   ${pairs.map(({ f, pts }) => { const p = pts.reduce((a, b) => (Math.abs(b[0] - ms) < Math.abs(a[0] - ms) ? b : a)); return `${f.name} ${withUnit(p[1], "nmi")}, ${withUnit(p[2], "ft")} ${p[2] ? "apart in height" : ""}`; }).join("   ")}`);
    }
  }
  let playing = null;
  /** First takeoff to last landing of the flights near the chosen one in time. */
  function span() { const me_ = facts(), t = visible().map((f) => S.F[f.id]).filter((d) => !me_?.track || Math.abs(d.takeoff_ms - me_.takeoff_ms) < 864e5); return t.length ? [Math.min(...t.map((d) => d.takeoff_ms)), Math.max(...t.map((d) => d.takeoff_ms + d.total_min * 60000))] : null; }
  let whenTimer = null;
  function setWhen(ms) {
    S.when = ms; S.timed = true; drawSlider(); drawPlanes();
    if (plotX?.time) { const line = plotEl.querySelector(".now"); if (ms >= plotX.x0 && ms <= plotX.x1) { if (line) line.setAttribute("d", `M${plotX.X(ms)} ${T}V${H - B}`); else drawPlot(); } else line?.remove(); }
    clearTimeout(whenTimer); whenTimer = setTimeout(() => { refreshLayers(); if (S.plot === "Weather slice" && sliceLayer()?.kind === "wms") drawPlot(); }, 250);
  }
  function drawSlider() {
    const s = span();
    if (!s) { refill(slider); return; }
    const old = slider.querySelector("input");
    if (old && old === root.getRootNode().activeElement) { old.value = S.when; slider.querySelector(".mono").textContent = `${day(S.when)} ${clock(S.when)} ${zoneName()}`; return; }
    refill(slider, h("button", { onclick: play }, playing ? "Pause" : "Play"), h("label.soft", { for: `${me}time` }, "Time"), h("input", { id: `${me}time`, type: "range", min: s[0], max: s[1], step: 60000, value: S.when, oninput: (e) => setWhen(Number(e.target.value)) }), h("span.mono", {}, `${day(S.when)} ${clock(S.when)} ${zoneName()}`));
  }
  function play() {
    if (playing) { clearInterval(playing); playing = null; drawSlider(); refreshLayers(); return; }
    const s = span(); if (!s) return;
    if (S.when >= s[1] - 60000) S.when = s[0];
    playing = setInterval(() => { S.when += (s[1] - s[0]) / 240; if (S.when >= s[1]) { S.when = s[1]; play(); } drawSlider(); drawPlanes(); const line = plotEl.querySelector(".now"); if (plotX?.time && line && S.when >= plotX.x0 && S.when <= plotX.x1) line.setAttribute("d", `M${plotX.X(S.when)} ${T}V${H - B}`); }, 80);
    drawSlider();
  }

  // ---- header and totals
  const btn = (text, act, more = {}) => h(`button${more.main ? ".main" : ""}${more.add ? ".add" : ""}`, { onclick: act, disabled: !!more.off, title: more.title, "aria-pressed": more.on === undefined ? undefined : String(more.on) }, text);
  const pick = (id) => { choose(id); S.box = null; S.reports = {}; draw(); const e = extentOf(false); if (!ol.extent.isEmpty(e) && !ol.extent.intersects(e, map.getView().calculateExtent(map.getSize()))) fit(); refreshLayers(); };
  function drawTop() {
    refill(top, h("input.title", { value: S.doc.name, "data-key": "title", "aria-label": "Name of the plan", onchange: (e) => run("set_document", { values: { name: e.target.value.trim() || "Untitled" } }) }),
      h("span.soft", {}, S.file ? `${S.file}${S.changed ? ", with changes" : ", saved"}` : S.changed ? "Not saved" : ""),
      ...S.doc.flights.map((f) => h("button.chip", { "aria-pressed": String(f.id === S.flight), onclick: () => pick(f.id) }, h("span.dot", { style: { background: f.color } }), `${f.name}, ${S.cat.aircraft[f.aircraft] ?? f.aircraft}`)),
      btn("Add flight", flightDialog, { add: true }), h("span.push"),
      btn("Undo", () => run("undo"), { off: !S.undo }), btn("Redo", () => run("redo"), { off: !S.redo }), btn("Open", openDialog), h("button.main", { onclick: () => save() }, "Save"), h("button", { onclick: () => save(true), "aria-label": "Save with another name" }, "Save as"));
  }
  function drawSums() {
    const f = active(), d = facts(), item = (name, value) => h("div", {}, h("span", {}, name), value instanceof Node ? value : h("b", {}, value));
    const parts = [];
    if (f) {
      const ms = f.takeoff_time ? Date.parse(f.takeoff_time) : null;
      parts.push(item(`Takeoff (${zoneName()})`, h("input", { "data-key": "takeoff", "aria-label": "Takeoff time", value: ms ? `${day(ms)} ${clock(ms)}` : "", placeholder: "2027-06-15 16:00", onchange: (e) => { const t = fromZone(e.target.value); if (t === null) { tell("Write the takeoff time as 2027-06-15 16:00.", true); drawSums(); } else run("set_flight", { flight: f.id, values: { takeoff_time: new Date(t).toISOString() } }); } })));
      if (d?.total_min) {
        const land = d.takeoff_ms + d.total_min * 60000;
        parts.push(item("Landing", `${day(land) !== day(d.takeoff_ms) ? `${day(land).slice(5)} ` : ""}${clock(land)}`), item("Flight time", hm(d.total_min)), item("Distance", withUnit(d.total_nmi, "nmi", 0)));
        if (d.endurance_min) parts.push(item("Endurance left", `${((d.endurance_min - d.total_min) / 60).toFixed(1)} of ${(d.endurance_min / 60).toFixed(1)} h`));
      }
    }
    const zones = ["UTC", ...(Intl.supportedValuesOf?.("timeZone") ?? []).filter((z) => z !== "UTC")], own = Intl.DateTimeFormat().resolvedOptions().timeZone;
    parts.push(h("span.push"), h("label", {}, "Times", h("br"), h("select", { "data-key": "zone", onchange: (e) => { S.zone = e.target.value; setView({ time_zone: S.zone }); draw(); } }, [...new Set(["UTC", own, ...zones])].map((z) => h("option", { value: z, selected: z === S.zone }, z === own ? `${z} (yours)` : z)))),
      h("label", {}, "Units", h("br"), h("select", { "data-key": "units", onchange: (e) => run("set_document", { values: { units: e.target.value } }) }, [["aviation", "Aviation (nmi, ft, kt)"], ["metric", "Metric (km, m, m/s)"]].map(([v, t]) => h("option", { value: v, selected: v === S.doc.units }, t)))));
    refill(sums, ...parts);
  }
  /** Show times and columns as the plan says. */
  function useView() {
    const zone = S.doc.view.time_zone ?? "UTC";
    try { new Intl.DateTimeFormat("en", { timeZone: zone }); S.zone = zone; } catch { S.zone = "UTC"; } // a browser may not know the zone
    S.columns = new Set(S.doc.view.columns ?? []);
  }
  const setView = (values) => { Object.assign(S.doc.view, values); call("set_view", { values }); };

  // ---- panels
  function drawPanel() {
    if (!S.doc) return;
    // Keep the box being typed in, and what is in it, when the panel is drawn again.
    const root_ = root.getRootNode(), on = root_.activeElement, key = root.contains(on) ? on.dataset?.key : null, typed = key && on.value !== undefined && on.type !== "checkbox" && on.tagName !== "SELECT" && on.value !== on.defaultValue_ ? on.value : null, place = key && on.selectionStart;
    const scroll = panel.scrollTop;
    refill(sideTabs, ...TABS.map((t) => h("button", { role: "tab", "aria-selected": String(S.tab === t), onclick: () => { S.tab = t; draw(); } }, t)));
    drawTop(); drawSums();
    refill(panel, h("datalist", { id: `${me}places` }, [...Object.keys(S.pos), ...new Set(S.doc.flights.flatMap((f) => [f.start, f.finish]).filter((x) => typeof x === "string"))].map((n) => h("option", { value: n }))), ...{ Waypoints: waypoints, Maneuvers: maneuvers, Survey: survey, Layers: layersPanel, Flights: flightsPanel, Export: exportPanel }[S.tab]().flat(9).filter(Boolean));
    panel.style.maxHeight = `${model.get("height") + 250}px`; panel.scrollTop = scroll;
    for (const i of root.querySelectorAll("input[data-key]")) i.defaultValue_ = i.value;
    if (key && !dialogNow) { const e = [...root.querySelectorAll("[data-key]")].find((x) => x.dataset.key === key); if (e) { if (typed !== null) e.value = typed; e.focus({ preventScroll: true }); try { e.setSelectionRange(place, place); } catch { /* not a text box */ } } }
  }
  const section = (title, buttons, ...kids) => h("div.sect", {}, h("div.row", {}, h("h3", {}, title), h("span.push"), buttons), ...kids);

  function selectionBar() {
    const n = S.sel.size; if (!n) return null;
    const refs = [...S.sel], steps = [...S.steps];
    return h("div.picked", {}, h("b", {}, `${n} selected`),
      btn("Move", () => ask("Move the selected points", [{ key: "distance_nmi", label: "Distance", kind: "distance", default: 10 }, { key: "bearing", label: "Direction (deg true)", kind: "number", default: 0 }], "shift", { refs, flight: S.flight }, { ok: "Move" })),
      btn("Rotate", () => ask("Rotate the selected points", [{ key: "angle", label: "Angle (deg, clockwise)", kind: "number", default: 10 }, { key: "about", label: "Around", kind: "choice", choices: pointChoices(), blank: "their middle" }], "rotate", (v) => ({ refs, flight: S.flight, angle: v.angle, about: v.about || null }), { ok: "Rotate" })),
      btn("Reverse", () => run("reverse", { flight: S.flight, steps }), { off: !steps.length }),
      btn("Snap", () => ask("Move onto a track", [{ key: "to", label: "Track of", kind: "flight", blank: "the nearest other flight" }], "snap", (v) => ({ refs, flight: S.flight, to: v.to || null }), { ok: "Snap" })),
      btn("Change", () => dialog({ title: "Change the selected steps", specs: [{ key: "altitude_ft", label: "Altitude", kind: "number" }, { key: "speed_kt", label: "True airspeed", kind: "number" }, { key: "hold_min", label: "Hold (min)", kind: "number" }], intro: "Blank settings stay as they are.", ok: "Change", submit: async (v) => { const m = await run("set_steps", { flight: S.flight, steps, values: Object.fromEntries(Object.entries(v).filter(([, x]) => x !== null)) }, { quiet: true }); return m.problem; } }), { off: !steps.length }),
      btn("Delete", removePicked));
  }
  const pointChoices = () => (facts()?.handles ?? []).map((x) => [x.ref, x.name]).concat(Object.keys(S.pos).map((n) => [`p:${n}`, n]));
  function toggle(ref, step, e) {
    const id = ref ?? null;
    if (e?.shiftKey || e?.target?.type === "checkbox") {
      const rows = (facts()?.rows ?? []).filter(ofPlace), had = new Set(rows.filter((r) => S.steps.has(r.step)).map((r) => r.step));
      if (id?.startsWith("p:") && step !== null) { // rows at one place are chosen one by one
        if (!had.delete(step)) { had.add(step); S.sel.add(id); } else if (!rows.some((r) => r.ref === id && had.has(r.step))) S.sel.delete(id);
      } else if (id && S.sel.has(id)) S.sel.delete(id); else if (id) S.sel.add(id);
      syncSteps();
      for (const r of rows) if (had.has(r.step) && S.sel.has(r.ref)) S.steps.add(r.step);
    } else { S.sel = new Set(id ? [id] : []); S.steps = new Set(step === null || step === undefined ? [] : [step]); }
    draw();
  }
  function waypoints() {
    const f = active(), d = facts();
    if (!f) return [h("div.empty", {}, h("p", {}, "There is no flight yet."), btn("Add flight", flightDialog, { main: true }), " ", btn("Open a file", openDialog))];
    const extra = Object.keys(COLUMNS).filter((c) => S.columns.has(c)), unitFor = { leg_nmi: "nmi", total_nmi: "nmi", ground_kt: "kt", headwind_kt: "kt" };
    const chosen = (r) => (ofPlace(r) || !r.ref ? S.steps.has(r.step) : S.sel.has(r.ref));
    const rows = (d?.rows ?? []).map((r, i) => {
      const cell = (k, u, text) => {
        if (!r.edit?.includes(k)) return h("td", {}, text);
        return h("td", {}, h("input", { value: text, "data-key": `w${i}-${k}`, "aria-label": `${r.name} ${k}`, onfocus: () => {}, onchange: (e) => setRow(r, k, e.target.value, u) }));
      };
      return h(`tr${chosen(r) ? ".on" : ""}`, { onclick: (e) => { if (e.target.tagName !== "INPUT") toggle(r.ref, r.step, e); } },
        h("td", {}, r.ref ? h("input", { type: "checkbox", checked: chosen(r), "aria-label": `Select ${r.name}`, onchange: (e) => toggle(r.ref, r.step, e) }) : ""),
        r.step !== null && r.ref?.startsWith("s:") && f.steps[r.step].do !== "pattern" ? h("td.l", {}, h("input", { value: r.name, "data-key": `w${i}-name`, "aria-label": "Name", onchange: (e) => run("set_step", { flight: f.id, step: r.step, values: { name: f.steps[r.step].do === "line" ? e.target.value.replace(/ (start|end)$/, "") : e.target.value } }) })) : h("td.l", {}, r.name, r.times > 1 ? h("span.soft", {}, ` ×${r.times}`) : ""),
        cell("lat", null, degrees(r.lat, false)), cell("lon", null, degrees(r.lon, true)), cell("alt_ft", "ft", shown(r.alt_ft, "ft")), cell("kt", "kt", shown(r.kt, "kt")), cell("hold", null, shown(r.hold)), h("td", {}, r.min === null || r.min === undefined || !d.takeoff_ms ? "" : clock(d.takeoff_ms + r.min * 60000)),
        extra.map((c) => (c === "comment" && r.step !== null ? h("td.l", {}, h("input", { value: r.comment ?? "", "data-key": `w${i}-c`, "aria-label": "Comment", onchange: (e) => run("set_step", { flight: f.id, step: r.step, values: { comment: e.target.value } }) })) : h("td", {}, shown(r[c], unitFor[c] ?? null, unitFor[c] ? undefined : 1)))));
    });
    return [selectionBar(), h("div.scroll", {}, h("table", {}, h("thead", {}, h("tr", {}, h("th", {}), h("th.l", {}, "Name"), h("th", {}, "Lat"), h("th", {}, "Lon"), h("th", {}, `Alt (${unit("ft")[0]})`), h("th", {}, S.doc.units === "metric" ? "m/s" : "Kt"), h("th", {}, "Hold"), h("th", {}, zoneName()), extra.map((c) => h("th", {}, COLUMNS[c] + (unitFor[c] ? ` (${unit(unitFor[c])[0]})` : ""))))), h("tbody", {}, rows))),
      h("div.row", {}, btn("Add point", pointDialog), btn("Add line", lineDialog), btn("Paste rows", () => ask("Paste rows", [{ key: "text", label: "One point per line: name, latitude, longitude, altitude", kind: "area_text", placeholder: "A, 36.5, -119.2, 60000" }], "paste_rows", { flight: f.id, at: nextStep() }, { ok: "Add" })),
        btn("Columns", (e) => dialog({ title: "Columns", specs: [{ key: "on", label: "Also show", kind: "many", choices: Object.values(COLUMNS), default: [...S.columns].map((c) => COLUMNS[c]) }, { key: "coords", label: "Write positions as", kind: "choice", default: S.doc.view.coords ?? "decimal", choices: Object.entries(COORDS) }], submit: (v) => { setView({ coords: v.coords }); S.columns = new Set(Object.keys(COLUMNS).filter((c) => v.on.includes(COLUMNS[c]))); setView({ columns: [...S.columns] }); drawPanel(); } })), btn("Reverse all", () => run("reverse", { flight: f.id }))),
      checksSection()];
  }
  function setRow(r, k, text, u) {
    if (k === "lat" || k === "lon") run("set_position", { ref: r.ref, text: k === "lat" ? `${text}, ${r.lon}` : `${r.lat}, ${text}`, flight: S.flight }).then(drawPanel);
    else if (r.step === null) run("set_start", { flight: S.flight, values: { altitude_ft: parsed(text, u) } }).then(drawPanel);
    else run("set_step", { flight: S.flight, step: r.step, values: { [{ alt_ft: "altitude_ft", kt: "speed_kt", hold: "hold_min" }[k]]: parsed(text, u) ?? "" } }).then(drawPanel);
  }
  function checksSection() {
    return section("Checks", h("span.row", {}, btn("Check terrain", () => run("check_terrain")), btn("Check airspace", () => run("check_airspace"))),
      h("ul.checks", {}, S.checks.length ? S.checks.map((c) => h(`li.${c.level}`, {}, c.text)) : h("li.ok", {}, "Within every aircraft's ceiling and endurance, and no aircraft come close to each other.")),
      !S.checks.some((c) => c.about) && h("p.soft", {}, "Terrain and US airspace have not been checked since the last change."));
  }
  function pointDialog() {
    if (!needFlight()) return;
    dialog({ title: "Add a point", ok: "Add", specs: [
      { key: "how", label: "Give", kind: "choice", default: "position", choices: [["position", "a position or place"], ["distance", "distance and direction"], ["minutes", "time and direction"]] },
      { key: "at", label: "Position", kind: "place", when: (v) => v.how === "position" }, { key: "distance_nmi", label: "Distance", kind: "distance", default: 50, when: (v) => v.how === "distance" }, { key: "minutes", label: "Time (min)", kind: "number", default: 10, when: (v) => v.how === "minutes" },
      { key: "bearing", label: "Direction (deg)", kind: "number", default: 90, when: (v) => v.how !== "position" }, { key: "reference", label: "Measured from", kind: "choice", default: "true", choices: [["true", "true north"], ["magnetic", "magnetic north"], ["track", "the last leg"], ["sun", "the sun"]], when: (v) => v.how !== "position" },
      { key: "altitude_ft", label: "Altitude (ft)", kind: "number", help: "blank: as before" }, { key: "name", label: "Name", kind: "text" }],
    submit: async (v) => {
      const more = { altitude_ft: v.altitude_ft, name: v.name ?? "" };
      const m = v.how === "position" ? await run("add_steps", { flight: S.flight, steps: [{ do: "waypoint", at: v.at ?? "", ...clean(more) }], at: nextStep() }, { quiet: true })
        : await run("add_by_distance", { flight: S.flight, bearing: v.bearing, reference: v.reference, distance_nmi: v.how === "distance" ? v.distance_nmi : null, minutes: v.how === "minutes" ? v.minutes : null, after: S.steps.size ? Math.max(...S.steps) : null, ...more }, { quiet: true });
      return m.problem;
    } });
  }
  function lineDialog() {
    if (!needFlight()) return;
    ask("Add a flight line", [{ key: "at", label: "Position", kind: "place", default: centerText() }, { key: "from_center", label: "That is the line's", kind: "choice", default: "middle", choices: ["middle", "start"] }, { key: "length_nmi", label: "Length", kind: "distance", default: 60 },
      { key: "heading", label: "Heading (deg)", kind: "number", default: 90 }, { key: "toward_sun", label: "Measured from", kind: "choice", default: "true north", choices: ["true north", "the sun"], help: "from the sun, 0 flies toward it" }, { key: "altitude_ft", label: "Altitude (ft)", kind: "number", help: "blank: the flight's usual" }, { key: "name", label: "Name", kind: "text" }],
    "add_line", (v) => ({ flight: S.flight, ...v, name: v.name ?? "", from_center: v.from_center === "middle", toward_sun: v.toward_sun === "the sun", before: nextStep() }), { ok: "Add" });
  }
  const centerText = () => { const c = centerLatLon(); return `${c[0].toFixed(3)}, ${c[1].toFixed(3)}`; };

  // Maneuvers
  function summary(s) {
    if (s.do === "pattern") return S.cat.patterns[s.pattern.kind]?.label ?? s.pattern.kind;
    if (s.do === "line") return `${placeText(s.from)} to ${placeText(s.to)}, ${withUnitAny(s.altitude_ft, "ft")}`;
    return kindOf(s).settings.filter((x) => s[x.key] !== undefined && x.key !== "name" && x.kind !== "data").map((x) => { const u = unitOf(x), v = s[x.key]; return x.kind === "yes_no" ? x.label.toLowerCase() : u ? withUnitAny(v, u) : x.kind === "place" ? placeText(v) : `${x.label.replace(/ \(.*\)$/, "").toLowerCase()} ${v}`; }).join(", ");
  }
  const withUnitAny = (v, u) => (typeof v === "number" ? withUnit(v, u) : String(v ?? ""));
  const OPEN = { repeat: 1, for: 1, while: 1, if: 1 }, CLOSE = { end_repeat: 1, end_for: 1, end_while: 1, end_if: 1 };
  function maneuvers() {
    const f = active(), d = facts(); if (!f) return waypoints();
    let depth = 0; const time = Object.fromEntries((d?.marks ?? []).map(([i, , b]) => [i, b]));
    const cards = f.steps.map((s, i) => {
      if (CLOSE[s.do] || s.do === "else") depth = Math.max(0, depth - 1);
      const on = S.steps.has(i), open = on && S.steps.size === 1, pad = depth * 20;
      if (OPEN[s.do] || s.do === "else") depth++;
      const title = s.do === "pattern" ? s.pattern.name || "Pattern" : s.name ? `${s.name} (${kindOf(s).label.toLowerCase()})` : kindOf(s).label;
      return h(`div.card${on ? ".on" : ""}${d?.problem_step === i ? ".bad" : ""}`, { "data-step": i, style: { marginLeft: `${pad}px` } },
        h("div.head", { onclick: (e) => { if (e.target.closest(".grip")) return; if (e.shiftKey && S.steps.size) { const a = Math.min(...S.steps, i), b = Math.max(...S.steps, i); S.steps = new Set(Array.from({ length: b - a + 1 }, (_, k) => a + k)); } else S.steps = on && S.steps.size === 1 ? new Set() : new Set([i]); S.sel = new Set((d?.handles ?? []).filter((x) => S.steps.has(stepOf(x.ref))).map((x) => x.ref)); draw(); } },
          h("span.grip", { title: "Drag to move", onpointerdown: (e) => dragCard(e, i) }, "⠿"), h("span.soft", {}, i + 1), h("button.link", { style: { textAlign: "left", color: "inherit", whiteSpace: "normal" }, "aria-expanded": String(open) }, h("b", {}, title), h("span.soft", {}, s.do === "note" ? s.text : summary(s))), h("span.mono", {}, time[i] !== undefined && d.takeoff_ms && !CLOSE[s.do] ? clock(d.takeoff_ms + time[i] * 60000) : "")),
        open && h("div", {}, stepForm(f, s, i)), d?.problem_step === i && h("p", { style: { padding: "0 12px", color: "#a3123a" } }, d.problem));
    });
    const picked = [...S.steps];
    return [h("div.row", { style: { marginBottom: "10px" } }, h("button.main", { onclick: (e) => menu(e.currentTarget, insertMenu()) }, "Insert maneuver"), h("button", { onclick: (e) => menu(e.currentTarget, [["Place in the middle of the map", Object.entries(S.cat.patterns).map(([k, p]) => [p.label, () => patternDialog(centerLatLon(), k)])], ["Moving Lines", [["Pattern file (.flt)", openDialog]]]]) }, "Pattern"),
      btn("Repeat", () => ask("Repeat the chosen maneuvers", [{ key: "kind", label: "Put in a", kind: "choice", default: "repeat", choices: [["repeat", "repeat"], ["for", "count"], ["while", "while"], ["if", "if"]] }, { key: "times", label: "Times", kind: "number", default: 2, when: (v) => v.kind === "repeat" }, { key: "variable", label: "Variable", kind: "text", default: "N", when: (v) => v.kind === "for" }, { key: "start", label: "From", kind: "number", default: 1, when: (v) => v.kind === "for" }, { key: "stop", label: "To", kind: "number", default: 3, when: (v) => v.kind === "for" }, { key: "test", label: "Condition", kind: "text", default: "minutes < 300", when: (v) => v.kind === "while" || v.kind === "if" }],
        "wrap", (v) => ({ flight: f.id, steps: picked, kind: v.kind, values: { repeat: { times: v.times }, for: { variable: v.variable, start: v.start, stop: v.stop }, while: { test: v.test }, if: { test: v.test } }[v.kind] })), { off: !picked.length, title: picked.length ? "" : "Choose maneuvers first" }),
      h("button", { onclick: (e) => menu(e.currentTarget, [["Macros", [[picked.length ? "Save the chosen maneuvers" : "Save the whole flight", () => ask("Save a macro", [{ key: "name", label: "Name", kind: "text" }], "save_macro", (v) => ({ name: v.name ?? "", flight: f.id, steps: picked.length ? picked : null }), { ok: "Save" })], ["Open a Goddard macro (.mflt)", openDialog]]], ...Object.keys(S.doc.macros).map((n) => [n, [["Insert", () => run("insert_macro", { flight: f.id, name: n, at: nextStep() })], ["Delete", () => run("delete_macro", { name: n })]]])]) }, "Macro")),
    picked.length > 1 && h("div.picked", {}, h("b", {}, `${picked.length} maneuvers`), btn("Duplicate", () => run("duplicate", { flight: f.id, steps: picked })), btn("Delete", removePicked)),
    cards.length ? cards : h("div.empty", {}, "Insert a maneuver, or draw on the map."), variablesSection(f), placesSection()];
  }
  function dragCard(e, i) {
    e.preventDefault(); e.stopPropagation();
    const grip = e.currentTarget, moved = S.steps.has(i) && S.steps.size > 1 ? [...S.steps] : [i]; let to = null;
    grip.setPointerCapture(e.pointerId);
    const cards = () => [...panel.querySelectorAll(".card[data-step]")];
    const move = (ev) => { const all = cards(); all.forEach((c) => c.classList.remove("drop")); const next = all.find((c) => { const r = c.getBoundingClientRect(); return ev.clientY < r.top + r.height / 2; }); to = next ? Number(next.dataset.step) : all.length; next?.classList.add("drop"); };
    grip.addEventListener("pointermove", move);
    grip.addEventListener("pointerup", () => { grip.removeEventListener("pointermove", move); cards().forEach((c) => c.classList.remove("drop")); if (to !== null && to !== i && to !== i + 1) run("reorder", { flight: S.flight, steps: moved, to }); }, { once: true });
  }
  function insertMenu() {
    const groups = new Map();
    for (const [k, v] of Object.entries(S.cat.steps)) { if (k === "pattern" || k === "follow") continue; if (!groups.has(v.group)) groups.set(v.group, []); groups.get(v.group).push([v.label, () => insertDialog(k)]); }
    return [...groups];
  }
  function insertDialog(k) {
    const kind = S.cat.steps[k], specs = kind.settings.filter((s) => s.kind !== "data").map((s) => ({ ...s, default: s.key === "altitude_ft" && s.required ? active().altitude_ft : undefined }));
    const put = async (v) => { const step = { do: k }; for (const [a, b] of Object.entries(v)) if (b !== null && b !== undefined && b !== false && b !== "") step[a] = b; const missing = kind.settings.find((s) => s.required && step[s.key] === undefined && s.key !== "altitude_ft"); if (missing) return `Give ${missing.label.toLowerCase()}.`; const m = await run("add_steps", { flight: S.flight, steps: [step], at: nextStep() }, { quiet: true }); return m.problem; };
    if (specs.length) dialog({ title: kind.label, specs, ok: "Insert", submit: put }); else put({});
  }
  function stepForm(f, s, i) {
    const set = (key) => (v) => run("set_step", { flight: f.id, step: i, values: { [key]: v } }).then((m) => m || drawPanel());
    const tools = h("div.row.wide", {}, btn("Up", () => run("reorder", { flight: f.id, steps: [i], to: i - 1 }), { off: i === 0 }), btn("Down", () => run("reorder", { flight: f.id, steps: [i], to: i + 2 }), { off: i === f.steps.length - 1 }), btn("Duplicate", () => run("duplicate", { flight: f.id, steps: [i] })), btn("Delete", () => remove({ steps: [i] })), s.do === "pattern" && btn("Turn into lines and points", () => run("explode", { flight: f.id, step: i })));
    if (s.do === "pattern") {
      const p = S.patterns[`${f.id}:${i}`];
      const change = (key, v) => run("set_pattern", { flight: f.id, step: i, settings: key === "name" ? { ...p.settings } : { ...p.settings, [key]: v }, name: key === "name" ? v ?? "" : p.name });
      return h("div.form", {}, field({ key: "name", label: "Name", kind: "text" }, p?.name, (v) => change("name", v), `p${i}-name`), p?.settings ? S.cat.patterns[p.kind].settings.map((x) => field(x, p.settings[x.key], (v) => change(x.key, v), `p${i}-${x.key}`)) : h("p.soft.wide", {}, "This pattern was not made with the planner's settings. Turn it into lines and points to edit it."), tools);
    }
    return h("div.form", {}, kindOf(s).settings.map((x) => (x.kind === "data" ? h("p.soft.wide", {}, `${x.label}: ${Array.isArray(s[x.key]) ? `${s[x.key].length} points` : ""}`) : field(x, s[x.key], set(x.key), `s${i}-${x.key}`))), field({ key: "comment", label: "Comment", kind: "text" }, s.comment, set("comment"), `s${i}-comment`), tools);
  }
  function variablesSection(f) {
    const vars = f.steps.map((s, i) => [s, i]).filter(([s]) => s.do === "set");
    return section("Variables", btn("Add variable", () => ask("Add a variable", [{ key: "variable", label: "Name", kind: "text", default: "LEG" }, { key: "value", label: "Value", kind: "text", default: "100" }], "add_steps", (v) => ({ flight: f.id, steps: [{ do: "set", variable: v.variable, value: parsed(v.value) }], at: 0 }), { intro: "Use it in any setting, such as =LEG / 2.", ok: "Add" })),
      vars.length ? h("div.form", { style: { marginTop: "8px" } }, vars.map(([s, i]) => field({ key: `v${i}`, label: s.variable, kind: "value" }, s.value, (v) => run("set_step", { flight: f.id, step: i, values: { value: parsed(v ?? "") } }), `v${i}`))) : h("p.soft", {}, "A variable lets one number change several maneuvers."));
  }
  function placesSection() {
    let names = Object.keys(S.doc.places);
    const col = { name: (n) => n.toLowerCase(), lat: (n) => S.pos[n]?.[0] ?? 99, lon: (n) => S.pos[n]?.[1] ?? 999, type: (n) => S.doc.places[n].kind ?? "" };
    if (S.sort) names = names.sort((a, b) => { const [x, y] = [col[S.sort.by](a), col[S.sort.by](b)]; return (x < y ? -1 : x > y ? 1 : 0) * S.sort.way; });
    const head = (k, t, l) => h(`th${l ? ".l" : ""}`, { "aria-sort": S.sort?.by === k ? (S.sort.way > 0 ? "ascending" : "descending") : undefined }, h("button", { onclick: () => { S.sort = { by: k, way: S.sort?.by === k ? -S.sort.way : 1 }; drawPanel(); } }, t, S.sort?.by === k ? (S.sort.way > 0 ? " ↑" : " ↓") : ""));
    const set = (n, values) => run("set_place", { name: n, values }).then(drawPanel);
    const cell = (n, k, text, left) => h(`td${left ? ".l" : ""}`, {}, h("input", { value: text, "data-key": `pl-${n}-${k}`, "aria-label": `${n} ${k}`, onchange: (e) => set(n, { [k]: e.target.value }) }));
    return section("Places", h("span.row", {}, btn("Add", () => placeDialog()), h("button", { onclick: (e) => menu(e.currentTarget, [["Make several places", [
      ["Along a line", () => ask("Places along a line", [{ key: "start", label: "From", kind: "place" }, { key: "end", label: "To", kind: "place" }, { key: "prefix", label: "Names start with", kind: "text", default: "D" }, { key: "interval_nmi", label: "Every", kind: "distance", default: 50 }, { key: "count", label: "or how many", kind: "number" }, { key: "offset_nmi", label: "First one after", kind: "distance", default: 0 }, { key: "first", label: "First number", kind: "number", default: 1 }], "places_on_line", (v) => ({ ...v, prefix: v.prefix ?? "", interval_nmi: v.count ? null : v.interval_nmi }), { ok: "Make" })],
      ["Around a circle", () => ask("Places around a circle", [{ key: "center", label: "Center", kind: "place" }, { key: "radius_nmi", label: "Radius", kind: "distance", default: 50 }, { key: "count", label: "How many", kind: "number", default: 8 }, { key: "prefix", label: "Names start with", kind: "text", default: "C" }, { key: "first_bearing", label: "First one at (deg)", kind: "number", default: 0 }], "places_on_circle", (v) => ({ ...v, prefix: v.prefix ?? "" }), { ok: "Make" })],
      ["From a list", () => ask("Places from a list", [{ key: "text", label: "One per line: name, latitude, longitude", kind: "area_text" }, { key: "file", label: "or a file", kind: "file", accept: ".txt,.csv" }, { key: "prefix", label: "Unnamed ones start with", kind: "text", default: "P" }], "places_from_text", (v) => ({ text: v.file ? new TextDecoder().decode(Uint8Array.from(atob(v.file.data), (c) => c.charCodeAt(0))) : v.text ?? "", prefix: v.prefix ?? "P" }), { ok: "Add" })],
      ["From this flight's turning points", () => run("places_from_flight", { flight: S.flight })]]]]) }, "Generate")),
    names.length ? h("div.scroll", {}, h("table", {}, h("thead", {}, h("tr", {}, h("th", {}), head("name", "Name", true), head("lat", "Lat"), head("lon", "Lon"), head("type", "Type", true), h("th.l", {}, "Worked out from"))), h("tbody", {}, names.map((n) => { const p = S.doc.places[n], q = S.pos[n], ref = `p:${n}`; return h(`tr${S.sel.has(ref) ? ".on" : ""}`, {}, h("td", {}, h("input", { type: "checkbox", checked: S.sel.has(ref), "aria-label": `Select ${n}`, onchange: (e) => toggle(ref, null, e) })), cell(n, "name", n, true), p.formula ? [h("td", {}, degrees(q?.[0], false)), h("td", {}, degrees(q?.[1], true))] : ["lat", "lon"].map((k, j) => h("td", {}, h("input", { value: degrees(q?.[j], j === 1), "data-key": `pl-${n}-${k}`, "aria-label": `${n} ${k}`, onchange: (e) => set(n, { position: j ? `${q[0]}, ${e.target.value}` : `${e.target.value}, ${q[1]}` }) }))), cell(n, "kind", p.kind ?? "", true), cell(n, "formula", p.formula ?? "", true)); })))) : h("p.soft", {}, "Places give a position a name, so that maneuvers can use it and move with it."), 
    [...S.sel].filter((r) => r.startsWith("p:")).length > 0 && h("div.row", {}, btn("Delete chosen places", () => run("delete_places", { names: [...S.sel].filter((r) => r.startsWith("p:")).map((r) => r.slice(2)) }).then(() => { S.sel.clear(); draw(); })), (() => { const two_ = [...S.sel].filter((r) => r.startsWith("p:")); if (two_.length !== 2) return null; const l = leg(posOf(two_[0]), posOf(two_[1])); return h("span.soft", {}, `${two_[0].slice(2)} to ${two_[1].slice(2)}: ${withUnit(l.nmi, "nmi")} at ${l.brg.toFixed(0)}°`); })()));
  }
  const placeDialog = (at_) => ask("Add a place", [{ key: "name", label: "Name", kind: "text" }, { key: "position", label: "Position", kind: "place", default: at_ ?? centerText() }, { key: "formula", label: "or work it out", kind: "text", wide: true, placeholder: "offset(A, 60, 90)", help: "offset(place, nmi, bearing), or other places you have" }, { key: "kind", label: "Type", kind: "text" }, { key: "note", label: "Note", kind: "text" }], "add_place", (v) => Object.fromEntries(Object.entries(v).map(([k, x]) => [k, x ?? ""])), { ok: "Add" });
  function patternDialog(center, kind = "racetrack") {
    if (!needFlight()) return;
    const specs = [{ key: "kind_", label: "Pattern", kind: "choice", default: kind, choices: Object.entries(S.cat.patterns).map(([k, p]) => [k, p.label]) }, { key: "center_", label: "Middle", kind: "place", default: placeText(center) }, { key: "name_", label: "Name", kind: "text" }];
    for (const [k, p] of Object.entries(S.cat.patterns)) for (const x of p.settings) specs.push({ ...x, key: `${k}.${x.key}`, when: (v) => v.kind_ === k, default: x.default ?? (x.kind === "altitude" ? active().altitude_ft : null) });
    dialog({ title: "Place a pattern", specs, ok: "Add", submit: async (v) => {
      const found = await call("find", { text: v.center_ ?? "" }); if (found.problem) return found.problem;
      const settings = Object.fromEntries(Object.entries(v).filter(([k]) => k.startsWith(`${v.kind_}.`)).map(([k, x]) => [k.split(".")[1], x]));
      const m = await run("add_pattern", { flight: S.flight, kind: v.kind_, center: found.answer, settings, name: v.name_ ?? "", at: nextStep() }, { quiet: true });
      if (!m.problem) setTool("select");
      return m.problem;
    } });
  }

  // Survey: flight boxes, order, lines
  const boxSpecs = () => [
    { key: "name", label: "Name", kind: "text" }, { key: "sensor", label: "Sensor", kind: "sensor", blank: "none, use a distance" }, { key: "overlap", label: "Overlap between lines (%)", kind: "number", default: 20, when: (v) => v.sensor }, { key: "spacing_nmi", label: "Distance between lines", kind: "distance", when: (v) => !v.sensor },
    { key: "heading_", label: "Heading", kind: "choice", default: "long", choices: [["long", "along the long side"], ["sun", "toward and away from the sun"], ["set", "as given"]] }, { key: "heading", label: "Heading (deg true)", kind: "number", default: 90, when: (v) => v.heading_ === "set" },
    { key: "height_", label: "Altitude from", kind: "choice", default: "altitude_ft", choices: [["altitude_ft", "sea level"], ["agl_ft", "the ground below each line"], ["pixel_m", "the pixel size wanted"]], when: (v) => v.sensor },
    { key: "altitude_ft", label: "Altitude", kind: "altitude", when: (v) => !v.sensor || v.height_ === "altitude_ft" }, { key: "agl_ft", label: "Height above ground", kind: "altitude", when: (v) => v.sensor && v.height_ === "agl_ft" }, { key: "pixel_m", label: "Pixel size (m)", kind: "number", when: (v) => v.sensor && v.height_ === "pixel_m" },
    { key: "terrain", label: "Fit line spacing to the terrain", kind: "yes_no", when: (v) => v.sensor }, { key: "alternate", label: "Fly every other line backward", kind: "yes_no", default: true }, { key: "clip", label: "Cut lines at the area's edge", kind: "yes_no", default: true }, { key: "first", label: "First line number", kind: "number", default: 1 }];
  const boxValues = (v) => ({ name: v.name, sensor: v.sensor || null, overlap: v.overlap, spacing_nmi: v.sensor ? null : v.spacing_nmi, heading: v.heading_ === "set" ? v.heading : v.heading_, altitude_ft: !v.sensor || v.height_ === "altitude_ft" ? v.altitude_ft : null, agl_ft: v.sensor && v.height_ === "agl_ft" ? v.agl_ft : null, pixel_m: v.sensor && v.height_ === "pixel_m" ? v.pixel_m : null, terrain: !!v.terrain && !!v.sensor, alternate: !!v.alternate, clip: !!v.clip, first: v.first });
  const boxForm = (b) => ({ ...b, heading_: typeof b.heading === "number" ? "set" : b.heading, heading: typeof b.heading === "number" ? b.heading : 90, height_: b.pixel_m ? "pixel_m" : b.agl_ft ? "agl_ft" : "altitude_ft" });
  function boxDialog(area) {
    const f = active(), rect = !area;
    const specs = [...(rect ? [{ key: "center", label: "Middle of the box", kind: "place", default: centerText() }, { key: "length_nmi", label: "Length", kind: "distance", default: 60 }, { key: "width_nmi", label: "Width", kind: "distance", default: 30 }] : []), ...boxSpecs()];
    dialog({ title: "New flight box", specs, ok: "Add lines", intro: "Parallel flight lines that cover an area. Change the area or any setting later and the lines are drawn again.", values: { sensor: f.sensor, altitude_ft: f.altitude_ft, spacing_nmi: 5, ...(rect ? { heading_: "set", heading: 0 } : {}) }, submit: async (v) => {
      const settings = Object.fromEntries(Object.entries(boxValues(v)).filter(([, x]) => x !== null && x !== undefined));
      const m = await run("add_box", { flight: f.id, at: nextStep(), ...settings, ...(rect ? { center: v.center, length_nmi: v.length_nmi, width_nmi: v.width_nmi } : { area }) }, { quiet: true });
      if (!m.problem) { S.tab = "Survey"; setTool("select"); draw(); }
      return m.problem;
    } });
  }
  function survey() {
    const f = active(); if (!f) return waypoints();
    const mine = S.doc.boxes.filter((b) => b.flight === f.id), b = mine.find((x) => x.id === S.box), lines = f.steps.map((s, i) => [s, i]).filter(([s]) => s.do === "line"), chosen = lines.map(([, i]) => i).filter((i) => S.steps.has(i));
    const report = S.reports.lines, d = facts(), fresh = report && report.rev === d?.rev;
    const setBox = (values) => run("set_box", { box: b.id, values }).then(drawPanel);
    const form = b && (() => { const v = boxForm(b); return h("div.card.on", {}, h("div.form", { style: { paddingTop: "10px" } }, boxSpecs().filter((s) => !s.when || s.when(v)).map((s) => field(s, v[s.key], (x) => {
      const now = { ...v, [s.key]: x };
      if (s.key === "height_" && !now[x]) { dialog({ title: "Altitude", specs: [boxSpecs().find((q) => q.key === x)], submit: async (w) => { const m = await run("set_box", { box: b.id, values: boxValues({ ...now, ...w }) }, { quiet: true }); return m.problem; } }); return; }
      if (s.key === "sensor" && !x && !now.spacing_nmi) now.spacing_nmi = 5;
      if (!now.sensor && !now.altitude_ft) now.altitude_ft = f.altitude_ft ?? 20000;
      setBox(boxValues(now));
    }, `b-${s.key}`)), h("div.row.wide", {}, btn("Find the fastest heading", () => run("best_heading", { box: b.id }), { main: true }), btn("Check coverage", async () => { const m = await call("box_report", { box: b.id }); if (m.problem) tell(m.problem, true); else { const r = m.answer; tell(`${b.name}: ${r.lines} lines, ${withUnit(r.line_nmi, "nmi", 0)} of line${r.covered === null ? "" : `, covering ${r.covered}% of the area (flat ground at sea level)`}.`); } }), btn("Draw lines again", () => run("redraw_box", { box: b.id }), { title: "Undo changes made to single lines" }), h("button", { onclick: (e) => menu(e.currentTarget, [["", [["Delete the box and its lines", () => run("delete_box", { box: b.id })], ["Keep the lines, drop the box", () => run("delete_box", { box: b.id, lines: false })]]]]) }, "Delete")))); })();
    return [h("div.row", {}, h("h3", {}, "Flight boxes"), h("span.push"), btn("Draw on map", () => setTool("area"), { main: true }), btn("By size", () => boxDialog(null))),
      mine.length ? mine.map((x) => [h("div.layer", { class: x.id === S.box ? "layer on" : "layer" }, h("span", {}, "▭"), h("button", { "aria-expanded": String(x.id === S.box), onclick: () => { S.box = S.box === x.id ? null : x.id; draw(); } }, x.name, h("small", {}, `${f.steps.filter((s) => s.box === x.id).length} lines, ${x.sensor ? `${x.sensor}, ${x.overlap}% overlap` : `${withUnit(Number(x.spacing_nmi), "nmi")} apart`}`))), x.id === S.box && form]) : h("p.soft", { style: { marginTop: "8px" } }, "A flight box covers an area with parallel lines, spaced by a sensor's swath or a distance."),
      section("Shortest order", null, h("p.soft", { style: { marginTop: "6px" } }, chosen.length > 1 ? `Puts the ${chosen.length} chosen lines in the quickest order.` : "Puts lines, points and patterns in the quickest order, turning lines around where it helps."),
        h("div.row", {}, btn("Optimize order", () => run("optimize", { flight: f.id, steps: chosen.length > 1 ? chosen : null }), { main: true }), btn("Split into flights", () => ask("Split into flights", [{ key: "max_hours", label: "Longest flight (h)", kind: "number", help: "blank: the aircraft's endurance" }, { key: "per_day_hours", label: "Most flying in a day (h)", kind: "number" }, { key: "refuel_hours", label: "Between flights (h)", kind: "number", default: 1 }, { key: "method", label: "Method", kind: "choice", default: "best", choices: [["best", "best, takes longer"], ["quick", "quick"]] }, { key: "seconds", label: "Look for (s)", kind: "number", default: 10, when: (v) => v.method === "best" }], "optimize", { flight: f.id, split: true }, { ok: "Split", intro: "Divides the work over as many flights and days as it needs. New flights are added for the rest." })))),
      section("Flight lines", h("span.row", {}, btn("Add", lineDialog), h("button", { disabled: !chosen.length, title: chosen.length ? "" : "Choose lines first", onclick: (e) => menu(e.currentTarget, lineMenu(f, chosen)) }, "Change"), btn("Details", async () => { const m = await call("line_report", { flight: f.id }); if (m.problem) tell(m.problem, true); else { S.reports.lines = { rev: d.rev, rows: m.answer }; drawPanel(); } }, { off: !lines.length })),
        lines.length ? h("div.scroll", {}, h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, h("input", { type: "checkbox", "aria-label": "Select all lines", checked: chosen.length === lines.length, onchange: (e) => { S.steps = new Set(e.target.checked ? lines.map(([, i]) => i) : []); S.sel = new Set((d?.handles ?? []).filter((x) => S.steps.has(stepOf(x.ref))).map((x) => x.ref)); draw(); } })), h("th.l", {}, "Line"), h("th", {}, unit("nmi")[0]), h("th", {}, "Heading"), fresh ? [h("th", {}, "Min"), h("th", { title: "Elevation of the sun" }, "Sun up"), h("th", { title: "Angle between the line and the sun's direction; 0 flies toward or away from it" }, "Off sun"), f.sensor && [h("th", {}, `Swath (${unit("nmi")[0]})`), h("th", {}, "Pixel (m)"), h("th", { title: "Share of the swath within 25° of the sun's reflection" }, "Glint %")]] : null)),
          h("tbody", {}, lines.map(([s, i], n) => { const r = fresh ? report.rows.find((x) => x.step === i) : null, a = posAny(s.from), z = posAny(s.to), l = a && z ? leg(a, z) : null; return h(`tr${S.steps.has(i) ? ".on" : ""}`, {}, h("td", {}, h("input", { type: "checkbox", checked: S.steps.has(i), "aria-label": `Select line ${n + 1}`, onchange: () => { if (S.steps.has(i)) S.steps.delete(i); else S.steps.add(i); S.sel = new Set((d?.handles ?? []).filter((x) => S.steps.has(stepOf(x.ref))).map((x) => x.ref)); draw(); } })), h("td.l", {}, s.name || `Line ${n + 1}`), h("td", {}, l ? shown(l.nmi, "nmi") : ""), h("td", {}, l ? `${l.brg.toFixed(0)}°` : ""), fresh ? [h("td", {}, shown(r?.min)), h("td", {}, shown(r?.sun_elevation)), h("td", {}, shown(r?.sun_angle)), f.sensor && [h("td", {}, shown(r?.swath_nmi, "nmi", 2)), h("td", {}, shown(r?.pixel_m)), h("td", {}, shown(r?.glint))]] : null); })))) : h("p.soft", {}, "No flight lines yet."),
        !f.sensor && fresh && h("p.soft", {}, "Choose a sensor in the Flights panel to see swath, pixel size and sun glint.")),
      section("With others", null, h("div.row", { style: { marginTop: "8px" } }, btn("Line for two aircraft", () => ask("Line for two aircraft", [{ key: "other", label: "With", kind: "flight", default: S.doc.flights.find((x) => x.id !== f.id)?.id }, { key: "center", label: "Middle", kind: "place", default: centerText() }, { key: "heading", label: "Heading (deg true)", kind: "number", default: 0 }, { key: "length_nmi", label: `Length for ${f.name}`, kind: "distance", default: 60 }, { key: "altitude_ft", label: `Altitude of ${f.name} (ft)`, kind: "number", default: f.altitude_ft }, { key: "other_altitude_ft", label: "Altitude of the other (ft)", kind: "number" }, { key: "meet", label: "Change the other's takeoff so they meet in the middle", kind: "yes_no", default: true }], "add_coordinated_line", { flight: f.id }, { ok: "Add" }), { off: S.doc.flights.length < 2, title: S.doc.flights.length < 2 ? "Add a second flight first" : "" }),
        btn("Line under a satellite", () => dialog({ title: "Find satellite passes", ok: "Find", specs: [{ key: "satellite", label: "Satellite", kind: "satellite", default: S.cat.satellites[0] }, { key: "near", label: "Near", kind: "place", default: centerText() }, { key: "days", label: "Days from takeoff", kind: "number", default: 16 }, { key: "daylight", label: "Only in daylight", kind: "yes_no", default: true }], submit: async (v) => { const m = await call("find_passes", { flight: f.id, ...v }); if (m.problem) return m.problem; if (!m.answer.length) return "No passes in this time. Try more days."; S.passes = m.answer; drawPanel(); return null; } })))),
      S.passes && h("div", {}, h("h4", {}, "Passes"), Math.abs(Date.parse(S.passes[0].time) - Date.now()) > 14 * 864e5 && h("p.soft", {}, "Orbits shift, so passes more than two weeks away are approximate. Look again closer to the flight."), h("div.scroll", {}, h("table", {}, h("tbody", {}, S.passes.map((p) => h("tr", {}, h("td.l", {}, p.satellite), h("td", {}, `${day(Date.parse(p.time)).slice(5)} ${clock(Date.parse(p.time))}`), h("td", {}, `${withUnit(p.away_nmi, "nmi", 0)} away`), h("td", {}, `sun ${p.sun_elevation.toFixed(0)}°`), h("td", {}, btn("Add line", () => ask(`Line under ${p.satellite}`, [{ key: "length_nmi", label: "Length", kind: "distance", default: 60 }, { key: "altitude_ft", label: "Altitude (ft)", kind: "number", default: f.altitude_ft }, { key: "be", label: "Be there as it passes", kind: "yes_no", default: true, help: "changes the takeoff" }], "add_underflight", (v) => { const a = [p.lat, p.lon]; if (v.be) setTimeout(() => run("arrive", { flight: f.id, at: placeText(a), time: p.time }), 0); return { flight: f.id, at: a, heading: p.heading, length_nmi: v.length_nmi, altitude_ft: v.altitude_ft, name: p.satellite }; }, { ok: "Add" })))))))))];
  }
  const posAny = (v) => (Array.isArray(v) ? v : S.pos[v] ?? null);
  function lineMenu(f, steps) {
    const go = (title, action, specs) => () => ask(title, specs, "change_lines", (v) => ({ flight: f.id, steps, action, ...v }));
    return [[`${steps.length} line${steps.length > 1 ? "s" : ""}`, [
      ["Lengthen or shorten", go("Lengthen or shorten", "lengthen", [{ key: "start_nmi", label: "At the start", kind: "distance", default: 5, help: "negative shortens" }, { key: "end_nmi", label: "At the end", kind: "distance", default: 5 }])],
      ["Move sideways", go("Move sideways", "sideways", [{ key: "distance_nmi", label: "To the right", kind: "distance", default: 5, help: "negative is left" }])],
      ["Turn about the middle", go("Turn about the middle", "turn", [{ key: "angle", label: "Angle (deg, clockwise)", kind: "number", default: 10 }])],
      ["Split into pieces", go("Split into pieces", "split", [{ key: "max_nmi", label: "Longest piece", kind: "distance", default: 30 }, { key: "gap_nmi", label: "Gap between", kind: "distance" }])],
      ["Cut to an area", go("Cut to an area", "clip", [{ key: "area", label: "Area", kind: "marked" }])],
      ["Add parallel lines", go("Add parallel lines", "copies", [{ key: "count", label: "How many more", kind: "number", default: 3 }, { key: "sensor", label: "Spaced by sensor", kind: "sensor", default: f.sensor, blank: "none, use a distance" }, { key: "overlap", label: "Overlap (%)", kind: "number", default: 20, when: (v) => v.sensor }, { key: "spacing_nmi", label: "Apart", kind: "distance", default: 5, when: (v) => !v.sensor }])],
      ["Reverse", () => run("reverse", { flight: f.id, steps })],
      ["Mark dropsonde releases", () => ask("Mark dropsonde releases", [{ key: "spacing_nmi", label: "Every", kind: "distance", default: 20 }, { key: "prefix", label: "Names start with", kind: "text", default: "DS" }], "add_releases", (v) => ({ flight: f.id, steps, spacing_nmi: v.spacing_nmi ?? 0, prefix: v.prefix ?? "" }))],
      ["Delete", () => remove({ steps })]]]];
  }

  // Layers
  function layersPanel() {
    const groups = new Map(), v = S.doc.view;
    for (const [k, l] of Object.entries(S.cat.layers)) { if (!groups.has(l.group)) groups.set(l.group, []); groups.get(l.group).push([l.label, () => addLayer(k)]); }
    const held = [...groups.keys()].map((g) => [g, S.doc.layers.filter((l) => S.cat.layers[l.kind]?.group === g)]).filter(([, l]) => l.length), chosen = S.doc.layers.find((l) => l.id === S.layer);
    const pickFile = h("input", { type: "file", accept: ".json", hidden: true, onchange: async (e) => { if (e.target.files[0]) run("layer_set", { data: await base64(e.target.files[0]) }); } });
    const base = (key, label_, options, now) => h("div.field", {}, h("label", { for: `${me}${key}` }, label_), h("select", { id: `${me}${key}`, "data-key": key, onchange: (e) => { setView({ [key]: e.target.value }); setProjection(S.doc.view); drawMap(); fit(); refreshLayers(); drawPanel(); } }, options.map(([a, t]) => h("option", { value: a, selected: a === now }, t))));
    return [h("div.row", { style: { marginBottom: "10px" } }, h("button.main", { onclick: (e) => menu(e.currentTarget, [...groups]) }, "Add layer"), btn("Get wind forecast", forecastDialog), btn("Load layer set", () => pickFile.click()), btn("Save layer set", async () => { const m = await call("layer_set"); if (m.file) download(m.file); }, { off: !S.doc.layers.length }), pickFile),
      chosen && layerCard(chosen), held.map(([g, list]) => [h("h4", {}, g), list.map((l) => { const c = S.content[l.id]; return h("div", { class: l.id === S.layer ? "layer on" : "layer" }, h("input", { type: "checkbox", checked: l.visible, "aria-label": `Show ${l.name}`, onchange: (e) => run("set_layer", { layer: l.id, values: { visible: e.target.checked } }).then(refreshLayers) }), h("button", { onclick: () => { S.layer = S.layer === l.id ? null : l.id; drawPanel(); } }, l.name, h(`small${c?.type === "problem" && l.visible ? ".bad" : ""}`, {}, l.visible ? c?.note ?? (pending.has(l.id) ? "Loading…" : S.cat.layers[l.kind].label) : S.cat.layers[l.kind].label)), h("input", { type: "range", min: 0.1, max: 1, step: 0.05, value: l.opacity, "aria-label": `Opacity of ${l.name}`, oninput: (e) => userLayers.get(l.id)?.setOpacity(Number(e.target.value)), onchange: (e) => run("set_layer", { layer: l.id, values: { opacity: Number(e.target.value) } }) })); })]),
      !held.length && h("p.soft", {}, "Add airspace, satellite tracks, forecasts or your own files to the map."),
      section("Map", null, h("div.form", { style: { marginTop: "8px" } }, base("projection", "Projection", Object.entries(PROJECTIONS), v.projection ?? "EPSG:3857"), base("base", "Background", [["land", "Land and sea"], ["satellite", "Satellite picture"], ["daily", "Satellite picture of the day"]], v.base ?? "land"),
        v.projection === "custom" && field({ key: "proj4", label: "PROJ text", kind: "text", wide: true }, v.proj4 ?? LAMBERT, (x) => { setView({ proj4: x }); setProjection(S.doc.view); drawMap(); fit(); refreshLayers(); }, "proj4"),
        [["arrows", "Arrows on the track", false], ["labels", "Names of points", true], ["edges", "Coast and borders on top", false], ["sun_bearing", "Show directions from the sun too", false]].map(([k, t, def]) => field({ key: k, label: t, kind: "yes_no" }, v[k] ?? def, (x) => { setView({ [k]: x }); drawMap(); refreshLayers(); }, k))))];
  }
  const specsOf = (kind, settings) => S.cat.layers[kind].settings.map((s) => ({ ...s, ...(s.kind === "field" ? { of: settings.source } : {}) }));
  async function addLayer(k) {
    const kind = S.cat.layers[k];
    if (k === "wms") { wmsDialog(); return; }
    if (k === "weather" && !Object.keys(S.weather).length) { forecastDialog(); return; }
    const first = k === "weather" ? { source: Object.keys(S.weather)[0] } : {};
    if (!kind.settings.length) { run("add_layer", { kind: k, settings: {} }).then(refreshLayers); return; }
    dialog({ title: kind.label, intro: kind.help || undefined, ok: "Add", values: first, specs: kind.settings.map((s) => ({ ...s, ...(s.kind === "field" ? { of: first.source } : {}) })), submit: async (v) => { const m = await run("add_layer", { kind: k, settings: clean(v) }, { quiet: true }); refreshLayers(); return m.problem; } });
  }
  const clean = (v) => Object.fromEntries(Object.entries(v).filter(([, x]) => x !== null && x !== undefined && x !== ""));
  function layerCard(l) {
    const set = (key) => (x) => run("set_layer", { layer: l.id, values: { settings: { [key]: x } } }).then(refreshLayers), list = S.doc.layers.map((x) => x.id), i = list.indexOf(l.id);
    const shift = (d) => { const o = [...list]; o.splice(i, 1); o.splice(i + d, 0, l.id); run("order_layers", { layers: o }).then(refreshLayers); };
    return h("div.card", {}, h("div.form", { style: { paddingTop: "10px" } }, field({ key: "name", label: "Name", kind: "text" }, l.name, (x) => x && run("set_layer", { layer: l.id, values: { name: x } }), "lname"), specsOf(l.kind, l.settings).filter((s) => s.kind !== "wms_layer").map((s) => field(s, l.settings[s.key], set(s.key), `l-${s.key}`)),
      l.kind === "wms" && h("p.soft.wide", {}, `Layer: ${l.settings.layer ?? "none"} `, btn("Choose another", () => wmsDialog(l))), h("div.row.wide", {}, btn("Raise", () => shift(1), { off: i === list.length - 1, title: "Draw above the next layer" }), btn("Lower", () => shift(-1), { off: i === 0 }), btn("Remove", () => run("delete_layer", { layer: l.id }).then(() => { S.layer = null; refreshLayers(); drawPanel(); })))));
  }
  function wmsDialog(old) {
    dialog({ title: "Web map service", ok: "See its layers", intro: "Pick a service from the list or give any WMS address.", specs: [{ key: "url", label: "Address", kind: "service", default: old?.settings.url ?? Object.values(S.cat.services)[0] }], submit: async (v) => {
      const m = await call("wms_contents", { url: v.url ?? "" }); if (m.problem) return m.problem;
      const list = m.contents; let word = "", chosen = null;
      const found = h("select", { size: 10, style: { height: "220px" }, "aria-label": "Layers", onchange: (e) => { chosen = list[Number(e.target.value)]; styles(); } }), more = h("div.form", { style: { marginTop: "10px" } }), held = { style: old?.settings.style ?? "", more: old?.settings.more ?? "", time: old?.settings.time ?? "" };
      const dimension = (k) => (k === "elevation" ? "ELEVATION" : `DIM_${k.toUpperCase()}`);
      const fill = () => refill(found, ...list.map((x, i) => [x, i]).filter(([x]) => `${x.name} ${x.title} ${x.group}`.toLowerCase().includes(word)).slice(0, 500).map(([x, i]) => h("option", { value: i, selected: x === chosen }, `${x.title || x.name}${x.group ? `  (${x.group})` : ""}`)));
      const styles = () => {
        const dims = Object.entries(chosen.dimensions), names = dims.map(([k]) => dimension(k)), more_ = new URLSearchParams(held.more);
        if (!chosen.styles.includes(held.style)) held.style = ""; // left from another layer
        for (const k of [...more_.keys()]) if (/^(ELEVATION$|DIM_)/.test(k) && !names.includes(k)) more_.delete(k);
        held.more = more_.toString();
        refill(more, chosen.styles.length > 1 ? field({ key: "style", label: "Style", kind: "choice", choices: chosen.styles, blank: "default" }, held.style, (x) => { held.style = x; }) : "", field({ key: "time", label: "Time", kind: "text", help: chosen.times ? "blank: follow the time slider" : "this layer lists no times" }, held.time, (x) => { held.time = x; }), ...dims.map(([k, d]) => field({ key: k, label: k, kind: "choice", choices: d.values.split(",").slice(0, 300), blank: d.default || "default" }, more_.get(dimension(k)), (x) => { const p = new URLSearchParams(held.more ?? ""); const name = dimension(k); if (x) p.set(name, x); else p.delete(name); held.more = p.toString(); }))); };
      fill();
      setTimeout(() => dialog({ title: "Choose a layer", ok: old ? "Use it" : "Add", extra: () => h("div", {}, h("input", { placeholder: `Search ${list.length} layers`, "aria-label": "Search", oninput: (e) => { word = e.target.value.toLowerCase(); fill(); } }), h("div", { style: { height: "8px" } }), found, more), submit: async () => {
        if (!chosen) return "Choose a layer.";
        const settings = { url: v.url, layer: chosen.name, times: chosen.times, style: held.style ?? "", time: held.time ?? "", more: held.more ?? "", supports: chosen.crs.filter((c) => c.startsWith("EPSG")) };
        const k = old ? await run("set_layer", { layer: old.id, values: { name: chosen.title || chosen.name, settings } }, { quiet: true }) : await run("add_layer", { kind: "wms", name: (chosen.title || chosen.name).slice(0, 60), settings }, { quiet: true });
        refreshLayers(); return k.problem;
      } }), 0);
      return null;
    } });
  }
  function forecastDialog() {
    if (!needFlight()) return;
    dialog({ title: "Get a wind forecast", ok: "Download", intro: "Gets winds around the flight, for its times and heights. It can take a minute or two.", specs: [{ key: "source", label: "From", kind: "choice", default: S.cat.forecasts[0], choices: S.cat.forecasts }, { key: "draw", label: "Show it on the map", kind: "yes_no", default: true }, { key: "plan", label: "Plan this flight with it", kind: "yes_no", default: true }], submit: async (v) => {
      const m = await run("get_forecast", { flight: S.flight, source: v.source }, { quiet: true }); if (m.problem) return m.problem;
      const name = m.result.weather;
      if (v.plan) await run("set_flight", { flight: S.flight, values: { wind: { kind: "source", source: name } } });
      if (v.draw) { await run("add_layer", { kind: "weather", name: "Wind", settings: { source: name, fill: "filled", winds: "barbs" } }); refreshLayers(); }
      return null;
    } });
  }

  // Flights
  function flightDialog() {
    const now = new Date(Date.now() + 864e5), last = active();
    dialog({ title: "Add a flight", ok: "Add", specs: [{ key: "name", label: "Name", kind: "text", default: `Flight ${S.doc.flights.length + 1}` }, { key: "aircraft", label: "Aircraft", kind: "aircraft", default: last?.aircraft ?? Object.keys(S.cat.aircraft)[0] }, { key: "start", label: "From", kind: "text", placeholder: "KEDW", default: typeof last?.start === "string" ? last.start : "", help: "airport code, or a position to start in the air" }, { key: "finish", label: "To", kind: "text", help: "blank: back to the start" },
      { key: "takeoff", label: `Takeoff (${zoneName()})`, kind: "text", default: last?.takeoff_time ? `${day(Date.parse(last.takeoff_time))} ${clock(Date.parse(last.takeoff_time))}` : `${now.toISOString().slice(0, 10)} 16:00` }, { key: "altitude_ft", label: "Usual altitude (ft)", kind: "number", default: last?.altitude_ft ?? 20000 }], submit: async (v) => {
      const t = fromZone(v.takeoff ?? ""); if (t === null) return "Write the takeoff time as 2027-06-15 16:00.";
      const m = await run("add_flight", { name: v.name ?? "", aircraft: v.aircraft, start: v.start ?? "", finish: v.finish, takeoff_time: new Date(t).toISOString(), altitude_ft: v.altitude_ft }, { quiet: true });
      return m.problem;
    } });
  }
  function flightsPanel() {
    const f = active(); if (!f) return waypoints();
    const set = (key) => (v) => run("set_flight", { flight: f.id, values: { [key]: v } }).then(drawPanel), all = S.doc.flights, i = all.indexOf(f), w = f.wind;
    const order_ = (d) => { const o = all.map((x) => x.id); o.splice(i, 1); o.splice(i + d, 0, f.id); run("order_flights", { flights: o }); };
    return [h("table", {}, h("thead", {}, h("tr", {}, h("th", {}, "Show"), h("th.l", {}, "Flight"), h("th", {}, "Takeoff"), h("th", {}, "Time"), h("th", {}, unit("nmi")[0]))), h("tbody", {}, all.map((x) => { const d = S.F[x.id]; return h(`tr${x === f ? ".on" : ""}`, { onclick: (e) => { if (e.target.tagName !== "INPUT") pick(x.id); } }, h("td", {}, h("input", { type: "checkbox", checked: x.visible, "aria-label": `Show ${x.name}`, onchange: (e) => run("set_flight", { flight: x.id, values: { visible: e.target.checked } }) })), h("td.l", {}, h("span.chip", {}, h("span.dot", { style: { background: x.color } }), x.name)), h("td", {}, x.takeoff_time ? clock(Date.parse(x.takeoff_time)) : ""), h("td", {}, d?.total_min ? hm(d.total_min) : ""), h("td", {}, d?.total_nmi ? shown(d.total_nmi, "nmi", 0) : "")); }))),
      h("div.row", {}, btn("Add flight", flightDialog, { main: true }), btn("Duplicate", () => run("duplicate_flight", { flight: f.id })), btn("Up", () => order_(-1), { off: i === 0 }), btn("Down", () => order_(1), { off: i === all.length - 1 }), btn("Remove", () => run("remove_flight", { flight: f.id }))),
      section(f.name, null, h("div.form", { style: { marginTop: "8px" } }, field({ key: "name", label: "Name", kind: "text" }, f.name, set("name"), "f-name"), field({ key: "color", label: "Color", kind: "color" }, f.color, set("color")), field({ key: "aircraft", label: "Aircraft", kind: "aircraft" }, f.aircraft, set("aircraft")), field({ key: "sensor", label: "Sensor", kind: "sensor" }, f.sensor, set("sensor")),
        field({ key: "start", label: "From", kind: "text", help: "airport, or a position in the air" }, typeof f.start === "object" && f.start ? placeText([f.start.latitude, f.start.longitude]) : f.start, set("start"), "f-start"), field({ key: "finish", label: "To", kind: "text" }, f.finish, set("finish"), "f-finish"), field({ key: "altitude_ft", label: "Usual altitude (ft)", kind: "number" }, f.altitude_ft, set("altitude_ft"), "f-alt"),
        typeof f.start === "object" && f.start && [field({ key: "altitude_ft", label: "Starting altitude (ft)", kind: "number" }, f.start.altitude_ft, (v) => run("set_start", { flight: f.id, values: { altitude_ft: v } }), "f-sa"), field({ key: "heading", label: "Starting heading (deg)", kind: "number" }, f.start.heading, (v) => run("set_start", { flight: f.id, values: { heading: v } }), "f-sh")],
        field({ key: "wind", label: "Wind", kind: "choice", default: "still", choices: [["still", "Still air"], ["constant", "The same everywhere"], ...S.winds.map((n) => [`=${n}`, n])] }, w.kind === "source" ? `=${w.source}` : w.kind, (v) => set("wind")(v.startsWith("=") ? { kind: "source", source: v.slice(1) } : { kind: v, speed_kt: w.speed_kt ?? 0, from_deg: w.from_deg ?? 270 })),
        w.kind === "constant" && [field({ key: "speed_kt", label: "Wind speed (kt)", kind: "number" }, w.speed_kt, (v) => set("wind")({ ...w, speed_kt: v }), "f-ws"), field({ key: "from", label: "From (deg true)", kind: "number" }, w.from_deg, (v) => set("wind")({ ...w, from_deg: v }), "f-wd")], field({ key: "notes", label: "Notes", kind: "area_text" }, f.notes, (v) => set("notes")(v ?? ""), "f-notes"))),
      section("Together", null, h("div.row", { style: { marginTop: "8px" } }, btn("Meet another flight", () => ask(`Make ${f.name} meet another flight`, [{ key: "leader", label: "Flight to meet", kind: "flight", default: all.find((x) => x !== f)?.id }, { key: "at", label: "Where", kind: "place" }, { key: "lag_min", label: "Minutes after it", kind: "number", default: 0 }, { key: "within_nmi", label: "Pass within", kind: "distance", default: 2 }], "meet", { flight: f.id }, { ok: "Change takeoff", intro: `Changes the takeoff of ${f.name}.` }), { off: all.length < 2 }),
        btn("Be somewhere at a time", () => ask(`Time ${f.name}`, [{ key: "at", label: "Where", kind: "place" }, { key: "time", label: `When (${zoneName()})`, kind: "text", placeholder: "2027-06-15 18:00" }, { key: "within_nmi", label: "Pass within", kind: "distance", default: 2 }], "arrive", (v) => { const t = fromZone(v.time ?? ""); return t === null ? "Write the time as 2027-06-15 18:00." : { ...v, flight: f.id, time: new Date(t).toISOString() }; }, { ok: "Change takeoff" })))),
      section("Versions", btn("Keep this version", () => ask("Keep this version", [{ key: "name", label: "Name", kind: "text", default: `Version ${f.versions.length + 1}` }, { key: "notes", label: "Notes", kind: "text", wide: true }], "save_version", (v) => ({ flight: f.id, name: v.name ?? "", notes: v.notes ?? "" }), { ok: "Keep" })), f.versions.length ? f.versions.map((v) => h("div.row", { style: { marginTop: "6px" } }, h("span", {}, v.name, h("span.soft", {}, `  ${v.saved?.slice(0, 16).replace("T", " ") ?? ""} UTC  ${v.text ?? ""}`)), h("span.push"), btn("Return to it", () => run("restore_version", { flight: f.id, version: v.id })), btn("Delete", () => run("delete_version", { flight: f.id, version: v.id })))) : h("p.soft", {}, "Keep a version before trying something, and return to it later.")),
      section("Marks", null, S.doc.annotations.length ? h("div.scroll", {}, h("table", {}, h("tbody", {}, S.doc.annotations.map((a) => h("tr", {}, h("td.l", {}, h("input", { value: a.name, "data-key": `a-${a.id}`, "aria-label": "Name", onchange: (e) => run("set_annotation", { annotation: a.id, values: { name: e.target.value } }) })), h("td.l", {}, a.kind), h("td.l", {}, h("input", { value: a.note ?? "", placeholder: "note", "data-key": `an-${a.id}`, "aria-label": "Note", onchange: (e) => run("set_annotation", { annotation: a.id, values: { note: e.target.value } }) })), h("td", {}, btn("Delete", () => run("delete_annotation", { annotation: a.id })))))))) : h("p.soft", {}, "Mark points, dropsonde releases and areas with the diamond tool on the map."))];
  }

  // Export
  const exp = { kinds: new Set(["pptx"]), flights: null, pi_name: "", institution: "" };
  function exportPanel() {
    if (!S.doc.flights.length) return waypoints();
    const all = S.doc.flights.map((f) => f.id), on = exp.flights ?? new Set(all);
    const box = ([k, e]) => h("label.check", {}, h("input", { type: "checkbox", checked: exp.kinds.has(k), onchange: (ev) => { if (ev.target.checked) exp.kinds.add(k); else exp.kinds.delete(k); drawPanel(); } }), e.label, h("span.soft", {}, `.${e.ending}`));
    const go = async (folder, replace) => { const m = await call("export", { kinds: [...exp.kinds], flights: [...on].filter((x) => all.includes(x)), options: { pi_name: exp.pi_name, institution: exp.institution, ...(exp.sections ? { sections: exp.sections } : {}), ...(exp.magnetic ? { magnetic: true } : {}), ...(exp.goddard ? { goddard_aircraft: exp.goddard } : {}) }, folder, ...(replace ? { replace } : {}) }); if (m.exists) return [].concat(m.exists).join(", "); if (m.problem) tell(m.problem, true); else { if (m.file) download(m.file); tell(`${m.file ? `Made ${m.file.name}.` : `Wrote ${m.saved.join(", ")} in ${m.folder}.`}${m.left_out ? `\nLeft out:\n${m.left_out}` : ""}`, !!m.left_out); } };
    const list = Object.entries(S.cat.exports);
    return [h("h4", { style: { marginTop: 0 } }, "All flights together"), list.filter(([, e]) => e.together).map(box), h("h4", {}, "One file per flight"), list.filter(([, e]) => !e.together).map(box), h("h4", {}, "Flights"), h("div.many", {}, S.doc.flights.map((f) => h("label.check", {}, h("input", { type: "checkbox", checked: on.has(f.id), onchange: (e) => { const s = new Set(on); if (e.target.checked) s.add(f.id); else s.delete(f.id); exp.flights = s; drawPanel(); } }), f.name))),
      h("h4", {}, "In the files"), h("div.form", {}, field({ key: "pi", label: "Principal investigator", kind: "text" }, exp.pi_name, (v) => { exp.pi_name = v ?? ""; }, "e-pi"), field({ key: "inst", label: "Institution", kind: "text" }, exp.institution, (v) => { exp.institution = v ?? ""; }, "e-in"), field({ key: "mag", label: "Magnetic headings", kind: "yes_no" }, exp.magnetic, (v) => { exp.magnetic = v; }),
        exp.kinds.has("goddard") && field({ key: "ga", label: "Aircraft in Goddard files", kind: "choice", choices: S.cat.goddard_aircraft, blank: "the flight's own" }, exp.goddard, (v) => { exp.goddard = v; }),
        (exp.kinds.has("pptx") || exp.kinds.has("docx")) && field({ key: "sections", label: "In the briefing", kind: "many", choices: ["summary", "map", "altitude", "sun", "waypoints", "coverage", "checks"] }, exp.sections ?? ["summary", "map", "altitude", "sun", "waypoints", "checks"], (v) => { exp.sections = v; })),
      h("div.row", { style: { marginTop: "14px" } }, btn("Download", () => go(null), { main: true, off: !exp.kinds.size || !on.size }), btn("Save beside the notebook", () => dialog({ title: "Save the files", ok: "Save", specs: [{ key: "folder", label: "Folder", kind: "text", default: "." }], submit: async (v) => {
        const there = await go(v.folder ?? ".", v.sure === v.folder); if (!there) return null;
        v.sure = v.folder; return `${there} ${there.includes(", ") ? "are" : "is"} already there. Press Save again to replace.`;
      } }), { off: !exp.kinds.size || !on.size })), h("p.soft", { style: { marginTop: "10px" } }, "Save keeps the whole plan as a HyPlan file. These files are for other programs and people.")];
  }

  // ---- files
  async function save(as) {
    sendMoves();
    if (!as) {
      const m = await call("save", {});
      if (m.saved) { tell(`Saved ${m.saved}.`); return; }
      if (m.problem) { tell(m.problem, true); return; }
    }
    let sure = null;
    dialog({ title: "Save the plan", ok: "Save", intro: "Saved on the computer that runs the notebook, as a HyPlan file.", specs: [{ key: "name", label: "File name", kind: "text", wide: true, default: S.file ? S.file.replace(/(\.json)?$/i, " copy.json") : `${S.doc.name.replace(/[^\w -]/g, "_")}.json` }], extra: () => h("div.row", { style: { marginTop: "8px" } }, btn("Download it instead", async () => { const k = await call("download"); download(k.file); closeDialog(); })), submit: async (v) => {
      if (!v.name) return "Give a name.";
      const open = [S.file, S.file.replace(/\.json$/i, "")].includes(v.name);
      if (S.file && open && sure !== v.name) { sure = v.name; return `${S.file} is the file that is open. Press Save again to replace it.`; }
      const k = await call("save", { name: v.name, replace: sure === v.name });
      if (k.problem) return k.problem;
      if (k.exists) { sure = v.name; return `${k.exists} is already there. Press Save again to replace it.`; }
      tell(`Saved ${k.saved}.`); return null;
    } });
  }
  function openDialog() {
    dialog({ title: "Open a file", ok: "Open", intro: "A HyPlan file replaces this plan. Moving Lines workbooks (.xlsx) and Goddard flights (.flt) are added to it, and Goddard macros (.mflt) go to the macro list.", specs: [{ key: "file", label: "File on this computer", kind: "file", accept: ".json,.xlsx,.flt,.mflt" }, { key: "path", label: "or path where the notebook runs", kind: "text", wide: true }, { key: "aircraft", label: "Aircraft, if the file does not say", kind: "aircraft", default: active()?.aircraft ?? Object.keys(S.cat.aircraft)[0] }], submit: async (v) => {
      if (!v.file && !v.path) return "Choose a file.";
      const replaces = (v.file?.name ?? v.path).toLowerCase().endsWith(".json");
      if (replaces && S.changed && !v.sure) { v.sure = true; return "This plan has changes that are not saved. Press Open again to go on without them."; }
      const m = await call("open", { name: v.file?.name ?? "", data: v.file?.data ?? "", path: v.file ? "" : v.path, aircraft: v.aircraft });
      if (m.problem) return m.problem;
      if (m.pattern) { setTimeout(() => movingPattern(m.pattern), 0); return null; }
      if (m.result?.flights?.length) { choose(m.result.flights[0]); S.box = null; }
      useView(); take({ message: m.result?.message }); setProjection(S.doc.view); drawMap(); fit(); refreshLayers(); return null;
    } });
  }
  function movingPattern(p) {
    if (!needFlight()) return;
    dialog({ title: p.name || p.filename, intro: p.notes || undefined, ok: "Add", specs: [...Object.entries(p.variables).map(([k, v]) => ({ key: `v.${k}`, label: k, kind: "value", default: v })), { key: "metric_distance", label: "Distances in km", kind: "yes_no", default: true }, { key: "metric_altitude", label: "Altitudes in m", kind: "yes_no", default: false }], submit: async (v) => {
      const m = await run("add_moving_lines_pattern", { flight: S.flight, text: p.text, filename: p.filename, values: Object.fromEntries(Object.keys(p.variables).map((k) => [k, parsed(v[`v.${k}`] ?? "")])), metric_distance: !!v.metric_distance, metric_altitude: !!v.metric_altitude, at: nextStep() }, { quiet: true });
      return m.problem;
    } });
  }

  // ---- drawing everything
  function draw() { if (!S.doc || !S.cat) return; drawMap(); drawPanel(); if (!drag) { drawPlot(); drawSlider(); } root.dataset.picked = [...S.sel].join(" "); }
  function onMessage(m) {
    if (closed) return;
    if (m.kind === "state") {
      S.doc = m.doc; S.pos = m.positions; S.patterns = m.patterns; S.undo = m.can_undo; S.redo = m.can_redo; S.changed = m.changed; S.file = m.file;
      // The map cannot draw with any other kind of color, and a file may hold anything.
      for (const f of S.doc.flights) if (!/^#[0-9a-f]{6}$/i.test(f.color)) f.color = "#1f6fd0";
      if (m.checks) S.checks = m.checks; if (m.weather) S.weather = m.weather; if (m.winds) S.winds = m.winds;
      for (const d of m.flights) {
        if (d.track) { let last = null; d.track.unlon = d.track.lon.map((x) => { last = last === null ? x : x + 360 * Math.round((last - x) / 360); return last; }); }
        if (d.sun) { let last = null; d.sun.turn = d.sun.azimuth.map((x) => { last = last === null ? x : x + 360 * Math.round((last - x) / 360); return last; }); }
        d.rev = `${m.flights.length}-${++count}`; if (!d.sun && S.F[d.id]?.sun) d.sun = S.F[d.id].sun;
        S.F[d.id] = d;
      }
      for (const id of Object.keys(S.F)) if (!S.doc.flights.some((f) => f.id === id)) delete S.F[id];
      if (!active()) choose(S.doc.flights[0]?.id ?? null);
      const refs = new Set([...(facts()?.handles ?? []).map((x) => x.ref), ...Object.keys(S.pos).map((n) => `p:${n}`), ...S.doc.annotations.flatMap((a) => a.points.map((_, i) => `a:${a.id}:${i}`)), ...S.doc.boxes.flatMap((b) => b.area.map((_, i) => `b:${b.id}:${i}`))]);
      for (const r of [...S.sel]) if (!refs.has(r)) S.sel.delete(r);
      for (const i of [...S.steps]) if (i >= (active()?.steps.length ?? 0)) S.steps.delete(i);
      if (S.box && !S.doc.boxes.some((b) => b.id === S.box)) S.box = null;
      const s = span(); if (s && (!S.timed || S.when < s[0] || S.when > s[1])) S.when = (s[0] + s[1]) / 2;
      if (drag?.moved) { drawMap(); if (S.cat) { const keep = S.tab; if (keep === "Waypoints") drawPanel(); drawPlot(); } } else draw();
      if (m.done !== false && S.cat) { clearTimeout(whenTimer); whenTimer = setTimeout(refreshLayers, 60); }
    }
    if (m.id) settle(m);
  }
  model.on("msg:custom", onMessage);
  const resize = new ResizeObserver(() => { map.updateSize(); if (S.cat && plotEl.clientWidth && Math.abs(plotEl.clientWidth - W) > 4) drawPlot(); if (S.cat && !root.dataset.ready && mapEl.clientWidth) { fit(); root.dataset.ready = "1"; refreshLayers(); } });
  resize.observe(mapEl);
  const onHeight = () => { mapBox.style.height = `${model.get("height")}px`; };
  model.on("change:height", onHeight);
  drawBars(); say();
  panel.append(h("div.empty", {}, "Waiting for Python. If nothing happens, run the cell again."));
  call("hello").then((m) => {
    if (closed || m.problem) { if (m.problem) tell(m.problem, true); return; }
    S.cat = m.catalog; landData = m.land; useView();
    setProjection(S.doc.view); draw(); map.updateSize();
    if (mapEl.clientWidth) { fit(); root.dataset.ready = "1"; refreshLayers(); }
  });
  // For the browser tests.
  root.pixelOf = (ref) => { const c = near(xy(posOf(ref)), map.getView().getCenter()[0]); return c && map.getPixelFromCoordinate(c); };
  root.pixelAt = (lat, lon) => map.getPixelFromCoordinate(xy([lat, lon]));
  root.state = S; root.request = call;
  return () => { closed = true; clearInterval(playing); clearTimeout(whenTimer); clearTimeout(viewTimer); model.off("msg:custom", onMessage); model.off("change:height", onHeight); resize.disconnect(); map.setTarget(null); el.replaceChildren(); };
}
export default { render };
