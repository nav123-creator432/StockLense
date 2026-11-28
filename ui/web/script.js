// StockLense web UI — talks to the FastAPI backend (backend/api.py).
// Served by FastAPI at http://127.0.0.1:8000, so relative URLs work.
const API = window.location.protocol === "file:" ? "http://127.0.0.1:8000/api" : "/api";

const SUGGESTIONS = [
    "Why did the company's profit decline in the latest quarter?",
    "What are the major risks?",
    "Summarise the latest quarterly results",
    "How is the stock valued — P/E, P/B, EV/EBITDA?",
    "What did management say about the outlook?",
    "Summarise the recent corporate announcements",
];

// Reference palette (validated categorical slots 1-3) + chart ink.
const C = { s1: "#257de0", s2: "#f47230", s3: "#00b894", ink: "#191919", ink2: "#666666",
            grid: "#e7e7e7", good: "#0aac23", bad: "#dc3c3d" };

const $ = (id) => document.getElementById(id);
const state = { ticker: null, stocks: [], dashboardFor: null, chats: {} };

// ── helpers ─────────────────────────────────────────────────
async function api(path, opts = {}) {
    const res = await fetch(API + path, { headers: { "Content-Type": "application/json" }, ...opts });
    if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
    const type = res.headers.get("content-type") || "";
    return type.includes("json") ? res.json() : res.text();
}
const fmtNum = (v, d = 0) => (v === null || v === undefined ? "n/a" : Number(v).toLocaleString("en-IN", { maximumFractionDigits: d, minimumFractionDigits: d }));
const fmtPct = (v) => (v === null || v === undefined ? "n/a" : `${v > 0 ? "+" : ""}${Number(v).toFixed(1)}%`);
const stock = () => state.stocks.find((s) => s.ticker === state.ticker) || {};
function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
}

// ── tabs ────────────────────────────────────────────────────
document.querySelectorAll(".tab").forEach((btn) =>
    btn.addEventListener("click", () => showTab(btn.dataset.tab)));

function showTab(name) {
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${name}`));
    if (name === "dashboard" && state.dashboardFor !== state.ticker) loadDashboard();
    if (name === "dashboard") setTimeout(() => document.querySelectorAll(".js-plotly-plot").forEach((p) => Plotly.Plots.resize(p)), 50);
    if (name === "report") loadLatestReport();
}

// ── stock selection ─────────────────────────────────────────
async function init() {
    try {
        const data = await api("/stocks");
        state.stocks = data.stocks;
        const sel = $("tickerSelect");
        data.stocks.forEach((s) => {
            const o = el("option", null, `${s.name} (${s.ticker})`);
            o.value = s.ticker;
            sel.appendChild(o);
        });
        sel.value = data.default;
        sel.addEventListener("change", () => selectStock(sel.value));
        selectStock(data.default);
    } catch (e) {
        $("messages").appendChild(el("div", "msg ai error", "Cannot reach the backend. Start it with: uvicorn backend.api:app --reload"));
        console.error(e);
    }
}

function selectStock(ticker) {
    state.ticker = ticker;
    const s = stock();
    document.querySelectorAll(".stock-name").forEach((n) => (n.textContent = s.name));
    $("stockMeta").textContent = `${s.sector || ""} · ${s.documents?.length || 0} documents`;
    renderChat();
    state.dashboardFor = null;
    const active = document.querySelector(".tab.active").dataset.tab;
    if (active === "dashboard") loadDashboard();
    if (active === "report") loadLatestReport();
}

// ── CHAT ────────────────────────────────────────────────────
function renderChips() {
    const chips = $("chips");
    chips.innerHTML = "";
    SUGGESTIONS.forEach((q) => {
        const b = el("button", "chip", q);
        b.type = "button";
        b.addEventListener("click", () => submitQuestion(q));
        chips.appendChild(b);
    });
}

function renderChat() {
    const history = state.chats[state.ticker] || [];
    $("messages").innerHTML = "";
    $("welcome").style.display = history.length ? "none" : "block";
    history.forEach((m) => (m.role === "user" ? addUser(m.text) : addAnswer(m.data)));
}

function addUser(text) {
    $("messages").appendChild(el("div", "msg user", text));
    scrollChat();
}

function addAnswer(data) {
    const box = el("div", "msg ai");
    const body = el("div", "answer");
    // the "Sources: [1][2]" line is shown as the expandable list below instead
    const answer = (data.answer || "No answer was returned.").replace(/^\s*\**\s*Sources:?\s*\**.*$/gim, "").trim();
    body.innerHTML = window.marked && window.DOMPurify
        ? DOMPurify.sanitize(marked.parse(answer, { breaks: true }))
        : answer;
    box.appendChild(body);

    if (data.query_type) {
        const meta = el("div", "answer-meta");
        const labels = { specific_ref: "Direct lookup", conceptual: "Conceptual (HyDE)", multi_hop: "Multi-hop reasoning" };
        meta.appendChild(el("span", "pill", labels[data.query_type] || data.query_type));
        if (data.path === "generated") meta.appendChild(el("span", "pill good", "✓ Fact-checked against sources"));
        if (data.elapsed) meta.appendChild(el("span", "muted", `${data.elapsed.toFixed(1)}s`));
        box.appendChild(meta);
    }

    const cites = data.citations || [];
    if (cites.length) {
        const det = el("details", "sources");
        det.appendChild(el("summary", null, `Sources (${cites.length})`));
        const ul = el("ul");
        cites.forEach((c) => {
            const li = el("li");
            const page = c.page !== null && c.page !== undefined ? ` · p. ${c.page}` : "";
            li.appendChild(el("strong", null, `[${c.id}] `));
            li.appendChild(document.createTextNode(`${c.source_file}${page}`));
            if (c.doc_type) li.appendChild(el("span", "tag", c.doc_type));
            if (c.snippet) li.appendChild(el("div", "snippet", c.snippet.replace(/\s+/g, " ") + "…"));
            ul.appendChild(li);
        });
        det.appendChild(ul);
        box.appendChild(det);
    }
    $("messages").appendChild(box);
    scrollChat();
}

function scrollChat() {
    const m = $("messages");
    m.lastElementChild?.scrollIntoView({ behavior: "smooth", block: "end" });
}

async function submitQuestion(query) {
    query = query.trim();
    if (!query) return;
    const ticker = state.ticker;
    const history = (state.chats[ticker] = state.chats[ticker] || []);
    $("welcome").style.display = "none";
    history.push({ role: "user", text: query });
    addUser(query);
    $("userQuery").value = "";

    const loading = el("div", "msg ai loading", "Researching filings and market data…");
    $("messages").appendChild(loading);
    $("sendButton").disabled = true;
    const t0 = performance.now();
    try {
        const data = await api("/ask", { method: "POST", body: JSON.stringify({ query, ticker }) });
        data.elapsed = (performance.now() - t0) / 1000;
        history.push({ role: "ai", data });
        loading.remove();
        if (state.ticker === ticker) addAnswer(data);
    } catch (e) {
        loading.textContent = "Something went wrong getting an answer. Check that the backend is running and your GROQ_API_KEY is set.";
        loading.classList.add("error");
        console.error(e);
    } finally {
        $("sendButton").disabled = false;
        $("userQuery").focus();
    }
}

$("chatForm").addEventListener("submit", (e) => { e.preventDefault(); submitQuestion($("userQuery").value); });
$("userQuery").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submitQuestion($("userQuery").value); }
});

// ── DASHBOARD ───────────────────────────────────────────────
const baseLayout = (extra = {}) => ({
    margin: { l: 56, r: 16, t: 8, b: 36 },
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "system-ui, -apple-system, Segoe UI, sans-serif", size: 12, color: C.ink2 },
    xaxis: { gridcolor: C.grid, linecolor: C.grid, zeroline: false },
    yaxis: { gridcolor: C.grid, linecolor: C.grid, zeroline: false },
    hovermode: "x unified",
    hoverlabel: { bgcolor: "#fff", bordercolor: C.grid, font: { color: C.ink } },
    showlegend: false,
    ...extra,
});
const plotCfg = { displayModeBar: false, responsive: true };

async function loadDashboard() {
    const ticker = state.ticker;
    state.dashboardFor = ticker;
    $("kpis").innerHTML = '<div class="muted">Loading market data…</div>';
    try {
        const d = await api(`/stock/${ticker}/dashboard`);
        if (state.ticker !== ticker) return;
        renderDashboard(d);
    } catch (e) {
        $("kpis").innerHTML = '<div class="error">Could not load market data. Check your internet connection (Yahoo Finance).</div>';
        console.error(e);
    }
    loadNews(ticker);
    renderDocs();
}

function kpi(label, value, sub, tone) {
    const k = el("div", "kpi");
    k.appendChild(el("div", "k", label));
    k.appendChild(el("div", "v", value));
    if (sub) k.appendChild(el("div", `s ${tone || ""}`, sub));
    return k;
}

function renderDashboard(d) {
    const f = d.fundamentals, t = d.technicals;
    if (!window.Plotly) {   // CDN blocked/offline: keep the rest of the dashboard working
        window.Plotly = { newPlot: (id) => { $(id).innerHTML = '<p class="muted">Charts need internet access (Plotly CDN).</p>'; },
                          Plots: { resize: () => {} } };
    }
    const r = Object.fromEntries(d.ratios.map((x) => [x.key, x]));
    $("dashAsOf").textContent = d.fetched_at
        ? `Market data from Yahoo Finance, fetched ${new Date(d.fetched_at).toLocaleString("en-IN")}`
        : "No market data available yet";

    const lq = f.latest_quarter || {};
    const tone = (v) => (v === null || v === undefined ? "" : v >= 0 ? "pos" : "neg");
    const k = $("kpis");
    k.innerHTML = "";
    k.appendChild(kpi("Price", f.price ? `₹${fmtNum(f.price, 2)}` : "n/a",
        t.available ? `1Y ${fmtPct(t.returns["1y"])}` : "", tone(t.returns?.["1y"])));
    k.appendChild(kpi("Market cap", f.market_cap_cr ? `₹${fmtNum(f.market_cap_cr)} cr` : "n/a"));
    k.appendChild(kpi("P/E (TTM)", r.pe.display, `P/B ${r.pb.display}`));
    k.appendChild(kpi("ROE", r.roe.display, `ROCE ${r.roce.display}`));
    k.appendChild(kpi(`Revenue ${lq.period || ""}`, fmtPct(lq.revenue_yoy), "YoY", tone(lq.revenue_yoy)));
    k.appendChild(kpi(`Net profit ${lq.period || ""}`, fmtPct(lq.profit_yoy), "YoY", tone(lq.profit_yoy)));

    // ratios table, grouped
    const groups = [
        ["Valuation", ["pe", "pb", "ev_ebitda", "dividend_yield"]],
        ["Returns & margins", ["roe", "roce", "ebitda_margin", "operating_margin", "net_margin"]],
        ["Balance sheet", ["debt_to_equity", "interest_coverage", "current_ratio", "cfo_to_pat"]],
        ["Growth", ["revenue_growth_yoy", "profit_growth_yoy", "revenue_cagr_3y"]],
    ];
    $("ratioFy").textContent = f.latest_fy ? `· ${f.latest_fy}` : "";
    const tbl = $("ratioTable");
    tbl.innerHTML = "";
    groups.forEach(([g, keys]) => {
        const h = el("tr", "group");
        const th = el("th", null, g);
        th.colSpan = 2;
        h.appendChild(th);
        tbl.appendChild(h);
        keys.forEach((key) => {
            const tr = el("tr");
            tr.appendChild(el("td", null, r[key].label));
            tr.appendChild(el("td", null, r[key].display));
            tbl.appendChild(tr);
        });
    });

    // signals
    const sig = $("signals");
    sig.innerHTML = "";
    (t.signals || []).forEach((s) => {
        const li = el("li", `signal ${s.tone}`);
        li.appendChild(el("span", "icon", s.tone === "positive" ? "▲" : s.tone === "negative" ? "▼" : "●"));
        const txt = el("div");
        txt.appendChild(el("strong", null, s.name));
        txt.appendChild(el("div", "muted", s.value));
        li.appendChild(txt);
        sig.appendChild(li);
    });
    if (!t.signals?.length) sig.appendChild(el("li", "muted", "Price history unavailable."));

    // price chart (one y-axis, three series, legend + direct labels via names)
    if (t.available) {
        const s = t.series;
        Plotly.newPlot("priceChart", [
            { x: s.date, y: s.close, name: "Close", type: "scatter", mode: "lines", line: { color: C.s1, width: 2 },
              hovertemplate: "₹%{y:,.2f}" },
            { x: s.date, y: s.sma50, name: "50-DMA", type: "scatter", mode: "lines", line: { color: C.s2, width: 2 },
              hovertemplate: "₹%{y:,.2f}" },
            { x: s.date, y: s.sma200, name: "200-DMA", type: "scatter", mode: "lines", line: { color: C.s3, width: 2 },
              hovertemplate: "₹%{y:,.2f}" },
        ], baseLayout({ showlegend: true, legend: { orientation: "h", y: 1.08, x: 0 },
                        yaxis: { gridcolor: C.grid, tickprefix: "₹", zeroline: false } }), plotCfg);

        Plotly.newPlot("rsiChart", [
            { x: s.date, y: s.rsi14, name: "RSI", type: "scatter", mode: "lines", line: { color: C.s1, width: 2 },
              hovertemplate: "%{y:.1f}" },
        ], baseLayout({
            margin: { l: 36, r: 8, t: 4, b: 28 },
            yaxis: { range: [0, 100], tickvals: [30, 70], gridcolor: C.grid, zeroline: false },
            shapes: [30, 70].map((y) => ({ type: "line", xref: "paper", x0: 0, x1: 1, y0: y, y1: y,
                                           line: { color: C.ink2, width: 1, dash: "dot" } })),
        }), plotCfg);
    } else {
        $("priceChart").innerHTML = '<p class="muted">Price history unavailable.</p>';
        $("rsiChart").innerHTML = "";
    }

    // quarterly bars — oldest to newest, two separate charts (no dual axis)
    const q = [...(f.quarterly || [])].reverse();
    const bar = (id, key, color) => {
        if (!q.length) { $(id).innerHTML = '<p class="muted">Quarterly data unavailable.</p>'; return; }
        const ys = q.map((x) => x[key]);
        Plotly.newPlot(id, [{
            x: q.map((x) => x.period), y: ys, type: "bar",
            marker: { color: ys.map((v) => (v !== null && v < 0 ? C.bad : color)) },
            text: ys.map((v, i) => (i === ys.length - 1 && v !== null ? fmtNum(v) : "")),
            textposition: "outside", cliponaxis: false,
            hovertemplate: "%{x}<br>₹%{y:,.0f} cr<extra></extra>",
        }], baseLayout({ hovermode: "closest", bargap: 0.35, yaxis: { gridcolor: C.grid, zeroline: true, zerolinecolor: C.ink2 } }), plotCfg);
    };
    bar("revChart", "revenue_cr", C.s1);
    bar("profitChart", "net_income_cr", C.s1);
}

async function loadNews(ticker) {
    const list = $("newsList");
    list.innerHTML = '<li class="muted">Loading…</li>';
    try {
        const d = await api(`/stock/${ticker}/news?limit=8`);
        if (state.ticker !== ticker) return;
        list.innerHTML = "";
        if (!d.items.length) list.appendChild(el("li", "muted", "No recent headlines found."));
        d.items.forEach((n) => {
            const li = el("li");
            const a = el("a", null, n.title);
            a.href = n.url || "#";
            a.target = "_blank";
            a.rel = "noopener";
            li.appendChild(a);
            li.appendChild(el("div", "muted", `${n.publisher || ""} ${n.published ? "· " + String(n.published).slice(0, 10) : ""}`));
            list.appendChild(li);
        });
    } catch (e) {
        list.innerHTML = '<li class="muted">News unavailable.</li>';
    }
}

function renderDocs() {
    const ul = $("docList");
    ul.innerHTML = "";
    const docs = stock().documents || [];
    if (!docs.length) ul.appendChild(el("li", "muted", "No PDFs indexed. Add them to data/raw_pdfs/" + state.ticker + "/"));
    docs.forEach((d) => {
        const li = el("li");
        li.appendChild(el("span", "tag", d.doc_type_label));
        li.appendChild(document.createTextNode(` ${d.period || ""}`));
        li.appendChild(el("div", "muted small", d.source_file));
        ul.appendChild(li);
    });
}

$("refreshBtn").addEventListener("click", async () => {
    $("refreshBtn").disabled = true;
    try { await api(`/stock/${state.ticker}/refresh`, { method: "POST" }); } catch (e) { console.error(e); }
    $("refreshBtn").disabled = false;
    loadDashboard();
});

// ── REPORT ──────────────────────────────────────────────────
function showReport(html, ticker) {
    $("reportFrame").srcdoc = html;
    $("printReportBtn").disabled = false;
    const a = $("downloadReportBtn");
    a.href = `${API}/stock/${ticker}/report?download=true`;
    a.classList.remove("disabled");
}

async function loadLatestReport() {
    const ticker = state.ticker;
    $("reportFrame").srcdoc = "";
    $("printReportBtn").disabled = true;
    $("downloadReportBtn").classList.add("disabled");
    try {
        const html = await api(`/stock/${ticker}/report`);
        if (state.ticker === ticker) {
            showReport(html, ticker);
            $("reportStatus").textContent = "Showing the latest generated report. Click Generate to create a fresh one.";
        }
    } catch {
        $("reportStatus").textContent = "No report yet for this stock. Click Generate (takes 1–3 minutes).";
    }
}

$("genReportBtn").addEventListener("click", async () => {
    const ticker = state.ticker;
    const btn = $("genReportBtn");
    btn.disabled = true;
    const t0 = Date.now();
    const timer = setInterval(() => {
        $("reportStatus").textContent = `Generating report… ${Math.round((Date.now() - t0) / 1000)}s (running 5 research questions through the RAG pipeline)`;
    }, 1000);
    try {
        const r = await api(`/stock/${ticker}/report`, { method: "POST" });
        if (state.ticker === ticker) {
            showReport(r.html, ticker);
            $("reportStatus").textContent = `Report generated at ${r.generated_at} in ${r.generation_seconds}s.`;
        }
    } catch (e) {
        $("reportStatus").textContent = "Report generation failed. Check the backend console (often a Groq rate limit — wait a minute and retry).";
        console.error(e);
    } finally {
        clearInterval(timer);
        btn.disabled = false;
    }
});

$("printReportBtn").addEventListener("click", () => $("reportFrame").contentWindow.print());

renderChips();
init();
