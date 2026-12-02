'use strict';
{
// ---------- helpers ----------
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pref = (k, d) => { try { return localStorage.getItem('nv-' + k) || d } catch (e) { return d } };
const save = (k, v) => { try { localStorage.setItem('nv-' + k, v) } catch (e) { } };
// light clean-up of inline TeX for display: $4{,}500$ → 4,500; leaves real formulas alone
const tex = s => String(s ?? '').replace(/\$([^$]{1,60})\$/g, (m, x) => /\\(?!%|,|;|!)[a-zA-Z]{2,}/.test(x) ? m : x.replace(/\{,\}/g, ',').replace(/\\([%,;!])/g, (_, c) => c === '%' ? '%' : ' ').replace(/[{}]/g, ''));
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

const T = {
  en: {
    title: 'Paper Map', mU: 'UMAP 2D', mX: 'PCA 2D', mSU: 'Sphere UMAP', mSP: 'Sphere PCA',
    allS: 'All types', allV: 'All venues', allA: 'All areas', search: 'Search title, author, abstract',
    hint2: 'Drag to pan · scroll to zoom · click a dot', hint3: 'Drag to rotate · scroll to zoom · click a dot',
    reset: 'Reset view', theme: ['Dark', 'Light'], lang: '中文',
    sub: (v, n, k) => `${v.toLocaleString()} of ${n.toLocaleString()} papers · ${k} topics`,
    evr: (p, d) => ` · first ${d} PCs explain ${p}% of variance`,
    topics: 'Topics', topicsHint: 'Click a topic to isolate it, again to clear. Click any dot to read the paper.',
    backTopics: '← All topics', backSearch: '← Search results', backTopic: t => `← ${t}`,
    results: (q, n) => `“${q}” · ${n} papers`, resHint: 'Matches are outlined on the map.',
    similar: 'Most similar papers', page: 'NeurIPS page', or: 'OpenReview', pdf: 'PDF', code: 'Code',
    loadingAbs: 'Loading abstract…', noAbs: 'Abstract not available yet — open the NeurIPS page.', inTopic: n => `${n} papers in this topic`, more: 'Show more',
    authorsMore: n => ` and ${n - 12} more`, loading: (a, b) => `Loading ${a} / ${b} MB…`,
    built: (d, m) => `Built ${d} · embeddings: ${m} · data: neurips.cc`, none: 'No papers match these filters.',
    st: ['Poster', 'Spotlight', 'Oral'], fail: 'Could not load data: ',
  },
  zh: {
    title: '论文地图', mU: 'UMAP 2D', mX: 'PCA 2D', mSU: '球面 UMAP', mSP: '球面 PCA',
    allS: '全部类型', allV: '全部会场', allA: '全部领域', search: '搜标题 / 作者 / 摘要',
    hint2: '拖动平移 · 滚轮缩放 · 点击圆点', hint3: '拖动旋转 · 滚轮缩放 · 点击圆点',
    reset: '重置视图', theme: ['暗色', '亮色'], lang: 'EN',
    sub: (v, n, k) => `显示 ${v.toLocaleString()} / ${n.toLocaleString()} 篇 · ${k} 个主题`,
    evr: (p, d) => ` · 前 ${d} 个主成分解释 ${p}% 方差`,
    topics: '主题', topicsHint: '点主题只看这一簇（再点取消），点任一圆点读摘要。',
    backTopics: '← 全部主题', backSearch: '← 搜索结果', backTopic: t => `← ${t}`,
    results: (q, n) => `“${q}” · ${n} 篇`, resHint: '匹配的论文在地图上描边显示。',
    similar: '内容最相近的论文', page: 'NeurIPS 页面', or: 'OpenReview', pdf: 'PDF', code: '代码',
    loadingAbs: '正在载入摘要…', noAbs: '暂时没有摘要，请打开 NeurIPS 页面查看。', inTopic: n => `本主题 ${n} 篇`, more: '显示更多',
    authorsMore: n => ` 等 ${n} 人`, loading: (a, b) => `正在载入 ${a} / ${b} MB…`,
    built: (d, m) => `构建于 ${d} · 嵌入模型 ${m} · 数据来自 neurips.cc`, none: '没有符合筛选条件的论文。',
    st: ['Poster', 'Spotlight', 'Oral'], fail: '数据载入失败：',
  },
};
const AREA_ZH = {
  'Applications': '应用', 'Deep Learning': '深度学习', 'General Machine Learning': '通用机器学习',
  'Theory': '理论', 'Computer Vision': '计算机视觉', 'Data-centric AI': '以数据为中心的 AI', 'Optimization': '优化', 'Probabilistic Methods': '概率方法',
  'Reinforcement Learning': '强化学习', 'Social Aspects': '社会影响', 'Neuroscience and Cognitive Science': '神经科学与认知',
  'Evaluation': '评测', 'Infrastructure': '基础设施', 'Data': '数据', 'Machine Learning for Sciences': '科学中的机器学习',
};
const SITE_ZH = { Sydney: '悉尼', Atlanta: '亚特兰大', Paris: '巴黎' };

let lang = pref('lang', 'en'), theme = pref('theme', 'light');
const L = () => T[lang];

// ---------- oklch → sRGB (gamut-mapped by chroma reduction) ----------
function oklchRGB(Lc, C, h) {
  const tryC = c => {
    const a = c * Math.cos(h * Math.PI / 180), b = c * Math.sin(h * Math.PI / 180);
    const l_ = Lc + 0.3963377774 * a + 0.2158037573 * b, m_ = Lc - 0.1055613458 * a - 0.0638541728 * b, s_ = Lc - 0.0894841775 * a - 1.291485548 * b;
    const l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s];
  };
  let c = C, v = tryC(c);
  for (let i = 0; i < 30 && v.some(x => x < -1e-4 || x > 1.0001); i++) { c *= 0.92; v = tryC(c); }
  const g = x => { x = Math.min(1, Math.max(0, x)); return Math.round(255 * (x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055)); };
  return `rgb(${g(v[0])},${g(v[1])},${g(v[2])})`;
}
let COL = [], DIM = '', ACC = '', INK = '', BG = '', LINE = '', SPHERE = '', MUTE = '';
function palette() {
  const dark = theme === 'dark', K = CL.length;
  COL = CL.map((_, k) => {
    const h = (k * 137.508 + 25) % 360, band = k % 3;
    const Lc = (dark ? [0.74, 0.82, 0.66] : [0.62, 0.72, 0.53])[band];
    return oklchRGB(Lc, band === 1 ? 0.14 : 0.17, h);
  });
  DIM = dark ? 'rgba(150,160,175,0.16)' : 'rgba(110,120,135,0.14)';
  const cs = getComputedStyle(document.documentElement);
  const v = n => cs.getPropertyValue(n).trim();
  ACC = v('--acc'); INK = v('--ink'); BG = v('--bg'); LINE = v('--line'); SPHERE = v('--sphere'); MUTE = v('--mute');
  void K;
}

// ---------- data ----------
let META, PTS, DET = null, CL = [], N = 0, MEM = [], LOWT = [], LOWD = null;
const XY = {};                         // layout → Float32Array
let VIS, EMPH = null;                  // Uint8Array masks
const st = { m: 'u', s: -1, v: 0, a: -1, q: '', focus: null, sel: null, hits: null, hover: -1, topicLimit: 120 };

async function getJSON(url, onBytes) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + ' ' + r.status);
  if (!onBytes || !r.body) return r.json();
  const rd = r.body.getReader(); const ch = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; ch.push(value); n += value.length; onBytes(n); }
  return JSON.parse(new TextDecoder().decode(await new Blob(ch).arrayBuffer()));
}

// ---------- view state ----------
const cv = $('#cv'), ctx = cv.getContext('2d'), stage = $('#stage');
let W = 0, H = 0, dpr = 1;
const V2 = { u: { s: 1, cx: 0, cy: 0 }, x: { s: 1, cx: 0, cy: 0 } };
const V3 = { su: { R: rot0(), z: 1 }, sp: { R: rot0(), z: 1 } };
function rot0() { return mul(rx(-0.35), ry(0.6)); }
function rx(a) { const c = Math.cos(a), s = Math.sin(a); return [1, 0, 0, 0, c, -s, 0, s, c]; }
function ry(a) { const c = Math.cos(a), s = Math.sin(a); return [c, 0, s, 0, 1, 0, -s, 0, c]; }
function mul(A, B) { const C = new Array(9); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) C[i * 3 + j] = A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j]; return C; }
const is3 = (m = st.m) => m === 'su' || m === 'sp';
const base2 = () => Math.min(W, H) / 2.55;
const rad3 = () => Math.min(W, H) * 0.41;

let SX, SY, SZ, FX, FY, anim = null;  // projected screen coords; FX/FY = animation start
function project() {
  const m = st.m, P = XY[m];
  if (is3()) {
    const { R, z } = V3[m], r = rad3() * z, cx = W / 2, cy = H / 2;
    for (let i = 0; i < N; i++) {
      const x = P[3 * i], y = P[3 * i + 1], w = P[3 * i + 2];
      SX[i] = cx + r * (R[0] * x + R[1] * y + R[2] * w);
      SY[i] = cy - r * (R[3] * x + R[4] * y + R[5] * w);
      SZ[i] = R[6] * x + R[7] * y + R[8] * w;
    }
  } else {
    const v = V2[m], k = base2() * v.s, cx = W / 2, cy = H / 2;
    for (let i = 0; i < N; i++) { SX[i] = cx + (P[2 * i] - v.cx) * k; SY[i] = cy - (P[2 * i + 1] - v.cy) * k; SZ[i] = 1; }
  }
}
function anchor(k) {
  const a = CL[k].at[st.m];
  if (is3()) {
    const { R, z } = V3[st.m], r = rad3() * z * 1.04;
    const [x, y, w] = a;
    return [W / 2 + r * (R[0] * x + R[1] * y + R[2] * w), H / 2 - r * (R[3] * x + R[4] * y + R[5] * w), R[6] * x + R[7] * y + R[8] * w];
  }
  const v = V2[st.m], k2 = base2() * v.s;
  return [W / 2 + (a[0] - v.cx) * k2, H / 2 - (a[1] - v.cy) * k2, 1];
}

// ---------- drawing ----------
let dirty = false;
function req() { if (!dirty) { dirty = true; requestAnimationFrame(draw); } }
function draw() {
  dirty = false;
  if (!N) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const three = is3();
  let X = SX, Y = SY, t = 1;
  if (anim) {
    t = Math.min(1, (performance.now() - anim.t0) / anim.d);
    const e = t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
    X = anim.X; Y = anim.Y;
    for (let i = 0; i < N; i++) { X[i] = FX[i] + (SX[i] - FX[i]) * e; Y[i] = FY[i] + (SY[i] - FY[i]) * e; }
    if (t >= 1) { anim = null; X = SX; Y = SY; } else req();
  }
  if (three) {
    const r = rad3() * V3[st.m].z;
    const g = ctx.createRadialGradient(W / 2 - r * .35, H / 2 - r * .4, r * .1, W / 2, H / 2, r);
    g.addColorStop(0, BG); g.addColorStop(1, SPHERE);
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(W / 2, H / 2, r, 0, 6.2832); ctx.fill();
    ctx.strokeStyle = LINE; ctx.lineWidth = 1; ctx.stroke();
  }
  const zoom = three ? V3[st.m].z : V2[st.m].s;
  const r0 = Math.max(1.6, Math.min(5.5, (three ? 2.1 : 2.5) * Math.sqrt(zoom) * Math.sqrt(Math.min(W, H) / 700)));
  const passes = three ? [0, 1] : [1];
  for (const front of passes) {
    const inPass = i => !three || (front ? SZ[i] >= 0 : SZ[i] < 0);
    const r = front ? r0 : r0 * .75;
    ctx.globalAlpha = front ? 1 : .32;
    // dimmed layer
    if (EMPH) {
      ctx.fillStyle = DIM; ctx.beginPath();
      for (let i = 0; i < N; i++) if (VIS[i] && !EMPH[i] && inPass(i)) { ctx.moveTo(X[i] + r, Y[i]); ctx.arc(X[i], Y[i], r, 0, 6.2832); }
      ctx.fill();
    }
    for (let k = 0; k < CL.length; k++) {
      const M = MEM[k]; ctx.fillStyle = COL[k]; ctx.beginPath(); let any = false;
      const rr = EMPH ? r * 1.15 : r;
      for (let j = 0; j < M.length; j++) {
        const i = M[j];
        if (!VIS[i] || (EMPH && !EMPH[i]) || !inPass(i)) continue;
        ctx.moveTo(X[i] + rr, Y[i]); ctx.arc(X[i], Y[i], rr, 0, 6.2832); any = true;
      }
      if (any) ctx.fill();
    }
    if (st.hits && EMPH && front) {
      ctx.strokeStyle = INK; ctx.lineWidth = 1; ctx.beginPath();
      for (const i of st.hits) if (VIS[i] && inPass(i)) { ctx.moveTo(X[i] + r0 * 1.15 + 1.5, Y[i]); ctx.arc(X[i], Y[i], r0 * 1.15 + 1.5, 0, 6.2832); }
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
  // selection: neighbour links + rings
  if (st.sel != null && t >= 1) {
    const s = st.sel, nb = PTS.nb;
    ctx.strokeStyle = ACC; ctx.globalAlpha = .55; ctx.lineWidth = 1.2; ctx.beginPath();
    for (let j = 0; j < 8; j++) { const i = nb[s * 8 + j]; if (three && SZ[i] < 0 && SZ[s] < 0) continue; ctx.moveTo(X[s], Y[s]); ctx.lineTo(X[i], Y[i]); }
    ctx.stroke(); ctx.globalAlpha = 1;
    for (let j = 0; j < 8; j++) { const i = nb[s * 8 + j]; ring(X[i], Y[i], r0 + 2.5, COL[PTS.c[i]], 2); }
    ctx.fillStyle = ACC; ctx.beginPath(); ctx.arc(X[s], Y[s], r0 + 3.5, 0, 6.2832); ctx.fill();
    ring(X[s], Y[s], r0 + 6.5, ACC, 2);
  }
  if (st.hover >= 0 && st.hover !== st.sel && t >= 1) ring(X[st.hover], Y[st.hover], r0 + 4, INK, 1.5);
  if (t >= 1) labels();
}
function ring(x, y, r, c, w) { ctx.strokeStyle = c; ctx.lineWidth = w; ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.stroke(); }

let LBOX = [];
function labels() {
  LBOX = [];
  if (W < 380) return;
  const three = is3(), boxes = [];
  ctx.font = `500 12px Inter, "Noto Sans SC", sans-serif`;
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.lineJoin = 'round';
  const cnt = visCount();
  const order = CL.map((_, k) => k).sort((a, b) => (b === st.focus) - (a === st.focus) || cnt[b] - cnt[a]);
  for (const k of order) {
    if (cnt[k] < 5) continue;
    const [x, y, z] = anchor(k);
    if (three && z < 0.12) continue;
    const txt = CL[k][lang], w = ctx.measureText(txt).width + 10, h = 18;
    const b = [x - w / 2, y - h / 2, x + w / 2, y + h / 2];
    if (b[0] < 2 || b[2] > W - 2 || b[1] < 2 || b[3] > H - 40) continue;
    if (boxes.some(o => b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1])) continue;
    boxes.push(b); LBOX.push([...b, k]);
    const dim = st.focus != null && st.focus !== k;
    ctx.globalAlpha = dim ? .45 : 1;
    ctx.font = `${k === st.focus ? 700 : 500} 12px Inter, "Noto Sans SC", sans-serif`;
    ctx.strokeStyle = BG; ctx.lineWidth = 4; ctx.strokeText(txt, x, y);
    ctx.fillStyle = INK; ctx.fillText(txt, x, y);
  }
  ctx.globalAlpha = 1;
}

// ---------- filtering / emphasis ----------
let CNT = null;
function visCount() { return CNT; }
function applyFilters() {
  CNT = new Array(CL.length).fill(0);
  for (let i = 0; i < N; i++) {
    const ok = (st.s < 0 || PTS.s[i] === st.s) && (!st.v || (PTS.v[i] & st.v)) && (st.a < 0 || PTS.a[i] === st.a);
    VIS[i] = ok ? 1 : 0; if (ok) CNT[PTS.c[i]]++;
  }
  emphasis();
}
function emphasis() {
  if (st.hits) { EMPH = new Uint8Array(N); for (const i of st.hits) EMPH[i] = 1; }
  else if (st.focus != null) { EMPH = new Uint8Array(N); for (const i of MEM[st.focus]) EMPH[i] = 1; }
  else EMPH = null;
}
const visN = () => { let n = 0; for (let i = 0; i < N; i++) n += VIS[i]; return n; };

// ---------- hit testing ----------
function pick(px, py) {
  let best = -1, bd = 14 * 14;
  const three = is3();
  for (let i = 0; i < N; i++) {
    if (!VIS[i] || (three && SZ[i] < 0)) continue;
    const dx = SX[i] - px, dy = SY[i] - py, d = dx * dx + dy * dy;
    if (d < bd || (d === bd && EMPH && EMPH[i])) { bd = d; best = i; }
  }
  return best;
}
const pickLabel = (x, y) => { for (const b of LBOX) if (x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]) return b[4]; return -1; };

// ---------- side panel ----------
const side = $('#side');
const dot = k => `<span class="dot" style="background:${COL[k]}"></span>`;
const stTag = s => s ? `<em class="s${s}">${s === 2 ? 'Oral' : 'Spotlight'}</em>` : '';
const item = i => `<li tabindex="0" data-i="${i}">${dot(PTS.c[i])}<span>${esc(tex(PTS.t[i]))}${stTag(PTS.s[i])}</span></li>`;
const siteName = s => lang === 'zh' ? (SITE_ZH[s] || s) : s;

function renderSide() {
  const l = L();
  if (st.sel != null) {
    const i = st.sel, k = PTS.c[i], d = DET && DET[i];
    const back = st.hits ? l.backSearch : st.focus != null ? l.backTopic(CL[st.focus][lang]) : l.backTopics;
    let body = `<button class="back" data-act="back">${esc(back)}</button><h2>${esc(tex(PTS.t[i]))}</h2>
      <div class="badges">${PTS.s[i] ? `<span class="bd s${PTS.s[i]}">${l.st[PTS.s[i]]}</span>` : `<span class="bd">Poster</span>`}
      <span class="bd" data-c="${k}" style="cursor:pointer">${dot(k)}${esc(CL[k][lang])}</span>
      ${d && d[3] ? d[3].split(' / ').map(s => `<span class="bd">${esc(s)}</span>`).join('') : ''}</div>`;
    if (d) {
      const au = d[0] ? d[0].split(', ') : [];
      body += `<p class="meta">${esc(au.slice(0, 12).join(', '))}${au.length > 12 ? esc(l.authorsMore(au.length)) : ''}${d[1] ? '<br>' + esc(d[1]) : ''}${d[4] ? '<br>' + esc(d[4].replace('->', ' › ')) : ''}</p>`;
    }
    const links = [`<a href="https://neurips.cc/virtual/${META.year}/poster/${PTS.id[i]}" target="_blank" rel="noopener">${l.page}</a>`];
    if (PTS.f[i]) links.push(`<a href="https://openreview.net/forum?id=${encodeURIComponent(PTS.f[i])}" target="_blank" rel="noopener">${l.or}</a>`);
    if (d && /^https?:/.test(d[6])) links.push(`<a href="${esc(d[6])}" target="_blank" rel="noopener">${l.pdf}</a>`);
    if (d && /^https?:/.test(d[5])) links.push(`<a href="${esc(d[5])}" target="_blank" rel="noopener">${l.code}</a>`);
    body += `<div class="links">${links.join('')}</div>`;
    body += !d ? `<p class="hint">${l.loadingAbs}</p>` : d[2] ? `<p class="abs">${esc(tex(d[2]))}</p>` : `<p class="hint">${l.noAbs}</p>`;
    const nb = []; for (let j = 0; j < 8; j++) nb.push(PTS.nb[i * 8 + j]);
    body += `<h3>${l.similar}</h3><ul class="rl">${nb.map(item).join('')}</ul>`;
    side.innerHTML = body;
  } else if (st.hits) {
    const h = st.hits.filter(i => VIS[i]);
    side.innerHTML = `<h2>${esc(l.results(st.q, h.length))}</h2><p class="hint">${l.resHint}</p>
      <ul class="rl">${h.slice(0, 300).map(item).join('')}</ul>`;
  } else if (st.focus != null) {
    const k = st.focus;
    const list = MEM[k].filter(i => VIS[i]).sort((a, b) => PTS.s[b] - PTS.s[a] || PTS.t[a].localeCompare(PTS.t[b]));
    side.innerHTML = `<button class="back" data-act="unfocus">${l.backTopics}</button>
      <h2>${dot(k)} ${esc(CL[k][lang])}</h2><p class="hint">${esc(CL[k].kw.join(' · '))}<br>${l.inTopic(list.length)}</p>
      <ul class="rl">${list.slice(0, st.topicLimit).map(item).join('')}</ul>
      ${list.length > st.topicLimit ? `<button class="more" data-act="more">${l.more} (${list.length - st.topicLimit})</button>` : ''}`;
  } else {
    const order = CL.map((_, k) => k).sort((a, b) => CNT[b] - CNT[a]);
    side.innerHTML = `<h2>${l.topics}</h2><p class="hint">${l.topicsHint}</p>
      <ul class="clist">${order.filter(k => CNT[k]).map(k => `<li tabindex="0" data-c="${k}">${dot(k)}<span>${esc(CL[k][lang])}<small>${esc(CL[k].kw.slice(0, 5).join(' · '))}</small></span><span class="n">${CNT[k]}</span></li>`).join('') || `<li>${l.none}</li>`}</ul>
      <p class="foot">${esc(l.built(META.built, META.model))} · <a href="https://github.com/Matt-V50/NeurIPSVisualizator" target="_blank" rel="noopener">GitHub</a></p>`;
  }
}
function select(i, keepScroll) {
  st.sel = i; st.hover = -1;
  renderSide(); if (!keepScroll) side.scrollTop = 0;
  try { history.replaceState(null, '', i == null ? location.pathname + location.search : '#p' + PTS.id[i]); } catch (e) { }
  if (i != null && is3()) faceTo(i); else req();
}
function setFocus(k) {
  st.focus = st.focus === k ? null : k; st.sel = null; st.topicLimit = 120;
  emphasis(); renderSide(); side.scrollTop = 0; req();
}
// rotate the sphere so a selected point faces the viewer
function faceTo(i) {
  const P = XY[st.m], v = [P[3 * i], P[3 * i + 1], P[3 * i + 2]];
  const yaw = Math.atan2(v[0], v[2]), pitch = Math.asin(Math.max(-1, Math.min(1, v[1])));
  const target = mul(rx(pitch * 0.85), ry(-yaw));
  const start = V3[st.m].R.slice(), t0 = performance.now(), d = reduce ? 0 : 450;
  const step = () => {
    const t = d ? Math.min(1, (performance.now() - t0) / d) : 1, e = 1 - Math.pow(1 - t, 3);
    const R = start.map((a, j) => a + (target[j] - a) * e);
    V3[st.m].R = ortho(R); project(); draw();
    if (t < 1) requestAnimationFrame(step);
  };
  step();
}
function ortho(R) { // Gram–Schmidt to keep the matrix a rotation
  const a = [R[0], R[1], R[2]], b = [R[3], R[4], R[5]];
  const n = v => { const l = Math.hypot(...v) || 1; return v.map(x => x / l); };
  const A = n(a), d = A[0] * b[0] + A[1] * b[1] + A[2] * b[2], B = n([b[0] - d * A[0], b[1] - d * A[1], b[2] - d * A[2]]);
  const C = [A[1] * B[2] - A[2] * B[1], A[2] * B[0] - A[0] * B[2], A[0] * B[1] - A[1] * B[0]];
  return [...A, ...B, ...C];
}

side.addEventListener('click', e => {
  const act = e.target.closest('[data-act]');
  if (act) {
    const a = act.dataset.act;
    if (a === 'back') select(null);
    else if (a === 'unfocus') setFocus(st.focus);
    else if (a === 'more') { st.topicLimit += 300; renderSide(); }
    return;
  }
  const li = e.target.closest('[data-i],[data-c]'); if (!li) return;
  if (li.dataset.i) select(+li.dataset.i);
  else setFocus(+li.dataset.c);
});
side.addEventListener('keydown', e => { if (e.key === 'Enter' && e.target.matches('li')) e.target.click(); });

// ---------- header / i18n ----------
function header() {
  const l = L(), vn = visN();
  let ev = '';
  if (st.m === 'x') ev = l.evr(((META.evr[0] + META.evr[1]) * 100).toFixed(1), 2);
  if (st.m === 'sp') ev = l.evr((META.evr.reduce((a, b) => a + b, 0) * 100).toFixed(1), 3);
  $('#sub').textContent = l.sub(vn, N, CL.length) + ev;
}
function i18n() {
  const l = L();
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  document.querySelectorAll('[data-i]').forEach(e => { const v = l[e.dataset.i]; if (typeof v === 'string') e.textContent = v; });
  $('#hint').textContent = is3() ? l.hint3 : l.hint2;
  $('#q').placeholder = l.search;
  $('#lang').textContent = l.lang;
  $('#theme').textContent = l.theme[theme === 'dark' ? 1 : 0];
  document.title = `NeurIPS ${META ? META.year : 2026} ${l.title}`;
  if (!META) return;
  $('#fs').innerHTML = `<option value="-1">${l.allS}</option>` + [2, 1, 0].map(s => `<option value="${s}">${l.st[s]}</option>`).join('');
  $('#fv').innerHTML = `<option value="0">${l.allV}</option>` + META.sites.map((s, i) => `<option value="${1 << i}">${esc(siteName(s))}</option>`).join('');
  $('#fa').innerHTML = `<option value="-1">${l.allA}</option>` + META.areas.map((a, i) => `<option value="${i}">${esc(lang === 'zh' ? (AREA_ZH[a] || a) : a)}</option>`).join('');
  $('#fs').value = st.s; $('#fv').value = st.v; $('#fa').value = st.a;
  header(); renderSide(); req();
}
$('#lang').onclick = () => { lang = lang === 'en' ? 'zh' : 'en'; save('lang', lang); i18n(); };
$('#theme').onclick = () => {
  theme = theme === 'dark' ? 'light' : 'dark'; save('theme', theme);
  document.documentElement.dataset.ui = theme; if (CL.length) palette(); i18n();
};
$('#modes').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b || b.dataset.m === st.m) return;
  document.querySelectorAll('#modes button').forEach(x => x.setAttribute('aria-pressed', x === b));
  FX.set(SX); FY.set(SY);
  st.m = b.dataset.m; st.hover = -1; project();
  if (!reduce) anim = { t0: performance.now(), d: 550, X: new Float32Array(N), Y: new Float32Array(N) };
  $('#hint').textContent = is3() ? L().hint3 : L().hint2;
  header(); req();
  if (st.sel != null && is3()) setTimeout(() => faceTo(st.sel), reduce ? 0 : 560);
});
for (const [id, key] of [['#fs', 's'], ['#fv', 'v'], ['#fa', 'a']])
  $(id).addEventListener('change', e => { st[key] = +e.target.value; applyFilters(); header(); renderSide(); req(); });
let qt;
$('#q').addEventListener('input', e => {
  clearTimeout(qt);
  qt = setTimeout(() => {
    const q = e.target.value.trim(); st.q = q;
    const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
    if (!terms.length || q.length < 2) st.hits = null;
    else {
      const hay = LOWD || LOWT; st.hits = [];
      for (let i = 0; i < N; i++) if (terms.every(t => hay[i].includes(t))) st.hits.push(i);
    }
    st.sel = null; emphasis(); renderSide(); side.scrollTop = 0; req();
  }, 160);
});
$('#reset').onclick = () => {
  if (is3()) V3[st.m] = { R: rot0(), z: 1 }; else V2[st.m] = { s: 1, cx: 0, cy: 0 };
  project(); req();
};
addEventListener('keydown', e => {
  if (e.key !== 'Escape' || e.target.matches('input')) return;
  if (st.sel != null) select(null); else if (st.focus != null) setFocus(st.focus);
});

// ---------- pointer interaction ----------
const ptrs = new Map(); let drag = null, pinch = null, moved = false, hoverRaf = 0, lastMove = null;
const pos = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
cv.addEventListener('pointerdown', e => {
  cv.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, pos(e));
  if (ptrs.size === 1) { drag = { p: pos(e) }; moved = false; }
  if (ptrs.size === 2) { const [a, b] = [...ptrs.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]) }; moved = true; }
});
cv.addEventListener('pointermove', e => {
  const p = pos(e);
  if (ptrs.has(e.pointerId)) ptrs.set(e.pointerId, p);
  if (pinch && ptrs.size === 2) {
    const [a, b] = [...ptrs.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
    zoomAt((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, d / pinch.d); pinch.d = d; return;
  }
  if (drag) {
    const dx = p[0] - drag.p[0], dy = p[1] - drag.p[1];
    if (!moved && Math.hypot(dx, dy) < 4) return;
    moved = true; cv.classList.add('drag'); drag.p = p; hideTip();
    if (is3()) { const v = V3[st.m]; v.R = ortho(mul(mul(ry(dx * 0.006), rx(dy * 0.006)), v.R)); }
    else { const v = V2[st.m], k = base2() * v.s; v.cx -= dx / k; v.cy += dy / k; }
    project(); req(); return;
  }
  lastMove = p;
  if (!hoverRaf) hoverRaf = requestAnimationFrame(() => { hoverRaf = 0; hoverAt(lastMove); });
});
const end = e => {
  ptrs.delete(e.pointerId); cv.classList.remove('drag');
  if (ptrs.size < 2) pinch = null;
  if (drag && !moved && e.type === 'pointerup') {
    const p = pos(e), k = pickLabel(p[0], p[1]);
    if (k >= 0) setFocus(k);
    else { const i = pick(p[0], p[1]); if (i >= 0) select(i); }
  }
  if (ptrs.size === 0) drag = null;
};
cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
cv.addEventListener('pointerleave', () => { if (!drag) { st.hover = -1; hideTip(); req(); } });
cv.addEventListener('wheel', e => { e.preventDefault(); const p = pos(e); zoomAt(p[0], p[1], Math.exp(-e.deltaY * 0.0015)); }, { passive: false });
cv.addEventListener('dblclick', () => $('#reset').click());
function zoomAt(x, y, f) {
  if (is3()) { const v = V3[st.m]; v.z = Math.max(0.6, Math.min(6, v.z * f)); }
  else {
    const v = V2[st.m], k = base2() * v.s, wx = v.cx + (x - W / 2) / k, wy = v.cy - (y - H / 2) / k;
    v.s = Math.max(0.5, Math.min(40, v.s * f));
    const k2 = base2() * v.s; v.cx = wx - (x - W / 2) / k2; v.cy = wy + (y - H / 2) / k2;
  }
  hideTip(); project(); req();
}
const tip = $('#tip');
function hoverAt(p) {
  if (!N || anim) return;
  const k = pickLabel(p[0], p[1]);
  const i = k >= 0 ? -1 : pick(p[0], p[1]);
  cv.classList.toggle('pt', i >= 0 || k >= 0);
  if (i !== st.hover) { st.hover = i; req(); }
  if (i < 0) { hideTip(); return; }
  tip.innerHTML = `${esc(tex(PTS.t[i]))}<small>${esc(CL[PTS.c[i]][lang])}${PTS.s[i] ? ' · ' + L().st[PTS.s[i]] : ''}</small>`;
  tip.hidden = false;
  const tw = tip.offsetWidth, th = tip.offsetHeight;
  let x = p[0] + 14, y = p[1] + 14;
  if (x + tw > W - 6) x = p[0] - tw - 14;
  if (y + th > H - 6) y = p[1] - th - 14;
  tip.style.left = Math.max(6, x) + 'px'; tip.style.top = Math.max(6, y) + 'px';
}
function hideTip() { tip.hidden = true; }

function resize() {
  const r = stage.getBoundingClientRect();
  W = r.width; H = r.height; dpr = Math.min(2, devicePixelRatio || 1);
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  if (N) { project(); req(); }
}
const ro = new ResizeObserver(resize); ro.observe(stage);

// ---------- boot ----------
document.documentElement.dataset.ui = theme;
i18n();
(async () => {
  try {
    const mb = b => (b / 1048576).toFixed(1);
    META = await getJSON('data/meta.json');
    CL = META.clusters;
    PTS = await getJSON('data/points.json', b => { $('#load').textContent = L().loading(mb(b), '≈1.5'); });
    N = PTS.n;
    for (const [k, arr] of Object.entries(PTS.L)) { const a = new Float32Array(arr.length); for (let i = 0; i < arr.length; i++) a[i] = arr[i] / 1e4; XY[k] = a; }
    SX = new Float32Array(N); SY = new Float32Array(N); SZ = new Float32Array(N); FX = new Float32Array(N); FY = new Float32Array(N);
    VIS = new Uint8Array(N);
    MEM = CL.map(() => []); PTS.c.forEach((k, i) => MEM[k].push(i));
    LOWT = PTS.t.map(t => t.toLowerCase());
    palette(); applyFilters(); resize(); project();
    $('#load').remove();
    i18n();
    const m = /^#p(\d+)$/.exec(location.hash);
    if (m) { const i = PTS.id.indexOf(+m[1]); if (i >= 0) select(i); }
    getJSON('data/details.json').then(d => {
      DET = d; LOWD = d.map((x, i) => (LOWT[i] + ' ' + x[0] + ' ' + x[2]).toLowerCase());
      if (st.sel != null) renderSide();
      if (st.q) $('#q').dispatchEvent(new Event('input'));
    }).catch(() => { });
  } catch (err) {
    const el = $('#load'); if (el) el.textContent = L().fail + err.message;
  }
})();
}
