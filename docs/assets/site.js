'use strict';

const IS_ZH = (document.documentElement.lang || '').toLowerCase().startsWith('zh');

// Preserve current section hash when toggling between EN and ZH pages
document.querySelectorAll('.lang-switch, .lang-switch-link').forEach((link) => {
  link.addEventListener('click', () => {
    if (location.hash) {
      const base = link.getAttribute('href').split('#')[0];
      link.setAttribute('href', base + location.hash);
    }
  });
});

// Choreographed Scroll Reveal, Spotlight Cards & Hero Scale Count-Up
(() => {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  if (!reduced.matches) {
    document.documentElement.classList.add('js-motion');
  }

  const revealTargets = Array.from(document.querySelectorAll('[data-reveal]'));
  if (revealTargets.length) {
    const show = (el) => el.classList.add('is-visible');
    revealTargets.forEach((el) => {
      if (el.getBoundingClientRect().top < innerHeight * 1.12) show(el);
    });
    if ('IntersectionObserver' in window && !reduced.matches) {
      const obs = new IntersectionObserver(
        (entries) => {
          for (const e of entries) {
            if (e.isIntersecting) {
              show(e.target);
              obs.unobserve(e.target);
            }
          }
        },
        { threshold: 0.08, rootMargin: '0px 0px -40px 0px' }
      );
      revealTargets.forEach((el) => {
        if (!el.classList.contains('is-visible')) obs.observe(el);
      });
    } else {
      revealTargets.forEach(show);
    }
  }

  // Interactive Pointer Spotlight on Feature Cards
  if (!reduced.matches) {
    document.querySelectorAll('.spotlight-card').forEach((card) => {
      card.addEventListener('pointermove', (e) => {
        const r = card.getBoundingClientRect();
        card.style.setProperty('--mx', `${e.clientX - r.left}px`);
        card.style.setProperty('--my', `${e.clientY - r.top}px`);
      });
    });
  }

  // Subtle Count-Up on Hero Scale Numbers
  if (!reduced.matches) {
    document.querySelectorAll('[data-count]').forEach((el) => {
      const target = Number(el.dataset.count);
      if (!target) return;
      const start = performance.now();
      const dur = 820;
      const step = (now) => {
        const t = Math.min(1, (now - start) / dur);
        const eased = 1 - Math.pow(1 - t, 3);
        el.textContent = String(Math.round(target * eased));
        if (t < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
  }
})();

// Leaderboard 2.0 (Chart + Full Table 2 Matrix + Pure JTS Overlay)
(() => {
  const dataset = JSON.parse(document.getElementById('leaderboard-data').textContent);
  const chart = document.getElementById('rank-chart');
  const rows = document.getElementById('chart-rows');
  const matrixBody = document.getElementById('matrix-tbody');
  const chartPane = document.getElementById('chart-view-pane');
  const tablePane = document.getElementById('table-view-pane');
  const pureBtn = document.getElementById('pure-jts-toggle');
  const pureLegend = document.getElementById('pure-legend-item');
  const metricSelect = document.getElementById('chart-metric');

  const state = {
    view: 'chart',
    track: 'tool_free',
    metric: 0,
    pureMode: false,
    family: 'all',
    query: '',
    tableSort: 'tf_0',
    tableAsc: false
  };

  const metricNames = IS_ZH
    ? ['联合任务成功率 (JTS)', '归属 (Attribution)', '线索 (Threading)', '协调 (Coordination)', 'ATC 均值']
    : ['Joint Task Success', 'Attribution', 'Threading', 'Coordination', 'ATC Mean'];
  const shortMetrics = ['JTS', 'A', 'T', 'C', 'ATC'];
  let visible = false;

  const esc = (s) =>
    String(s).replace(/[&<>"']/g, (c) => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;'
    }[c]));

  function getChartScore(m) {
    if (state.pureMode && state.track === 'tool_augmented' && state.metric === 0) {
      return typeof m.pure_jts === 'number' ? m.pure_jts : null;
    }
    return m[state.track] ? m[state.track][state.metric] : null;
  }

  function filteredChartModels() {
    return dataset.models
      .filter((m) => {
        const val = getChartScore(m);
        if (val === null || val === undefined) return false;
        if (state.family !== 'all' && m.family !== state.family) return false;
        if (state.query && !m.name.toLowerCase().includes(state.query)) return false;
        return true;
      })
      .sort((a, b) => {
        const diff = getChartScore(b) - getChartScore(a);
        if (diff !== 0) return diff;
        const atcA = a[state.track] ? a[state.track][4] ?? 0 : 0;
        const atcB = b[state.track] ? b[state.track][4] ?? 0 : 0;
        return atcB - atcA;
      });
  }

  const detailBar = document.getElementById('chart-hover-detail');

  function shortLabel(name) {
    if (name === 'Sage-Interaction (DeepSeek-V4.1-Flash)') return 'Sage-Interaction (DS-4.1)';
    return name;
  }

  function renderDetailBar(m, rankIdx, isPure) {
    if (!detailBar) return;
    if (!m) {
      detailBar.innerHTML = '';
      return;
    }
    const rawArr = m[state.track];
    const score = getChartScore(m);
    const famLabel = IS_ZH
      ? (m.family === 'proprietary' ? '闭源' : '开源')
      : (m.family === 'proprietary' ? 'Proprietary' : 'Open');
    const pureHtml = (state.track === 'tool_augmented' && typeof m.pure_jts === 'number')
      ? `<span class="atc-pill ${isPure ? 'active-metric' : ''}">Pure JTS <b>${m.pure_jts.toFixed(1)}%</b></span>`
      : '';
    const unauthHtml = (state.track === 'tool_augmented' && typeof m.unauth_episode_pct === 'number')
      ? `<span class="atc-pill">${IS_ZH ? '越权' : 'Unauth'} <b>${m.unauth_episode_pct.toFixed(1)}%</b></span>`
      : '';
    const atcHtml = rawArr
      ? `<span class="atc-pill ${state.metric === 0 && !isPure ? 'active-metric' : ''}">JTS <b>${rawArr[0].toFixed(1)}%</b></span>
         ${pureHtml}
         <span class="atc-pill ${state.metric === 1 ? 'active-metric' : ''}">A <b>${rawArr[1].toFixed(1)}</b></span>
         <span class="atc-pill ${state.metric === 2 ? 'active-metric' : ''}">T <b>${rawArr[2].toFixed(1)}</b></span>
         <span class="atc-pill ${state.metric === 3 ? 'active-metric' : ''}">C <b>${rawArr[3].toFixed(1)}</b></span>
         <span class="atc-pill ${state.metric === 4 ? 'active-metric' : ''}">ATC <b>${rawArr[4].toFixed(1)}</b></span>
         ${unauthHtml}`
      : `<span class="atc-pill active-metric">${shortMetrics[state.metric]} <b>${score.toFixed(1)}%</b></span>`;

    detailBar.innerHTML = `<div class="vchart-detail-left">
        <span class="rank-num">#${String(rankIdx + 1).padStart(2, '0')}</span>
        <strong class="vchart-detail-name">${esc(m.name)}</strong>
        <span class="fam-tag ${m.family}">${famLabel}</span>
      </div>
      <div class="vchart-detail-pills">${atcHtml}</div>`;
  }

  function renderChart() {
    chart.classList.remove('is-expanded');
    const models = filteredChartModels();
    const isPure = state.pureMode && state.track === 'tool_augmented' && state.metric === 0;
    pureLegend.hidden = !isPure;

    if (!models.length) {
      rows.innerHTML = `<p class="chart-empty">${IS_ZH ? '没有符合当前筛选条件的评测系统。' : 'No evaluated systems match your current filter.'}</p>`;
      rows.classList.remove('is-compact');
      renderDetailBar(null, 0, isPure);
    } else {
      rows.classList.toggle('is-compact', models.length <= 14);
      rows.innerHTML = models
        .map((m, i) => {
          const score = getChartScore(m);
          const rawArr = m[state.track];
          const stdJts = rawArr ? rawArr[0] : score;
          const delta = isPure ? (score - stdJts).toFixed(1) : null;
          const labelPos = isPure ? Math.max(score, stdJts) : score;
          const delay = Math.min(i * 18, 280);
          const tip = rawArr
            ? `${m.name} — JTS ${rawArr[0].toFixed(1)}% | A ${rawArr[1].toFixed(1)} / T ${rawArr[2].toFixed(1)} / C ${rawArr[3].toFixed(1)} (ATC ${rawArr[4].toFixed(1)})${typeof m.pure_jts === 'number' && state.track === 'tool_augmented' ? ` | Pure JTS ${m.pure_jts.toFixed(1)}%` : ''}`
            : `${m.name}: ${score.toFixed(1)}%`;

          return `<div class="chart-col${i === 0 ? ' is-active' : ''}" role="listitem" tabindex="0" data-col-idx="${i}" title="${esc(tip)}" aria-label="${IS_ZH ? `第 ${i + 1} 名，${esc(m.name)}：${score.toFixed(1)}%` : `Rank ${i + 1}, ${esc(m.name)}: ${score.toFixed(1)} percent`}">
            <div class="vbar-plot" style="--score:${score}%;--ghost-score:${stdJts}%;--label-pos:${labelPos}%;--delay:${delay}ms">
              ${isPure ? `<span class="vbar-ghost" title="${IS_ZH ? '标准 JTS' : 'Standard JTS'}: ${stdJts.toFixed(1)}%"></span>` : ''}
              <span class="vbar-fill ${m.family} ${isPure ? 'pure-mode' : ''}"></span>
              <span class="vbar-value">${isPure ? `<em class="vbar-delta">${delta}</em>` : ''}<b>${score.toFixed(1)}</b></span>
            </div>
            <div class="vcol-axis">
              <span class="vcol-rank">${String(i + 1).padStart(2, '0')}<i class="fam-dot ${m.family}" aria-hidden="true"></i></span>
              <span class="vcol-label">${esc(shortLabel(m.name))}</span>
            </div>
          </div>`;
        })
        .join('');

      renderDetailBar(models[0], 0, isPure);
      rows.querySelectorAll('.chart-col').forEach((colEl) => {
        const idx = Number(colEl.dataset.colIdx);
        const activateCol = () => {
          rows.querySelectorAll('.chart-col.is-active').forEach((el) => el.classList.remove('is-active'));
          colEl.classList.add('is-active');
          renderDetailBar(models[idx], idx, isPure);
        };
        colEl.addEventListener('mouseenter', activateCol);
        colEl.addEventListener('focus', activateCol);
        colEl.addEventListener('click', activateCol);
      });
    }

    document.getElementById('result-count').textContent = IS_ZH
      ? `共 ${models.length} 个评测系统 · 横轴模型 / 纵轴分数 (%)`
      : `${models.length} evaluated ${models.length === 1 ? 'system' : 'systems'} · X-axis models / Y-axis score (%)`;
    document.getElementById('chart-caption').textContent = isPure
      ? (IS_ZH ? 'Pure JTS（0 次越权调用）对比标准 JTS（%）' : 'Pure JTS (n = 0 unauthorized calls) vs. Standard JTS (%)')
      : (IS_ZH
        ? `${metricNames[state.metric]}（%）· ${state.track === 'tool_free' ? 'Tool-Free 无工具赛道（392 用例）' : 'Tool-Augmented 工具增强赛道（408 用例）'}`
        : `${metricNames[state.metric]} (%) · ${state.track === 'tool_free' ? 'Tool-Free (392 cases)' : 'Tool-Augmented (408 cases)'}`);

    if (visible) {
      requestAnimationFrame(() => requestAnimationFrame(() => chart.classList.add('is-expanded')));
    }
  }

  function getTableSortVal(m, key) {
    if (key === 'pure') return typeof m.pure_jts === 'number' ? m.pure_jts : null;
    const [prefix, idxStr] = key.split('_');
    const idx = Number(idxStr);
    const arr = prefix === 'tf' ? m.tool_free : m.tool_augmented;
    return arr ? arr[idx] : null;
  }

  function renderTable() {
    const models = dataset.models.filter((m) => {
      if (state.family !== 'all' && m.family !== state.family) return false;
      if (state.query && !m.name.toLowerCase().includes(state.query)) return false;
      return true;
    });

    if (!models.length) {
      matrixBody.innerHTML = `<tr><td colspan="12" class="chart-empty">${IS_ZH ? '没有符合当前筛选条件的评测系统。' : 'No evaluated systems match your current filter.'}</td></tr>`;
      document.getElementById('result-count').textContent = IS_ZH ? '0 个评测系统' : '0 evaluated systems';
      return;
    }

    const best = {
      prop_tf0: Math.max(...dataset.models.filter((m) => m.family === 'proprietary' && m.tool_free).map((m) => m.tool_free[0])),
      open_tf0: Math.max(...dataset.models.filter((m) => m.family === 'open' && m.tool_free).map((m) => m.tool_free[0])),
      prop_ta0: Math.max(...dataset.models.filter((m) => m.family === 'proprietary' && m.tool_augmented).map((m) => m.tool_augmented[0])),
      open_ta0: Math.max(...dataset.models.filter((m) => m.family === 'open' && m.tool_augmented).map((m) => m.tool_augmented[0])),
      pure: Math.max(...dataset.models.filter((m) => typeof m.pure_jts === 'number').map((m) => m.pure_jts))
    };

    const sorter = (a, b) => {
      const va = getTableSortVal(a, state.tableSort);
      const vb = getTableSortVal(b, state.tableSort);
      if (va === null && vb === null) return 0;
      if (va === null) return 1;
      if (vb === null) return -1;
      if (va !== vb) return state.tableAsc ? va - vb : vb - va;
      const trackKey = state.tableSort.startsWith('ta_') ? 'tool_augmented' : 'tool_free';
      const atcA = a[trackKey] ? a[trackKey][4] ?? 0 : 0;
      const atcB = b[trackKey] ? b[trackKey][4] ?? 0 : 0;
      return atcB - atcA;
    };

    const propTitle = IS_ZH ? '闭源语音智能体' : 'Proprietary Voice Agents';
    const openTitle = IS_ZH ? '开源语音模型' : 'Open-Weight Speech Models';
    const groups = state.family === 'all'
      ? [
          { title: propTitle, items: models.filter((m) => m.family === 'proprietary').sort(sorter) },
          { title: openTitle, items: models.filter((m) => m.family === 'open').sort(sorter) }
        ]
      : [{ title: state.family === 'proprietary' ? propTitle : openTitle, items: models.sort(sorter) }];

    const fmtCell = (val, cls = '', isBest = false) => {
      if (val === null || val === undefined) return `<td class="${cls} missing">—</td>`;
      return `<td class="${cls}${isBest ? ' best' : ''}">${val.toFixed(1)}</td>`;
    };

    matrixBody.innerHTML = groups
      .filter((g) => g.items.length)
      .map((g) => {
        const headerRow = `<tr class="family-row"><th colspan="12">${esc(g.title)}</th></tr>`;
        const dataRows = g.items
          .map((m) => {
            const tf = m.tool_free || [null, null, null, null, null];
            const ta = m.tool_augmented || [null, null, null, null, null];
            const tfBest = m.family === 'proprietary' ? tf[0] === best.prop_tf0 : tf[0] === best.open_tf0;
            const taBest = ta[0] !== null && (m.family === 'proprietary' ? ta[0] === best.prop_ta0 : ta[0] === best.open_ta0);
            return `<tr class="data-row">
              <th scope="row" class="model-cell">${esc(m.name)}</th>
              ${fmtCell(tf[0], 'jts-cell', tfBest)}
              ${fmtCell(tf[1])}
              ${fmtCell(tf[2])}
              ${fmtCell(tf[3])}
              ${fmtCell(tf[4], 'atc-mean-cell')}
              ${fmtCell(ta[0], 'jts-cell track-separator', taBest)}
              ${fmtCell(m.pure_jts ?? null, 'pure-cell', m.pure_jts === best.pure)}
              ${fmtCell(ta[1])}
              ${fmtCell(ta[2])}
              ${fmtCell(ta[3])}
              ${fmtCell(ta[4], 'atc-mean-cell')}
            </tr>`;
          })
          .join('');
        return headerRow + dataRows;
      })
      .join('');

    document.getElementById('result-count').textContent = IS_ZH
      ? `完整评测矩阵（${models.length} 个系统）· “—” 表示该赛道未评测`
      : `${models.length} systems in full matrix · "—" indicates unevaluated track`;
  }

  function syncControls() {
    document.querySelectorAll('[data-chart-track]').forEach((b) => {
      b.setAttribute('aria-pressed', String(b.dataset.chartTrack === state.track));
    });
    document.querySelectorAll('[data-board-view]').forEach((b) => {
      b.setAttribute('aria-pressed', String(b.dataset.boardView === state.view));
    });
    const pureActive = state.pureMode && state.track === 'tool_augmented' && state.metric === 0;
    pureBtn.setAttribute('aria-pressed', String(pureActive));
    metricSelect.value = String(state.metric);
    chartPane.hidden = state.view !== 'chart';
    tablePane.hidden = state.view !== 'table';
    document.getElementById('metric-selector-wrap').style.display = state.view === 'chart' ? '' : 'none';
  }

  function renderAll() {
    syncControls();
    if (state.view === 'chart') renderChart();
    else renderTable();
  }

  document.querySelectorAll('[data-chart-track]').forEach((b) => {
    b.addEventListener('click', () => {
      state.track = b.dataset.chartTrack;
      if (state.track === 'tool_free') state.pureMode = false;
      state.view = 'chart';
      renderAll();
    });
  });

  document.querySelectorAll('[data-board-view]').forEach((b) => {
    b.addEventListener('click', () => {
      state.view = b.dataset.boardView;
      renderAll();
    });
  });

  pureBtn.addEventListener('click', () => {
    const next = !(state.pureMode && state.track === 'tool_augmented' && state.metric === 0 && state.view === 'chart');
    state.pureMode = next;
    if (next) {
      state.view = 'chart';
      state.track = 'tool_augmented';
      state.metric = 0;
    }
    renderAll();
  });

  metricSelect.addEventListener('change', (e) => {
    state.metric = Number(e.target.value);
    if (state.metric !== 0) state.pureMode = false;
    renderAll();
  });

  document.getElementById('chart-family').addEventListener('change', (e) => {
    state.family = e.target.value;
    renderAll();
  });

  document.getElementById('chart-search').addEventListener('input', (e) => {
    state.query = e.target.value.trim().toLowerCase();
    renderAll();
  });

  document.querySelectorAll('.metric-sort').forEach((btn) => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.sort;
      if (state.tableSort === key) {
        state.tableAsc = !state.tableAsc;
      } else {
        state.tableSort = key;
        state.tableAsc = false;
      }
      document.querySelectorAll('.metric-sort').forEach((b) => {
        const active = b === btn;
        b.classList.toggle('active', active);
        b.querySelector('.sort-mark').textContent = active ? (state.tableAsc ? '↑' : '↓') : '↕';
      });
      renderTable();
    });
  });

  document.getElementById('download').addEventListener('click', () => {
    const columns = ['System', 'Family', 'TF_JTS', 'TF_A', 'TF_T', 'TF_C', 'TF_ATC', 'TA_JTS', 'TA_Pure_JTS', 'TA_A', 'TA_T', 'TA_C', 'TA_ATC', 'TA_Unauth_Episode_Pct'];
    const data = [
      columns,
      ...dataset.models.map((m) => [
        m.name,
        m.family,
        ...(m.tool_free ?? ['', '', '', '', '']),
        ...(m.tool_augmented ? [m.tool_augmented[0], m.pure_jts ?? '', m.tool_augmented[1], m.tool_augmented[2], m.tool_augmented[3], m.tool_augmented[4], m.unauth_episode_pct ?? ''] : ['', '', '', '', '', '', ''])
      ])
    ];
    const csv = data.map((r) => r.map((v) => '"' + String(v).replaceAll('"', '""') + '"').join(',')).join('\r\n');
    const a = document.createElement('a');
    const url = URL.createObjectURL(new Blob(['\uFEFF' + csv], { type: 'text/csv;charset=utf-8' }));
    a.href = url;
    a.download = 'mu-bench-scores.csv';
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  renderAll();

  if ('IntersectionObserver' in window) {
    new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          if (e.isIntersecting) {
            visible = true;
            chart.classList.add('is-expanded');
          }
        }
      },
      { threshold: 0.08 }
    ).observe(chart);
  } else {
    visible = true;
    chart.classList.add('is-expanded');
  }
})();

// Leaderboard Cross-Track Frontier Scatter Plot (Tool-Free vs. Tool-Augmented Task Success)
(() => {
  const svg = document.getElementById('task-success-scatter-svg');
  const inspector = document.getElementById('scatter-inspector');
  const dataEl = document.getElementById('leaderboard-data');
  if (!svg || !inspector || !dataEl) return;

  const dataset = JSON.parse(dataEl.textContent);
  const models = dataset.models || [];
  const NS = 'http://www.w3.org/2000/svg';

  const PAD_L = 68;
  const PAD_R = 28;
  const PAD_T = 26;
  const PAD_B = 64;
  const W = 680 - PAD_L - PAD_R; // 584
  const H = 560 - PAD_T - PAD_B; // 470
  const MAX_V = 80;

  const px = (v) => PAD_L + (v / MAX_V) * W;
  const py = (v) => PAD_T + H - (v / MAX_V) * H;

  const esc = (s) =>
    String(s).replace(/[&<>"']/g, (c) => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;'
    }[c]));

  const shortScatterName = (name) => name;

  // Hand-tuned non-overlapping label placements (in SVG coordinates) for all 12 flagship dual-evaluated models
  const LABEL_LAYOUT = {
    'Grok Voice 3.0': { lx: 588, ly: 45, anchor: 'end', leader: true },
    'Gemini 3.8 Live': { lx: 512, ly: 85, anchor: 'end', leader: false },
    'GPT-Realtime-2': { lx: 556, ly: 118, anchor: 'end', leader: true },
    'MOSS-Live-1.1': { lx: 580, ly: 162, anchor: 'middle', leader: true },
    'SOV-Omni-1-Mini': { lx: 314, ly: 186, anchor: 'end', leader: false },
    'Seeduplex 3.0': { lx: 597, ly: 211, anchor: 'end', leader: false },
    'Qwen-Audio-3.1-Live': { lx: 448, ly: 260, anchor: 'start', leader: false },
    'Qwen3-Omni-30B-A3B': { lx: 221, ly: 353, anchor: 'start', leader: false },
    'Fun-Audio-Chat-8B': { lx: 298, ly: 416, anchor: 'start', leader: false },
    'LFM3-Omni-2B': { lx: 255, ly: 451, anchor: 'start', leader: true },
    'Step-Audio-2-mini': { lx: 74, ly: 431, anchor: 'start', leader: true },
    'Sage-Interaction': { lx: 356, ly: 482, anchor: 'start', leader: false }
  };

  const makeEl = (tag, attrs = {}, text = null) => {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    if (text !== null) el.textContent = text;
    return el;
  };

  // 1. Background plot wash & grid
  const defs = makeEl('defs');
  const bgGrad = makeEl('linearGradient', { id: 'sc-bg-grad', x1: '0', y1: '0', x2: '0', y2: '1' });
  bgGrad.append(
    makeEl('stop', { offset: '0%', 'stop-color': '#ffffff' }),
    makeEl('stop', { offset: '100%', 'stop-color': '#f8fbff' })
  );
  defs.append(bgGrad);
  svg.append(defs);

  svg.append(makeEl('rect', {
    x: PAD_L, y: PAD_T, width: W, height: H, rx: 8,
    fill: 'url(#sc-bg-grad)', stroke: '#e2e8f4', 'stroke-width': 1
  }));

  // Gridlines & axis tick labels (0% .. 80%)
  const gridG = makeEl('g', { class: 'sc-grid' });
  const xTickEls = [];
  const yTickEls = [];
  for (let v = 0; v <= MAX_V; v += 10) {
    const gx = px(v);
    const gy = py(v);
    const isZero = v === 0;
    gridG.append(makeEl('line', {
      x1: PAD_L, y1: gy, x2: PAD_L + W, y2: gy,
      stroke: isZero ? '#cbd5e6' : '#edf2f9',
      'stroke-width': isZero ? 1.3 : 1
    }));
    gridG.append(makeEl('line', {
      x1: gx, y1: PAD_T, x2: gx, y2: PAD_T + H,
      stroke: isZero ? '#cbd5e6' : '#edf2f9',
      'stroke-width': isZero ? 1.3 : 1
    }));
    const yt = makeEl('text', {
      x: PAD_L - 10, y: gy + 4, 'text-anchor': 'end', class: 'sc-tick'
    }, `${v}%`);
    const xt = makeEl('text', {
      x: gx, y: PAD_T + H + 20, 'text-anchor': 'middle', class: 'sc-tick'
    }, `${v}%`);
    gridG.append(yt, xt);
    yTickEls.push({ el: yt, pos: gy });
    xTickEls.push({ el: xt, pos: gx });
  }
  svg.append(gridG);

  // Diagonal y = x reference line
  svg.append(makeEl('line', {
    x1: px(0), y1: py(0), x2: px(MAX_V), y2: py(MAX_V),
    class: 'sc-diagonal'
  }));

  // Subtle neutral region cues relative to y = x diagonal (slate styling, distinct from open/closed series colors)
  svg.append(makeEl('text', {
    x: PAD_L + 14, y: PAD_T + 22, class: 'sc-zone-cue sc-zone-up'
  }, IS_ZH ? '↑ 工具增强高于无工具 (TA > TF)' : '↑ Tool-Augmented > Tool-Free'));
  svg.append(makeEl('text', {
    x: PAD_L + W - 14, y: PAD_T + H - 38, 'text-anchor': 'end', class: 'sc-zone-cue sc-zone-down'
  }, IS_ZH ? '↓ 工具增强低于无工具 (TA < TF)' : '↓ Tool-Augmented < Tool-Free'));
  svg.append(makeEl('text', {
    x: px(77.4), y: py(79.1), 'text-anchor': 'end',
    transform: `rotate(-38.8 ${px(77.4).toFixed(1)} ${py(79.1).toFixed(1)})`,
    class: 'sc-diag-label'
  }, 'y = x'));

  // Axis Titles
  svg.append(makeEl('text', {
    x: PAD_L + W / 2, y: 544, 'text-anchor': 'middle', class: 'sc-axis-title'
  }, IS_ZH ? 'Tool-Free 无工具联合任务成功率 (%)' : 'Tool-Free Task Success (JTS %)'));
  svg.append(makeEl('text', {
    x: 18, y: PAD_T + H / 2, 'text-anchor': 'middle',
    transform: `rotate(-90 18 ${(PAD_T + H / 2).toFixed(1)})`,
    class: 'sc-axis-title'
  }, IS_ZH ? 'Tool-Augmented 工具增强联合任务成功率 (%)' : 'Tool-Augmented Task Success (JTS %)'));

  // Dynamic crosshair overlay layer (updated on hover/selection)
  const guideG = makeEl('g', { class: 'sc-guides', opacity: '0' });
  const guideV = makeEl('line', { class: 'sc-guide-line' });
  const guideH = makeEl('line', { class: 'sc-guide-line' });
  const badgeXBg = makeEl('rect', { class: 'sc-axis-badge-bg', rx: 4, height: 18 });
  const badgeXTx = makeEl('text', { class: 'sc-axis-badge-tx', 'text-anchor': 'middle' });
  const badgeYBg = makeEl('rect', { class: 'sc-axis-badge-bg', rx: 4, height: 18 });
  const badgeYTx = makeEl('text', { class: 'sc-axis-badge-tx', 'text-anchor': 'middle' });
  guideG.append(guideV, guideH, badgeXBg, badgeXTx, badgeYBg, badgeYTx);
  svg.append(guideG);

  // Separate tool-free-only and flagship dual-evaluated models (omit scatter_hide variants)
  const tfOnly = models.filter((m) => m.tool_free && !m.tool_augmented);
  const dual = models.filter((m) => m.tool_free && m.tool_augmented && !m.scatter_hide);

  // Layer 1: Tool-free only hollow circles along y = 0%
  const tfOnlyG = makeEl('g', { class: 'sc-points-tfonly' });
  // Group co-located TF-only points so inspector can list all models sharing an exact TF score
  const tfByScore = new Map();
  for (const m of tfOnly) {
    const key = m.tool_free[0].toFixed(1);
    if (!tfByScore.has(key)) tfByScore.set(key, []);
    tfByScore.get(key).push(m);
  }

  const pointEls = new Map();

  for (const [scoreKey, group] of tfByScore.entries()) {
    const primary = group[0];
    const cx = px(primary.tool_free[0]);
    const cy = py(0);
    const g = makeEl('g', {
      class: 'sc-point sc-point-tfonly',
      tabindex: '0',
      role: 'button',
      'data-model': primary.name,
      'aria-label': group.length > 1
        ? `${group.map((x) => x.name).join(', ')}: Tool-Free ${scoreKey}%`
        : `${primary.name}: Tool-Free ${scoreKey}%`
    });
    g.append(makeEl('circle', { cx, cy, r: 10, fill: 'transparent' }));
    g.append(makeEl('circle', { cx, cy, r: 8.5, class: 'sc-halo sc-halo-open' }));
    g.append(makeEl('circle', { cx, cy, r: 4.8, class: 'sc-dot-tfonly' }));
    tfOnlyG.append(g);
    pointEls.set(primary.name, { el: g, model: primary, colocated: group, cx, cy });
  }
  svg.append(tfOnlyG);

  // Layer 2: Leader lines for dual-evaluated models
  const leadersG = makeEl('g', { class: 'sc-leaders' });
  // Layer 3: Dual-evaluated markers (open circles + closed diamonds)
  const dualG = makeEl('g', { class: 'sc-points-dual' });
  // Layer 4: Crisp pill labels
  const labelsG = makeEl('g', { class: 'sc-labels' });

  // Append layers before measuring exact SVG text widths
  svg.append(leadersG, dualG, labelsG);

  let logoClipSeq = 0;
  for (const m of dual) {
    const cx = px(m.tool_free[0]);
    const cy = py(m.tool_augmented[0]);
    const isProp = m.family === 'proprietary';
    const layout = LABEL_LAYOUT[m.name] || { lx: cx + 14, ly: cy, anchor: 'start', leader: false };
    const dispName = shortScatterName(m.name);

    // Marker group
    const g = makeEl('g', {
      class: `sc-point ${isProp ? 'sc-point-prop' : 'sc-point-open'}`,
      tabindex: '0',
      role: 'button',
      'data-model': m.name,
      'aria-label': `${m.name}: Tool-Free ${m.tool_free[0].toFixed(1)}%, Tool-Augmented ${m.tool_augmented[0].toFixed(1)}%`
    });
    g.append(makeEl('circle', { cx, cy, r: 14, fill: 'transparent' }));
    if (isProp) {
      g.append(makeEl('rect', {
        x: cx - 9, y: cy - 9, width: 18, height: 18, rx: 3,
        transform: `rotate(45 ${cx.toFixed(1)} ${cy.toFixed(1)})`,
        class: 'sc-halo sc-halo-prop'
      }));
      g.append(makeEl('rect', {
        x: cx - 5.8, y: cy - 5.8, width: 11.6, height: 11.6, rx: 1.8,
        transform: `rotate(45 ${cx.toFixed(1)} ${cy.toFixed(1)})`,
        class: 'sc-dot-prop'
      }));
    } else {
      g.append(makeEl('circle', { cx, cy, r: 11.5, class: 'sc-halo sc-halo-open' }));
      g.append(makeEl('circle', { cx, cy, r: 6.4, class: 'sc-dot-open' }));
    }
    dualG.append(g);

    const hasLogo = Boolean(m.logo);
    const pillH = hasLogo ? 26 : 22;
    const lg = makeEl('g', {
      class: `sc-label-pill ${isProp ? 'is-prop' : 'is-open'}`,
      'data-model': m.name
    });
    const bgRect = makeEl('rect', { x: 0, y: 0, width: 80, height: pillH, rx: 7, class: 'sc-pill-bg' });
    const textEl = makeEl('text', { x: 0, y: layout.ly + 3.8, 'text-anchor': 'start', class: 'sc-pill-text' }, dispName);
    lg.append(bgRect);

    let logoBox = null;
    let logoImg = null;
    let clipRect = null;
    let glyphEl = null;
    if (hasLogo) {
      const clipId = `sc-logo-clip-${++logoClipSeq}`;
      const cp = makeEl('clipPath', { id: clipId });
      clipRect = makeEl('rect', { x: 0, y: 0, width: 16, height: 16, rx: 3.5 });
      cp.append(clipRect);
      defs.append(cp);
      logoBox = makeEl('rect', { x: 0, y: 0, width: 16, height: 16, rx: 3.5, class: 'sc-pill-logo-bg' });
      logoImg = makeEl('image', {
        href: m.logo,
        x: 0, y: 0, width: 16, height: 16,
        preserveAspectRatio: 'xMidYMid slice',
        'clip-path': `url(#${clipId})`,
        class: 'sc-pill-logo'
      });
      lg.append(logoBox, logoImg);
    } else {
      glyphEl = isProp
        ? makeEl('rect', { x: 0, y: 0, width: 6, height: 6, rx: 1, class: 'sc-pill-glyph-prop' })
        : makeEl('circle', { cx: 0, cy: 0, r: 3.1, class: 'sc-pill-glyph-open' });
      lg.append(glyphEl);
    }
    lg.append(textEl);
    labelsG.append(lg);

    // Measure exact rendered text width in SVG user units
    let measuredW = dispName.length * 6.8;
    try {
      const len = textEl.getComputedTextLength();
      if (Number.isFinite(len) && len > 0) measuredW = len;
    } catch (_) {}
    const leftPad = hasLogo ? 27 : 17; // 5px pad + 16px logo + 6px gap
    const pillW = Math.ceil(measuredW) + leftPad + 10; // + 10px right padding

    let pillX = layout.lx;
    if (layout.anchor === 'end') pillX = layout.lx - pillW;
    else if (layout.anchor === 'middle') pillX = layout.lx - pillW / 2;
    pillX = Math.max(PAD_L + 4, Math.min(PAD_L + W - 4 - pillW, pillX));
    const pillY = layout.ly - pillH / 2;

    bgRect.setAttribute('x', pillX.toFixed(1));
    bgRect.setAttribute('y', pillY.toFixed(1));
    bgRect.setAttribute('width', String(pillW));
    if (hasLogo) {
      const ix = (pillX + 5).toFixed(1);
      const iy = (pillY + (pillH - 16) / 2).toFixed(1);
      clipRect.setAttribute('x', ix);
      clipRect.setAttribute('y', iy);
      logoBox.setAttribute('x', ix);
      logoBox.setAttribute('y', iy);
      logoImg.setAttribute('x', ix);
      logoImg.setAttribute('y', iy);
    } else {
      const gx = pillX + 9.5;
      const gy = layout.ly;
      if (isProp) {
        glyphEl.setAttribute('x', (gx - 3).toFixed(1));
        glyphEl.setAttribute('y', (gy - 3).toFixed(1));
        glyphEl.setAttribute('transform', `rotate(45 ${gx.toFixed(1)} ${gy.toFixed(1)})`);
      } else {
        glyphEl.setAttribute('cx', gx.toFixed(1));
        glyphEl.setAttribute('cy', gy.toFixed(1));
      }
    }
    textEl.setAttribute('x', (pillX + leftPad).toFixed(1));

    if (layout.leader) {
      const targetX = Math.max(pillX + 10, Math.min(pillX + pillW - 10, cx));
      const targetY = cy < pillY ? pillY : (cy > pillY + pillH ? pillY + pillH : layout.ly);
      leadersG.append(makeEl('line', {
        x1: cx, y1: cy, x2: targetX, y2: targetY,
        class: `sc-leader ${isProp ? 'sc-leader-prop' : 'sc-leader-open'}`,
        'data-for': m.name
      }));
    }

    pointEls.set(m.name, { el: g, labelEl: lg, model: m, colocated: [m], cx, cy });
  }

  function renderInspector(entry) {
    const m = entry.model;
    const isProp = m.family === 'proprietary';
    const hasTa = Boolean(m.tool_augmented);
    const tf = m.tool_free;
    const ta = m.tool_augmented;
    const delta = hasTa ? ta[0] - tf[0] : null;
    const deltaStr = delta === null ? '—' : `${delta >= 0 ? '+' : ''}${delta.toFixed(1)} pp`;
    const deltaCls = delta === null ? '' : (delta >= 0 ? 'is-pos' : 'is-neg');
    const famLabel = IS_ZH
      ? (isProp ? '闭源系统' : '开源模型')
      : (isProp ? 'Closed-source' : 'Open-weight');
    const trackBadge = hasTa
      ? (IS_ZH ? '双赛道评测' : 'TF + TA evaluated')
      : (IS_ZH ? '仅无工具赛道' : 'Tool-free only');

    const colocatedHtml = entry.colocated.length > 1
      ? `<div class="sc-colocated">
          <span>${IS_ZH ? `同分位模型（TF ${tf[0].toFixed(1)}%）` : `Co-located at TF ${tf[0].toFixed(1)}%`}</span>
          <div class="sc-colocated-list">
            ${entry.colocated.map((cm) => `<button type="button" class="sc-colo-chip${cm.name === m.name ? ' is-current' : ''}" data-colo="${esc(cm.name)}">${esc(cm.name)} <b>ATC ${cm.tool_free[4].toFixed(1)}</b></button>`).join('')}
          </div>
        </div>`
      : '';

    const atcRow = (label, arr) => {
      if (!arr) return '';
      return `<div class="sc-atc-block">
        <div class="sc-atc-head"><span>${label}</span><b>ATC ${arr[4].toFixed(1)}%</b></div>
        <div class="sc-atc-bars">
          <div><span>A</span><i><b style="width:${arr[1]}%;background:var(--blue)"></b></i><em>${arr[1].toFixed(1)}</em></div>
          <div><span>T</span><i><b style="width:${arr[2]}%;background:#c78b2c"></b></i><em>${arr[2].toFixed(1)}</em></div>
          <div><span>C</span><i><b style="width:${arr[3]}%;background:var(--rose-ink)"></b></i><em>${arr[3].toFixed(1)}</em></div>
        </div>
      </div>`;
    };

    const orgRowHtml = m.logo || m.org
      ? `<div class="sc-insp-org">
          ${m.logo ? `<img src="${esc(m.logo)}" alt="${esc(m.org || '')}" width="18" height="18" class="sc-insp-logo">` : ''}
          ${m.org ? `<span>${esc(m.org)}</span>` : ''}
        </div>`
      : '';

    inspector.innerHTML = `
      <div class="sc-insp-top">
        <span class="sc-insp-kicker">${IS_ZH ? '当前选中系统' : 'Selected System'}</span>
        <span class="sc-insp-track">${trackBadge}</span>
      </div>
      <div class="sc-insp-title">
        <div>
          <h4>${esc(m.name)}</h4>
          ${orgRowHtml}
        </div>
        <span class="fam-tag ${m.family}">${famLabel}</span>
      </div>
      <div class="sc-kpi-grid">
        <div class="sc-kpi">
          <span>${IS_ZH ? '无工具 JTS' : 'Tool-Free JTS'}</span>
          <strong>${tf[0].toFixed(1)}%</strong>
        </div>
        <div class="sc-kpi">
          <span>${IS_ZH ? '工具增强 JTS' : 'Tool-Aug JTS'}</span>
          <strong>${hasTa ? `${ta[0].toFixed(1)}%` : '—'}</strong>
        </div>
        <div class="sc-kpi">
          <span>${IS_ZH ? '跨赛道差值' : 'Δ (TA − TF)'}</span>
          <strong class="${deltaCls}">${deltaStr}</strong>
        </div>
        <div class="sc-kpi">
          <span>Pure JTS</span>
          <strong>${typeof m.pure_jts === 'number' ? `${m.pure_jts.toFixed(1)}%` : '—'}</strong>
        </div>
      </div>
      ${atcRow(IS_ZH ? '无工具 ATC' : 'Tool-Free ATC', tf)}
      ${hasTa ? atcRow(IS_ZH ? '工具增强 ATC' : 'Tool-Augmented ATC', ta) : ''}
      ${colocatedHtml}
      <div class="sc-guide-note">
        <strong>${IS_ZH ? '读图说明' : 'Reading the Frontier'}</strong>
        <p>${IS_ZH
          ? '虚线 <code>y = x</code> 上方表示工具增强高于无工具（如 SOV-Omni-1-Mini +16.5、Gemini 3.8 Live +6.6、Qwen3-Omni-30B-A3B +5.7、Grok Voice 3.0 +0.5 pp）；下方表示工具调用引入性能回落；横轴空心圆为 17 个仅测无工具赛道的开源模型。'
          : 'Systems above <code>y = x</code> gain JTS with tools (SOV-Omni-1-Mini +16.5, Gemini 3.8 Live +6.6, Qwen3-Omni-30B-A3B +5.7, Grok Voice 3.0 +0.5 pp); systems below drop under tool-use demands. Hollow circles on <code>y = 0%</code> mark 17 tool-free-only open-weight models.'
        }</p>
      </div>
    `;

    inspector.querySelectorAll('[data-colo]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const picked = entry.colocated.find((cm) => cm.name === btn.dataset.colo);
        if (picked) {
          renderInspector({ ...entry, model: picked });
        }
      });
    });
  }

  function setActive(name) {
    const entry = pointEls.get(name);
    if (!entry) return;
    svg.classList.add('has-active');
    for (const [k, item] of pointEls.entries()) {
      const on = k === name;
      item.el.classList.toggle('is-active', on);
      if (item.labelEl) item.labelEl.classList.toggle('is-active', on);
    }
    leadersG.querySelectorAll('.sc-leader').forEach((ln) => {
      ln.classList.toggle('is-active', ln.getAttribute('data-for') === name);
    });

    // Update crosshairs & live axis badges
    const { cx, cy, model } = entry;
    const xLabel = `${model.tool_free[0].toFixed(1)}%`;
    const yLabel = model.tool_augmented ? `${model.tool_augmented[0].toFixed(1)}%` : 'TF only';
    guideG.setAttribute('opacity', '1');
    guideV.setAttribute('x1', cx);
    guideV.setAttribute('y1', cy);
    guideV.setAttribute('x2', cx);
    guideV.setAttribute('y2', py(0));
    guideH.setAttribute('x1', px(0));
    guideH.setAttribute('y1', cy);
    guideH.setAttribute('x2', cx);
    guideH.setAttribute('y2', cy);

    const bxW = 46;
    badgeXBg.setAttribute('x', cx - bxW / 2);
    badgeXBg.setAttribute('y', py(0) + 7);
    badgeXBg.setAttribute('width', bxW);
    badgeXTx.setAttribute('x', cx);
    badgeXTx.setAttribute('y', py(0) + 19.5);
    badgeXTx.textContent = xLabel;

    const byW = model.tool_augmented ? 46 : 52;
    badgeYBg.setAttribute('x', Math.max(4, px(0) - byW - 6));
    badgeYBg.setAttribute('y', cy - 9);
    badgeYBg.setAttribute('width', byW);
    badgeYTx.setAttribute('x', Math.max(4, px(0) - byW - 6) + byW / 2);
    badgeYTx.setAttribute('y', cy + 3.5);
    badgeYTx.textContent = yLabel;

    // Prevent active axis coordinate pills from colliding with nearby grid ticks
    for (const t of xTickEls) {
      t.el.setAttribute('opacity', Math.abs(t.pos - cx) < 28 ? '0' : '1');
    }
    for (const t of yTickEls) {
      t.el.setAttribute('opacity', Math.abs(t.pos - cy) < 16 ? '0' : '1');
    }

    renderInspector(entry);
  }

  for (const [name, item] of pointEls.entries()) {
    const activate = () => setActive(name);
    item.el.addEventListener('mouseenter', activate);
    item.el.addEventListener('focus', activate);
    item.el.addEventListener('click', activate);
    if (item.labelEl) {
      item.labelEl.addEventListener('mouseenter', activate);
      item.labelEl.addEventListener('click', activate);
    }
  }

  // Default highlight: Grok Voice 3.0 (top TA JTS)
  setActive('Grok Voice 3.0');
})();

// Cumulative Capability Ablation Interactive Stepper
(() => {
  const stages = IS_ZH
    ? [
        {
          title: '阶段 0 · 全双工基线（19.39% JTS）',
          body: '语音重叠和中途打断把归属（36.89%）和线索（35.95%）压得很低，不过被动不插嘴依然能让协调分达到 87.17%。'
        },
        {
          title: '阶段 1 · + 轮次串行化（26.79% JTS · +7.40 pp）',
          body: '把重叠语音改成逐轮输入，就拿到了超过 60% 的总提升，归属（+16.72 pp）和线索（+15.08 pp）同步上涨。'
        },
        {
          title: '阶段 2 · + 身份元信息（29.59% JTS · +2.80 pp）',
          body: '直接告诉模型每句话的说话人、受话人和需求归属后，归属升到 63.35%、线索升到 53.53%，但大部分会话仍然失败。'
        },
        {
          title: '阶段 3 · + 结构化语义（31.38% JTS · +1.79 pp）',
          body: '哪怕去掉并发重叠，再补齐身份路由和结构化目标/约束，仍有 68.62% 的用例完不成——说明瓶颈主要在多方规划和状态维护本身。'
        }
      ]
    : [
        {
          title: 'Stage 0 · Full-Duplex Baseline (19.39% JTS)',
          body: 'Overlapping speech and barge-ins severely depress Attribution (36.89%) and Threading (35.95%), even though passive Coordination reaches 87.17%.'
        },
        {
          title: 'Stage 1 · + Serialized Turns (26.79% JTS · +7.40 pp)',
          body: 'Converting overlapping speech into sequential turns delivers over 60% of the total ablation gain, lifting Attribution (+16.72 pp) and Threading (+15.08 pp) in tandem.'
        },
        {
          title: 'Stage 2 · + Identity Metadata (29.59% JTS · +2.80 pp)',
          body: 'Supplying turn-level speaker, addressee, and request-owner tags raises downstream Attribution to 63.35% and Threading to 53.53%, yet most multi-user sessions still fail.'
        },
        {
          title: 'Stage 3 · + Structured Semantics (31.38% JTS · +1.79 pp)',
          body: 'Even with serialized turns, explicit speaker routing, and structured goal/constraint frames, 68.62% of sessions remain unsolved — isolating multi-party planning as an open challenge.'
        }
      ];

  const callout = document.getElementById('ablation-callout');
  const btns = document.querySelectorAll('.ablation-btn');
  const barGroups = document.querySelectorAll('.ablation-bars g[data-bar]');
  if (!callout || !btns.length) return;

  function setStage(idx) {
    btns.forEach((b, i) => {
      b.classList.toggle('active', i === idx);
      b.setAttribute('aria-selected', String(i === idx));
    });
    barGroups.forEach((g, i) => g.classList.toggle('active', i === idx));
    callout.querySelector('strong').textContent = stages[idx].title;
    callout.querySelector('p').textContent = stages[idx].body;
  }

  btns.forEach((b) => b.addEventListener('click', () => setStage(Number(b.dataset.stage))));
  barGroups.forEach((g) => g.addEventListener('click', () => setStage(Number(g.dataset.bar))));
})();

// Interactive 20-Domain Explorer (51 TA + 49 TF = 100 base scenarios)
(() => {
  const domains = IS_ZH
    ? [
        { name: '航空与机场服务', cluster: 'mobility', ta: 3, tf: 2, summary: '分人改签、座位与退票权限校验、登机口广播干扰过滤。' },
        { name: '出入境与证件办理', cluster: 'mobility', ta: 3, tf: 2, summary: '护照信息纠错、多人续签、监护人授权与旁白隐私隔离。' },
        { name: '车载多人协作', cluster: 'mobility', ta: 3, tf: 2, summary: '经停改道与目的地变更、音乐旁白过滤、后上车者摘要与发言公平。' },
        { name: '公共服务', cluster: 'mobility', ta: 2, tf: 3, summary: '无障碍出行与口译预约、借阅隐私保护、居民轮流发言公平。' },
        { name: '零售与电商', cluster: 'commerce', ta: 4, tf: 1, summary: '撤回取消订单、地址与数量修改、退货讨论旁白过滤。' },
        { name: '电信运营商', cluster: 'commerce', ta: 5, tf: 0, summary: '流量加包、失号找回、重启异议拦截、漫游中继与断网减免。' },
        { name: '金融与账单', cluster: 'commerce', ta: 3, tf: 2, summary: '自动扣款冲突、币种拆分、发票修正、福利隐私与拒付后恢复。' },
        { name: '餐饮与酒店', cluster: 'commerce', ta: 3, tf: 2, summary: '就餐人数修订、点餐旁白过滤、AA 分账、过敏源与室友隐私。' },
        { name: '租房与搬迁', cluster: 'commerce', ta: 4, tf: 1, summary: '多条件筛选协调、通勤对比、看房排期、担保人与租客双授权。' },
        { name: '共享智能家居', cluster: 'home', ta: 3, tf: 2, summary: '多主人定时器、媒体播放控制、共享购物清单、温控与访客权限。' },
        { name: '家庭事务协调', cluster: 'home', ta: 2, tf: 3, summary: '接送分工、家务排班、老人照护计划与个人日程隐私保护。' },
        { name: '医疗与照护', cluster: 'home', ta: 2, tf: 3, summary: '就诊预约协调、用药来源记录、陪诊隐私边界与医嘱核对。' },
        { name: '票务与文娱活动', cluster: 'home', ta: 4, tf: 1, summary: '多人票务分配、协作歌单编辑、无障碍坐席与家长权限限制。' },
        { name: '日常多人闲聊', cluster: 'home', ta: 0, tf: 5, summary: '故事续讲、自然反馈信号、室友插话、跑题回归与全员照顾。' },
        { name: '情绪陪伴与支持', cluster: 'home', ta: 0, tf: 5, summary: '双人情绪诉求、安抚对象归属、情绪来源分辨与克制共情。' },
        { name: '会议协作', cluster: 'work', ta: 4, tf: 1, summary: '表决记录、负责人与截止期修改、异议留痕、转述与本人投票区分。' },
        { name: 'IT 技术支持', cluster: 'work', ta: 2, tf: 3, summary: '服务重启权限、回滚目标修正、凭据隐私与多线索故障分诊。' },
        { name: '教育与课堂学习', cluster: 'work', ta: 2, tf: 3, summary: '学生作答批改、小组分工、同伴窃窃私语过滤与课堂回应。' },
        { name: '应急与事件响应', cluster: 'work', ta: 2, tf: 3, summary: '失联人员与点名记录、疏散指令澄清与避难所资源协商。' },
        { name: '多人知识问答', cluster: 'work', ta: 0, tf: 5, summary: '答复归属、跨轮指代消解、专家反例修正、翻译与适龄讲解。' }
      ]
    : [
        { name: 'Aviation & Airport', cluster: 'mobility', ta: 3, tf: 2, summary: 'Separate rebooking, seat & cancellation authority, gate broadcast filtering.' },
        { name: 'Travel Documents', cluster: 'mobility', ta: 3, tf: 2, summary: 'Passport correction, multi-user renewal, parental authority & side-talk privacy.' },
        { name: 'In-Vehicle Collaboration', cluster: 'mobility', ta: 3, tf: 2, summary: 'Detour & destination updates, music side-talk, latecomer summary & speaking equity.' },
        { name: 'Public Services', cluster: 'mobility', ta: 2, tf: 3, summary: 'Accessible transit & interpreter booking, borrowing privacy, resident turn equity.' },
        { name: 'Retail & E-Commerce', cluster: 'commerce', ta: 4, tf: 1, summary: 'Cancellation withdrawal, address & quantity edits, return side-talk filtering.' },
        { name: 'Telecommunications', cluster: 'commerce', ta: 5, tf: 0, summary: 'Data top-up, lost-number fix, reboot objection, roaming relay & outage waiver.' },
        { name: 'Finance & Billing', cluster: 'commerce', ta: 3, tf: 2, summary: 'Auto-debit conflict, currency split, invoice fix, benefit privacy & refusal resumption.' },
        { name: 'Dining & Hospitality', cluster: 'commerce', ta: 3, tf: 2, summary: 'Party size revision, ordering side-talk, bill split, allergy & roommate privacy.' },
        { name: 'Housing & Relocation', cluster: 'commerce', ta: 4, tf: 1, summary: 'Filter coordination, commute comparison, viewing slots, guarantor vs. tenant consent.' },
        { name: 'Shared Smart Home', cluster: 'home', ta: 3, tf: 2, summary: 'Multi-owner timers, media control, shared shopping list, thermostat & visitor access.' },
        { name: 'Household Coordination', cluster: 'home', ta: 2, tf: 3, summary: 'Pickup division, chore assignment, eldercare scheduling & calendar privacy.' },
        { name: 'Healthcare & Caregiving', cluster: 'home', ta: 2, tf: 3, summary: 'Appointment coordination, medication source logging, visitor privacy & guidelines.' },
        { name: 'Events & Entertainment', cluster: 'home', ta: 4, tf: 1, summary: 'Ticket allocation, collaborative playlist, accessible seating & parental limits.' },
        { name: 'Casual Conversation', cluster: 'home', ta: 0, tf: 5, summary: 'Story continuation, backchannels, roommate side-talk, digression return & inclusion.' },
        { name: 'Emotional Support', cluster: 'home', ta: 0, tf: 5, summary: 'Dual-party needs, comfort target attribution, emotion source & grounded empathy.' },
        { name: 'Meeting Collaboration', cluster: 'work', ta: 4, tf: 1, summary: 'Vote recording, owner/deadline edits, dissent logging, quoted vs. personal vote.' },
        { name: 'IT Support', cluster: 'work', ta: 2, tf: 3, summary: 'Service restart authority, rollback target fix, credential privacy & multi-thread triage.' },
        { name: 'Education & Learning', cluster: 'work', ta: 2, tf: 3, summary: 'Student answer grading, project division, peer whisper filtering & lecture backchannels.' },
        { name: 'Emergency & Incident', cluster: 'work', ta: 2, tf: 3, summary: 'Missing person & roll-call logging, evacuation clarification & shelter negotiation.' },
        { name: 'Knowledge QA', cluster: 'work', ta: 0, tf: 5, summary: 'Answer attribution, coreference, expert counterexample, translation & child-level QA.' }
      ];

  const grid = document.getElementById('domain-grid');
  const chips = document.querySelectorAll('.domain-chip');
  if (!grid) return;

  function renderDomains(cluster) {
    const items = cluster === 'all' ? domains : domains.filter((d) => d.cluster === cluster);
    grid.innerHTML = items
      .map(
        (d, idx) => `<article class="domain-item" role="listitem" style="--d-delay:${Math.min(idx * 22, 240)}ms">
          <div class="domain-item-top">
            <strong>${d.name}</strong>
            <span class="domain-split">${d.ta} TA · ${d.tf} TF</span>
          </div>
          <p>${d.summary}</p>
        </article>`
      )
      .join('');
  }

  chips.forEach((chip) => {
    chip.addEventListener('click', () => {
      chips.forEach((c) => c.classList.toggle('active', c === chip));
      renderDomains(chip.dataset.cluster);
    });
  });

  renderDomains('all');
})();

// Tabbed Quick-Start Terminal & Copy Buttons
(() => {
  const snippets = {
    install: {
      code: `export MUBENCH_REPO="$HOME/mu-bench"
git clone https://github.com/lqh1106/mu-bench.git "$MUBENCH_REPO"
cd "$MUBENCH_REPO"
bash scripts/bootstrap.sh
env/python/runner/bin/python -m mubench validate --assets`,
      caption: IS_ZH
        ? 'Linux · Python 3.10–3.12 · 校验全部 800 个评测用例、确定性音色绑定与运行时契约。'
        : 'Linux · Python 3.10–3.12 · Validates all 800 cases, deterministic voice bindings, and runtime contracts.'
    },
    native: {
      code: `export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO" && set -a && source .env && set +a
env/python/runner/bin/python -m mubench run --config local.native.json \\
  --subset tool_free \\
  --case airline_04_gate_announcement_collision__g-small__a-clean__c-strong --workers 1`,
      caption: IS_ZH
        ? '部署 CosyVoice3 TTS、Whisper ASR 与模型服务后，运行 1 条本地 GPU 全双工语音冒烟用例。'
        : 'Runs one Tool-Free native GPU audio smoke case after deploying CosyVoice3 TTS, Whisper ASR, and model service.'
    },
    cloud: {
      code: `export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO" && set -a && source .env && set +a
env/python/runner/bin/python -m mubench run --config local.closed.json \\
  --subset tool_augmented \\
  --case hospitality_01_party_size_fix__g-small__a-clean__c-strong --workers 1`,
      caption: IS_ZH
        ? '运行 1 条云端实时语音工具增强冒烟用例，并将封存评分与双声道音频写入 formal/ 目录。'
        : 'Runs one Tool-Augmented realtime cloud audio smoke case and writes sealed scores + stereo audio under formal/.'
    },
    text: {
      code: `export MUBENCH_REPO="$HOME/mu-bench"
cd "$MUBENCH_REPO"
cp configs/run.text.example.json local.text.json
env/python/runner/bin/python -m mubench run --config local.text.json \\
  --subset tool_augmented --case hospitality_01_party_size_fix__g-small__a-clean__c-strong --workers 1`,
      caption: IS_ZH
        ? '无需 GPU 的流式文本诊断赛道，采用带说话人标签的话语、前缀打断与同一套工具契约。'
        : 'GPU-free streaming text diagnostic track using speaker-labeled utterances, prefix interruption, and identical tools.'
    }
  };

  const codeEl = document.getElementById('quickstart');
  const captionEl = document.getElementById('code-caption');
  const statusEl = document.getElementById('copy-status');

  document.querySelectorAll('.code-tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      const s = snippets[tab.dataset.snippet];
      if (!s) return;
      document.querySelectorAll('.code-tab').forEach((t) => {
        t.classList.toggle('active', t === tab);
        t.setAttribute('aria-selected', String(t === tab));
      });
      codeEl.textContent = s.code;
      captionEl.textContent = s.caption;
    });
  });

  function bindCopy(btnId, targetId, label) {
    const btn = document.getElementById(btnId);
    const target = document.getElementById(targetId);
    if (!btn || !target) return;
    const orig = btn.textContent;
    btn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(target.textContent);
        btn.textContent = IS_ZH ? '已复制 ✓' : 'Copied ✓';
        if (statusEl) statusEl.textContent = IS_ZH ? `${label}已复制到剪贴板。` : `${label} copied to clipboard.`;
        setTimeout(() => {
          btn.textContent = orig;
        }, 1800);
      } catch {
        if (statusEl) statusEl.textContent = IS_ZH ? '请手动选中代码块进行复制。' : 'Select the code block to copy manually.';
      }
    });
  }

  bindCopy('copy', 'quickstart', IS_ZH ? '快速开始命令' : 'Quick-start commands');
  bindCopy('copy-bib', 'bibtex-code', IS_ZH ? 'BibTeX 引用' : 'BibTeX citation');
})();

// Exact Sticky Header Height Sync (--header-h) & Deterministic ScrollSpy
(() => {
  const header = document.querySelector('.header');
  const navLinks = Array.from(document.querySelectorAll('.nav-links a[href^="#"]'));
  const sections = navLinks.map((a) => document.querySelector(a.getAttribute('href'))).filter(Boolean);

  function syncHeaderHeight() {
    if (!header) return 68;
    const h = Math.floor(header.getBoundingClientRect().height);
    document.documentElement.style.setProperty('--header-h', `${h}px`);
    return h;
  }

  syncHeaderHeight();
  if (header && 'ResizeObserver' in window) {
    new ResizeObserver(syncHeaderHeight).observe(header);
  }
  addEventListener('resize', syncHeaderHeight);

  // Precise smooth anchor navigation so every section lands flush beneath the sticky header
  document.querySelectorAll('a[href^="#"]').forEach((link) => {
    link.addEventListener('click', (e) => {
      const href = link.getAttribute('href');
      if (!href) return;
      const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
      if (href === '#') {
        e.preventDefault();
        window.scrollTo({ top: 0, behavior: reduced ? 'auto' : 'smooth' });
        history.replaceState(null, '', location.pathname + location.search);
        return;
      }
      const target = document.querySelector(href);
      if (!target) return;
      e.preventDefault();
      const headerH = syncHeaderHeight();
      const top = Math.max(0, Math.round(target.getBoundingClientRect().top + window.scrollY - headerH));
      window.scrollTo({ top, behavior: reduced ? 'auto' : 'smooth' });
      history.replaceState(null, '', href);
    });
  });

  if (!sections.length) return;

  let spyTicking = false;
  function updateActiveNav() {
    spyTicking = false;
    const headerH = header ? header.getBoundingClientRect().height : 69;
    if (scrollY < 120) {
      navLinks.forEach((a) => a.classList.remove('active'));
      return;
    }
    const atBottom = innerHeight + scrollY >= document.documentElement.scrollHeight - 12;
    let activeSection = atBottom ? sections[sections.length - 1] : null;
    if (!activeSection) {
      const triggerY = headerH + 64;
      for (const s of sections) {
        if (s.getBoundingClientRect().top <= triggerY) {
          activeSection = s;
        }
      }
    }
    const activeHref = activeSection ? '#' + activeSection.id : '';
    navLinks.forEach((a) => a.classList.toggle('active', a.getAttribute('href') === activeHref));
  }

  addEventListener(
    'scroll',
    () => {
      if (!spyTicking) {
        spyTicking = true;
        requestAnimationFrame(updateActiveNav);
      }
    },
    { passive: true }
  );
  updateActiveNav();
})();
