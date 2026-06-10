import { fetchStatus, fetchEvents, fetchReviewQueue } from './api.js';
import { labelEvent } from './labels.js';
import { escHtml, fmtTs } from './utils.js';

let lastSnapSession = 0;
let snapBustMs = 0;

function renderScanSnapshot(imgEl, phEl, url, available, sessionId) {
  if (!available || !url) {
    imgEl.classList.add('hidden');
    phEl.classList.remove('hidden');
    phEl.textContent = imgEl.id === 'scanBefore' ? '等待开门快照' : '等待关门快照';
    imgEl.removeAttribute('src');
    imgEl.dataset.loaded = '';
    return;
  }
  const now = Date.now();
  const sessionChanged = sessionId !== lastSnapSession;
  const periodic = now - snapBustMs > 5000;
  if (sessionChanged) {
    lastSnapSession = sessionId;
    snapBustMs = now;
  }
  if (sessionChanged || periodic || imgEl.dataset.loaded !== url) {
    snapBustMs = now;
    imgEl.dataset.loaded = url;
    imgEl.src = `${url}?t=${now}`;
  }
  imgEl.onload = () => {
    imgEl.classList.remove('hidden');
    phEl.classList.add('hidden');
  };
  imgEl.onerror = () => {
    imgEl.classList.add('hidden');
    phEl.classList.remove('hidden');
    phEl.textContent = '快照不可用';
  };
}

async function refreshDashboard() {
  try {
    const s = await fetchStatus();
    document.getElementById('statDoor').textContent = s.door || '—';
    document.getElementById('statItems').textContent = `${s.item_count ?? 0} · max ${Number(s.item_max_score || 0).toFixed(2)}`;
    document.getElementById('statPhase').textContent = s.session_phase || '—';
    document.getElementById('statPending').textContent = String(Math.max(s.pending_review || 0, s.review_queue_count || 0));
    document.getElementById('scanSessionId').textContent = s.session_id > 0 ? String(s.session_id) : '—';
    const pairEl = document.getElementById('scanPairStatus');
    const snap = s.scan_snapshots || {};
    if (pairEl) {
      if (snap.pair_complete) {
        pairEl.textContent = ' · 已配对';
        pairEl.style.color = 'var(--ok)';
      } else if (snap.before_available && !snap.after_available) {
        pairEl.textContent = ' · 等待关门快照';
        pairEl.style.color = 'var(--warn)';
      } else {
        pairEl.textContent = '';
      }
    }

    const sid = s.session_id || 0;
    renderScanSnapshot(
      document.getElementById('scanBefore'),
      document.getElementById('scanBeforePh'),
      snap.before_url,
      snap.before_available,
      sid,
    );
    renderScanSnapshot(
      document.getElementById('scanAfter'),
      document.getElementById('scanAfterPh'),
      snap.after_url,
      snap.after_available,
      sid,
    );
    const inv = s.inventory || [];
    const invEl = document.getElementById('inventoryTable');
    if (!inv.length) {
      invEl.innerHTML = '<div class="empty">暂无库存</div>';
    } else {
      invEl.innerHTML = '<table class="items-table"><thead><tr><th>物品</th><th>数量</th><th>置信度</th></tr></thead><tbody>'
        + inv.map((it) => `<tr><td>${escHtml(it.name || it.class || it.category)}</td>`
          + `<td>${it.quantity ?? 0}</td><td>${Math.round((it.confidence || 0) * 100)}%</td></tr>`).join('')
        + '</tbody></table>';
    }
    const badge = document.getElementById('navReviewBadge');
    const pending = Math.max(s.pending_review || 0, s.review_queue_count || 0);
    if (pending > 0) {
      badge.textContent = pending;
      badge.classList.remove('hidden');
    } else {
      badge.classList.add('hidden');
    }
  } catch (e) {
    console.error(e);
  }
}

async function refreshEvents() {
  try {
    const list = await fetchEvents();
    const el = document.getElementById('eventLog');
    if (!list.length) {
      el.innerHTML = '<div class="empty">暂无事件</div>';
      return;
    }
    el.innerHTML = list.slice().reverse().slice(0, 20).map((e) => {
      const type = e.confirmed_event?.type || e.type || e.record_type || 'event';
      const tag = labelEvent(type);
      return `<div class="row-item"><strong>${escHtml(tag)}</strong> `
        + `<span style="color:var(--muted);font-size:.75rem">${fmtTs(e.wall_ts || e.ts)}</span></div>`;
    }).join('');
  } catch (e) {}
}

const stream = document.getElementById('stream');
const dot = document.getElementById('connDot');
stream.onload = () => { dot.className = 'dot live'; };
stream.onerror = () => {
  dot.className = 'dot err';
  setTimeout(() => { stream.src = '/stream?t=' + Date.now(); }, 1500);
};

refreshDashboard();
refreshEvents();
setInterval(refreshDashboard, 800);
setInterval(refreshEvents, 1200);
