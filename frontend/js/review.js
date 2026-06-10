import {
  fetchReviewQueue,
  fetchReviewDetail,
  submitReview,
} from './api.js';
import { labelEvent, labelReason, TIER_LABELS } from './labels.js';
import { escHtml, fmtTs, confBarHtml } from './utils.js';

let queue = [];
let selectedId = null;

const els = {
  queueList: document.getElementById('queueList'),
  queueCount: document.getElementById('queueCount'),
  compareBefore: document.getElementById('compareBefore'),
  compareAfter: document.getElementById('compareAfter'),
  metaGrid: document.getElementById('metaGrid'),
  deltaBody: document.getElementById('deltaBody'),
  itemsBefore: document.getElementById('itemsBefore'),
  itemsAfter: document.getElementById('itemsAfter'),
  judgment: document.getElementById('judgment'),
  actionBar: document.getElementById('actionBar'),
  statusText: document.getElementById('statusText'),
  reviewEmpty: document.getElementById('reviewEmpty'),
  reviewContent: document.getElementById('reviewContent'),
};

function fusionRecordFromDetail(d) {
  if (!d || !d.record) return null;
  const outer = d.record;
  if (outer.record && outer.record.record_type === 'event_fusion') return outer.record;
  if (outer.record_type === 'event_fusion') return outer;
  return outer.record || outer;
}

function renderQueue() {
  if (!queue.length) {
    els.queueList.innerHTML = '<div class="empty">暂无待复核事件</div>';
    els.queueCount.textContent = '0';
    els.reviewEmpty.classList.remove('hidden');
    els.reviewContent.classList.add('hidden');
    return;
  }
  els.queueCount.textContent = String(queue.length);
  els.queueList.innerHTML = queue.map((q) => {
    const sel = q.id === selectedId ? ' selected' : '';
    const delta = q.item_delta ? (q.item_delta > 0 ? ` +${q.item_delta}` : ` ${q.item_delta}`) : '';
    return `<div class="queue-item${sel}" data-id="${q.id}">`
      + `<div class="title">${escHtml(q.class || '?')}${escHtml(delta)}</div>`
      + `<div class="sub">${escHtml(labelReason(q.reason))} · 会话 ${q.session_id}</div>`
      + `<div class="sub">${escHtml(labelEvent(q.confirmed_type))}</div>`
      + '</div>';
  }).join('');
  els.queueList.querySelectorAll('.queue-item').forEach((node) => {
    node.onclick = () => selectEntry(Number(node.dataset.id));
  });
}

function renderItemsTable(items, el) {
  if (!items || !items.length) {
    el.innerHTML = '<div class="empty">无 strong 层检测</div>';
    return;
  }
  el.innerHTML = '<table class="items-table"><thead><tr><th>类别</th><th>置信度</th></tr></thead><tbody>'
    + items.map((it) => {
      const score = Number(it.score || 0);
      const low = score < 0.4 ? ' style="color:var(--warn)"' : '';
      return `<tr><td>${escHtml(it.class || '?')}</td><td${low}>${score.toFixed(2)}</td></tr>`;
    }).join('')
    + '</tbody></table>';
}

function renderDelta(deltas) {
  if (!deltas || !deltas.length) {
    els.deltaBody.innerHTML = '<tr><td colspan="2">无 delta（可能仅 weak 层证据）</td></tr>';
    return;
  }
  els.deltaBody.innerHTML = deltas.map((d) => {
    const sign = d.delta > 0 ? '+' : '';
    return `<tr><td>${escHtml(d.class || d.class_name || '?')}</td><td>${sign}${d.delta}</td></tr>`;
  }).join('');
}

function renderCompareImages(images) {
  const setImg = (el, url, label) => {
    if (!el) return;
    if (url) {
      el.innerHTML = `<img src="${url}?t=${Date.now()}" alt="${escHtml(label)}">`;
    } else {
      el.innerHTML = '<div class="placeholder">无快照<br><small>logs/sessions/session_N/</small></div>';
    }
  };
  setImg(els.compareBefore, images?.before_url, 'before');
  setImg(els.compareAfter, images?.after_url, 'after');
}

function renderJudgment(rec, q) {
  const tier = rec?.decision_tier || rec?.fusion_decision_tier || 'needs_review';
  const confirmed = rec?.confirmed_event || rec?.confirmed;
  const ctype = confirmed?.type || q?.confirmed_type || 'needs_review';
  const tierCls = tier === 'auto_confirm' ? 'confirmed' : (tier === 'needs_review' ? 'review' : 'neutral');
  const reason = rec?.review_reason || rec?.fusion_review_reason || q?.reason || '';
  els.judgment.innerHTML = `<span class="tag ${tierCls}">${escHtml(TIER_LABELS[tier] || tier)}</span> `
    + `<span class="tag pending">${escHtml(labelEvent(ctype))}</span> `
    + `<span class="tag neutral">${escHtml(labelReason(reason))}</span>`;
}

function renderMeta(rec) {
  const before = rec?.before_baseline || {};
  const after = rec?.after_baseline || {};
  const finalScore = rec?.fusion_scores?.final ?? rec?.fusion_final_score;
  const itemScore = rec?.fusion_scores?.item ?? rec?.fusion_item_score;
  els.metaGrid.innerHTML = [
    confBarHtml(finalScore, '融合置信度'),
    confBarHtml(itemScore, '物品证据'),
    confBarHtml(before.max_score, 'before max'),
    confBarHtml(after.max_score, 'after max'),
    `<div class="meta-item"><label>before 基线</label><strong>${before.inventory_safe ? 'inventory_safe' : (before.stable ? 'stable' : '弱')}</strong></div>`,
    `<div class="meta-item"><label>after 基线</label><strong>${after.inventory_safe ? 'inventory_safe' : (after.stable ? 'stable' : '弱')}</strong></div>`,
    `<div class="meta-item"><label>会话</label><strong>${rec?.session_id ?? '—'}</strong></div>`,
    `<div class="meta-item"><label>时间</label><strong>${fmtTs(rec?.ts || rec?.timestamp_ms)}</strong></div>`,
  ].join('');
}

function renderActions(id, rec, q) {
  const ctype = (rec?.confirmed_event || rec?.confirmed)?.type || q?.confirmed_type || '';
  const isBaseline = ctype.includes('baseline');
  const isNeutral = ctype.includes('no_change') || ctype.includes('scan_empty');
  els.actionBar.innerHTML = `
    <button type="button" class="btn btn-primary" data-action="confirm">✓ 确认判定</button>
    <button type="button" class="btn btn-primary" data-action="put_in">放入</button>
    <button type="button" class="btn btn-warn" data-action="take_out">取出</button>
    <button type="button" class="btn btn-secondary" data-action="no_change">无变化</button>
    <button type="button" class="btn btn-secondary" data-action="baseline_init">基线建立</button>
    <button type="button" class="btn btn-danger" data-action="reject">✗ 驳回</button>
  `;
  if (isBaseline) {
    els.statusText.textContent = '系统判定：基线建立 — 请用「基线建立」或「驳回」，不会增加库存。';
  } else if (isNeutral) {
    els.statusText.textContent = '系统判定：无变化 — 确认不会修改库存。';
  } else {
    els.statusText.textContent = '对比 before/after 后选择。仅「放入/取出」会写入 confirmed inventory。';
  }
  els.actionBar.querySelectorAll('button').forEach((btn) => {
    btn.onclick = async () => {
      btn.disabled = true;
      try {
        const res = await submitReview(id, btn.dataset.action);
        if (!res.ok) {
          els.statusText.textContent = '操作失败: ' + (res.error || 'unknown');
          btn.disabled = false;
          return;
        }
        await refreshQueue(true);
      } catch (e) {
        els.statusText.textContent = '网络错误';
        btn.disabled = false;
      }
    };
  });
}

async function selectEntry(id) {
  selectedId = id;
  els.reviewEmpty.classList.add('hidden');
  els.reviewContent.classList.remove('hidden');
  renderQueue();
  els.statusText.textContent = '加载详情…';
  try {
    const detail = await fetchReviewDetail(id);
    if (!detail.ok) {
      els.statusText.textContent = '详情不可用';
      return;
    }
    const rec = fusionRecordFromDetail(detail);
    const q = queue.find((x) => x.id === id) || {};
    renderCompareImages(detail.images);
    renderJudgment(rec, q);
    renderMeta(rec);
    renderItemsTable(rec?.before_items, els.itemsBefore);
    renderItemsTable(rec?.after_items, els.itemsAfter);
    renderDelta(rec?.item_delta);
    renderActions(id, rec, q);
    els.statusText.textContent = '';
  } catch (e) {
    els.statusText.textContent = '加载详情失败';
  }
}

async function refreshQueue(autoSelect = false) {
  try {
    queue = await fetchReviewQueue();
    if (!Array.isArray(queue)) queue = [];
    if (autoSelect || selectedId == null) {
      selectedId = queue.length ? queue[0].id : null;
    } else if (!queue.some((q) => q.id === selectedId)) {
      selectedId = queue.length ? queue[0].id : null;
    }
    renderQueue();
    if (selectedId != null) {
      await selectEntry(selectedId);
    }
  } catch (e) {
    els.queueList.innerHTML = '<div class="empty">无法加载复核队列</div>';
  }
}

refreshQueue(true);
setInterval(() => refreshQueue(false), 2000);
