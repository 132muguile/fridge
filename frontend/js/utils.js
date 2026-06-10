export function escHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function fmtTs(ms) {
  if (!ms && ms !== 0) return '—';
  if (ms > 1e12) return new Date(ms).toLocaleString();
  const s = Math.floor(ms / 1000);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const pad = (n) => (n < 10 ? '0' + n : String(n));
  return (h ? h + ':' : '') + pad(m) + ':' + pad(sec);
}

export function fmtPct(v) {
  if (v == null || Number.isNaN(Number(v))) return '—';
  return Math.round(Number(v) * 100) + '%';
}

export function confBarClass(score) {
  if (score == null) return '';
  const v = Number(score);
  if (v < 0.2) return 'bad';
  if (v < 0.45) return 'low';
  return '';
}

export function confBarHtml(score, label) {
  const pct = score != null ? Math.round(Number(score) * 100) : 0;
  const cls = confBarClass(score);
  return `<div class="meta-item"><label>${escHtml(label)}</label>`
    + `<strong>${pct}%</strong>`
    + `<div class="conf-bar ${cls}"><span style="width:${Math.min(100, pct)}%"></span></div></div>`;
}
