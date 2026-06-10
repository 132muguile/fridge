const JSON_HEADERS = { Accept: 'application/json' };

export async function fetchStatus() {
  const r = await fetch('/api/status', { headers: JSON_HEADERS });
  return r.json();
}

export async function fetchInventory() {
  const r = await fetch('/api/inventory', { headers: JSON_HEADERS });
  return r.json();
}

export async function fetchEvents() {
  const r = await fetch('/api/events', { headers: JSON_HEADERS });
  return r.json();
}

export async function fetchReviewQueue() {
  const r = await fetch('/api/review_queue', { headers: JSON_HEADERS });
  return r.json();
}

export async function fetchReviewDetail(id) {
  const r = await fetch(`/api/review_queue/${id}`, { headers: JSON_HEADERS });
  return r.json();
}

export async function submitReview(id, action) {
  const r = await fetch(`/api/review?id=${encodeURIComponent(id)}&action=${encodeURIComponent(action)}`, {
    method: 'POST',
    headers: JSON_HEADERS,
  });
  return r.json();
}

/** AGENTS.md compatible aliases */
export async function confirmEvent(id) {
  return submitReview(id, 'confirm');
}

export async function rejectEvent(id) {
  return submitReview(id, 'reject');
}

export async function markUncertain(id) {
  return submitReview(id, 'no_change');
}
