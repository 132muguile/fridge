export const EVENT_LABELS = {
  hand_enter: '手进入 ROI',
  hand_leave: '手离开 ROI',
  door_open: '门开',
  door_closed: '门关',
  put_in_candidate: '放入候选',
  take_out_candidate: '取出候选',
  put_in_confirmed: '放入确认',
  take_out_confirmed: '取出确认',
  baseline_initialized: '基线建立',
  no_change: '无变化',
  scan_empty: '扫描为空',
  scan_uncertain: '扫描不确定',
  needs_review: '待复核',
  manual_confirm_put_in: '人工确认放入',
  manual_confirm_take_out: '人工确认取出',
  manual_confirm_no_change: '人工确认无变化',
  manual_confirm_baseline_init: '人工确认基线',
  manual_reject: '人工驳回',
  put_in: '放入',
  take_out: '取出',
  organize: '整理',
};

export const REASON_LABELS = {
  needs_review: '需复核',
  multi_item_delta: '多物品变化',
  weak_items_only_evidence: '仅弱检测证据',
  low_item_detection_quality: '检测质量不足',
  baseline_not_inventory_safe: '基线未达库存安全',
  before_baseline_unstable: 'before 基线不稳定',
  after_baseline_unstable: 'after 基线不稳定',
  baseline_unstable: '基线不稳定',
  item_delta_without_candidate: '无手势有变化',
  inventory_negative: '库存将变负',
};

export const TIER_LABELS = {
  auto_confirm: '自动确认',
  needs_review: '待复核',
  ignore: '忽略',
};

export function labelEvent(type) {
  return EVENT_LABELS[type] || type || '—';
}

export function labelReason(reason) {
  return REASON_LABELS[reason] || reason || '—';
}
