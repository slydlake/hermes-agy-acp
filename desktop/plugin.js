// Quota chip for the agy-acp provider: the 5h and weekly windows of `agy usage`, as a ring in the status bar.
// Plain ESM, no JSX, no build step. It talks to dashboard/plugin_api.py only (ctx.rest) and to the gateway for the
// provider of the focused chat. It never reads Antigravity credentials.
import { cn, host, Popover, PopoverContent, PopoverTrigger, Tip, useQuery, usePluginI18n, useValue } from '@hermes/plugin-sdk'
import { jsx, jsxs } from 'react/jsx-runtime'

const ID = 'agy-acp'
const PROVIDER = 'agy-acp'
const POLL_MS = 60000
const R = 6
export const CIRC = 2 * Math.PI * R
const WARN = 80
const RED = 95
const COLOR = { calm: 'var(--ui-text-tertiary)', warn: 'var(--foreground)', red: 'var(--destructive)' }
const BAR = { calm: 'var(--ui-accent)', warn: 'var(--foreground)', red: 'var(--destructive)' }

const EN = {
  unitM: 'min', unitH: 'h', unitD: 'd', in: 'in', renewing: 'renewing', locked: 'locked', notUsed: 'not used',
  w5h: '5 h', weekly: 'week', unavailable: 'Quota unavailable', stale: time => `Update failed · as of ${time}`,
  title: 'Antigravity quota',
  aria: (group, win, pct, reset) => `Antigravity quota ${group}: ${win} ${pct}% used. Resets ${reset}.`,
  ariaLocked: (group, reset) => `Antigravity quota ${group}: locked. Resets ${reset}.`,
  ariaNone: 'Antigravity quota unavailable.',
  valueText: (pct, at) => `${pct}% used, resets ${at}`
}
const DE = {
  unitM: 'Min', unitH: 'Std', unitD: 'T', in: 'in', renewing: 'wird erneuert', locked: 'gesperrt', notUsed: 'nicht benutzt',
  w5h: '5 Std', weekly: 'Woche', unavailable: 'Kontingent nicht verfügbar', stale: time => `Abruf fehlgeschlagen · Stand ${time}`,
  title: 'Antigravity-Kontingent',
  aria: (group, win, pct, reset) => `Antigravity-Kontingent ${group}: ${win} ${pct} % verbraucht. Reset ${reset}.`,
  ariaLocked: (group, reset) => `Antigravity-Kontingent ${group}: gesperrt. Reset ${reset}.`,
  ariaNone: 'Antigravity-Kontingent nicht verfügbar.',
  valueText: (pct, at) => `${pct} % verbraucht, Reset ${at}`
}

/** Which group a model draws from; null when the name says nothing (then every group counts). */
export function groupFor(model) {
  const name = String(model || '').toLowerCase()
  if (/gemini|orchestrator/.test(name)) return 'gemini'
  if (/claude|gpt/.test(name)) return 'claude_gpt'
  return null
}

export const levelOf = used => (used >= RED ? 'red' : used >= WARN ? 'warn' : 'calm')

/** The fullest window of the active group (all groups when the model is unknown or the group is absent). */
export function tightest(groups, model) {
  const wanted = groupFor(model)
  const pool = (groups || []).filter(g => g.id === wanted)
  let best = null
  for (const group of pool.length ? pool : groups || []) {
    for (const win of group.windows || []) {
      if (!best || win.used > best.win.used) best = { group, win }
    }
  }
  return best
}

/** `22 min`, `3 h 5 min`, `6 d 3 h`: the time left, in the plugin's own unit words. */
export function fmtLeft(iso, now, t) {
  const minutes = Math.ceil((Date.parse(iso) - now) / 60000)
  if (!Number.isFinite(minutes)) return ''
  if (minutes <= 0) return t('renewing')
  const days = Math.floor(minutes / 1440)
  const hours = Math.floor((minutes % 1440) / 60)
  const mins = minutes % 60
  if (days) return `${t('in')} ${days} ${t('unitD')}${hours ? ` ${hours} ${t('unitH')}` : ''}`
  if (hours) return `${t('in')} ${hours} ${t('unitH')}${mins ? ` ${mins} ${t('unitM')}` : ''}`
  return `${t('in')} ${mins} ${t('unitM')}`
}

const winName = (win, t) => (win.id === '5h' ? t('w5h') : t('weekly'))
const percent = used => Math.round(used)

function Ring({ used, level }) {
  const length = Math.min(100, Math.max(0, used)) / 100 * CIRC
  return jsxs('svg', {
    width: 14, height: 14, viewBox: '0 0 16 16', 'aria-hidden': 'true', style: { flex: 'none' },
    children: [
      jsx('circle', { cx: 8, cy: 8, r: R, fill: 'none', stroke: 'var(--ui-stroke-secondary)', strokeWidth: 2 }),
      length > 0 && jsx('circle', {
        'data-ring-arc': '', cx: 8, cy: 8, r: R, fill: 'none', stroke: COLOR[level], strokeWidth: 2,
        strokeDasharray: `${length} ${CIRC}`, transform: 'rotate(-90 8 8)'
      })
    ]
  })
}

function Row({ group, win, t, now }) {
  const level = levelOf(win.used)
  const at = win.resets_at ? new Date(win.resets_at).toLocaleString() : ''
  const left = win.unused ? t('notUsed') : `${percent(win.used)}%${win.resets_at ? ` · ${fmtLeft(win.resets_at, now, t)}` : ''}`
  return jsxs('div', {
    style: { display: 'grid', gap: 4 },
    children: [
      jsxs('div', {
        style: { display: 'flex', justifyContent: 'space-between', fontSize: 12 },
        children: [
          jsx('span', { style: { color: 'var(--ui-text-secondary)' }, children: winName(win, t) }),
          jsx(Tip, { label: at || left, children: jsx('span', { style: { fontVariantNumeric: 'tabular-nums' }, children: left }) })
        ]
      }),
      jsx('div', {
        role: 'progressbar', 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': percent(win.used),
        'aria-label': `${group.name} ${winName(win, t)}`,
        'aria-valuetext': win.unused ? t('notUsed') : t('valueText', percent(win.used), at || '–'),
        style: { height: 4, borderRadius: 999, background: 'var(--ui-stroke-secondary)', overflow: 'hidden' },
        children: jsx('div', { style: { width: `${Math.min(100, win.used)}%`, height: '100%', background: BAR[level] } })
      })
    ]
  })
}

function Details({ data, active, t, now }) {
  const groups = data?.groups || []
  if (!groups.length) return jsx('div', { style: { fontSize: 12, color: 'var(--ui-text-secondary)' }, children: t('unavailable') })
  return jsxs('div', {
    style: { display: 'grid', gap: 14 },
    children: [
      ...groups.map(group => jsxs('div', {
        key: group.id, style: { display: 'grid', gap: 10 },
        children: [
          jsxs('div', {
            style: { display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, fontWeight: 600 },
            children: [
              active === group.id && jsx('span', { 'aria-hidden': 'true', style: { width: 6, height: 6, borderRadius: 999, background: 'var(--ui-accent)' } }),
              group.name
            ]
          }),
          ...group.windows.map(win => jsx(Row, { key: win.id, group, win, t, now }))
        ]
      })),
      data.error && data.stale && jsx('div', {
        style: { fontSize: 11, color: 'var(--ui-text-tertiary)' },
        children: t('stale', new Date(data.fetched_at * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }))
      })
    ]
  })
}

function Chip({ rest }) {
  const t = usePluginI18n(ID)
  const sessionId = useValue(host.state.focusedSessionId)
  const model = useValue(host.state.model)
  const chat = useQuery({
    queryKey: ['agy-chip-chat', sessionId, model], enabled: !!sessionId, refetchInterval: POLL_MS,
    queryFn: () => host.request('session.stats', { session_id: sessionId })
  })
  const quota = useQuery({ queryKey: ['agy-chip-quota'], refetchInterval: POLL_MS, queryFn: () => rest('/usage') })
  if (chat.data?.provider !== PROVIDER) return null

  const now = Date.now()
  const data = quota.data
  const best = tightest(data?.groups, chat.data?.model || model)
  const used = best ? best.win.used : 0
  const level = best ? levelOf(used) : 'calm'
  const locked = best && used >= 100
  const left = best?.win.resets_at ? fmtLeft(best.win.resets_at, now, t) : ''
  const text = !best || level === 'calm' ? '' : locked ? `${t('locked')}${left ? ` · ${left}` : ''}` : `${percent(used)}%${level === 'red' && left ? ` · ${left}` : ''}`
  const label = !best ? t('ariaNone') : locked ? t('ariaLocked', best.group.name, left) : t('aria', best.group.name, winName(best.win, t), percent(used), left)

  return jsxs(Popover, {
    children: [
      jsxs(PopoverTrigger, {
        type: 'button', 'aria-label': label,
        className: cn('inline-flex h-full min-w-6 items-center justify-center gap-1 px-1.5 text-[0.6875rem] transition-colors',
          'text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground'),
        style: level === 'red' ? { color: COLOR.red } : level === 'warn' ? { color: COLOR.warn } : undefined,
        children: [jsx(Ring, { used, level }), text && jsx('span', { style: { fontVariantNumeric: 'tabular-nums' }, children: text })]
      }),
      jsx(PopoverContent, {
        align: 'end', style: { width: 280 }, 'aria-label': t('title'),
        children: jsx(Details, { data, active: groupFor(chat.data?.model || model), t, now })
      })
    ]
  })
}

export default {
  id: ID,
  name: 'Antigravity quota',
  register(ctx) {
    ctx.i18n.register({ en: EN, de: DE })
    // `data` is a StatusbarItem: its `toggleLabel` lists the chip in the bar's right-click show/hide menu. A bare
    // `render` contribution would be left out of that menu. Hidden, the chip unmounts and its polling stops.
    ctx.register({
      id: 'quota-chip', area: 'statusBar.right', order: 40,
      data: { id: 'agy-quota', toggleLabel: 'Antigravity quota', render: () => jsx(Chip, { rest: ctx.rest }) }
    })
  }
}
