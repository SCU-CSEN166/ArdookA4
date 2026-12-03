import type { Fit } from '../api'
import { FIT_STYLE } from './ui'

export type Filter = Fit | 'all'

interface Props {
  counts: Record<Fit, number>
  pending: number
  errors: number
  active?: Filter
  onSelect?: (filter: Filter) => void
  compact?: boolean
}

const ORDER: Fit[] = ['High', 'Moderate', 'Low']

/** The batch at a glance: one bar split High / Moderate / Low, filling in as grants finish. */
export function TriageStrip({ counts, pending, errors, active = 'all', onSelect, compact = false }: Props) {
  const total = counts.High + counts.Moderate + counts.Low + pending + errors
  const pct = (n: number) => (total ? (n / total) * 100 : 0)

  if (compact) {
    return (
      <div className="flex h-2 w-full overflow-hidden rounded-full bg-line" aria-hidden>
        {ORDER.map((f) => (
          <div key={f} className={FIT_STYLE[f].bar} style={{ width: `${pct(counts[f])}%` }} />
        ))}
        {errors > 0 && <div className="bg-ink-faint" style={{ width: `${pct(errors)}%` }} />}
      </div>
    )
  }

  return (
    <div>
      <div className="flex h-14 w-full gap-1 overflow-hidden rounded-lg" role="group" aria-label="Filter by fit">
        {ORDER.map((f) =>
          counts[f] > 0 ? (
            <button
              key={f}
              type="button"
              onClick={() => onSelect?.(active === f ? 'all' : f)}
              aria-pressed={active === f}
              className={`group relative min-w-14 transition-[width,opacity] duration-500 ${FIT_STYLE[f].bar} ${
                active !== 'all' && active !== f ? 'opacity-30' : ''
              }`}
              style={{ width: `${pct(counts[f])}%` }}
              title={`Show ${FIT_STYLE[f].label.toLowerCase()} grants`}
            >
              <span className="absolute inset-0 flex items-center justify-start px-3 text-left text-white">
                <span className="text-2xl font-semibold leading-none tabular-nums">{counts[f]}</span>
              </span>
            </button>
          ) : null,
        )}
        {errors > 0 && <div className="bg-ink-faint" style={{ width: `${pct(errors)}%` }} />}
        {pending > 0 && (
          <div
            className="bg-[repeating-linear-gradient(135deg,var(--color-line)_0_8px,#e8ebf0_8px_16px)] transition-[width] duration-500"
            style={{ width: `${pct(pending)}%` }}
          />
        )}
        {total === 0 && <div className="w-full bg-line" />}
      </div>
      <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-sm text-ink-soft">
        {ORDER.map((f) => (
          <button
            key={f}
            type="button"
            onClick={() => onSelect?.(active === f ? 'all' : f)}
            className={`inline-flex items-center gap-2 rounded hover:text-ink ${active === f ? 'font-semibold text-ink' : ''}`}
          >
            <span className={`h-2.5 w-2.5 rounded-sm ${FIT_STYLE[f].bar}`} />
            {counts[f]} {FIT_STYLE[f].label.toLowerCase()}
          </button>
        ))}
        {pending > 0 && <span>{pending} waiting</span>}
        {errors > 0 && <span>{errors} failed</span>}
      </div>
    </div>
  )
}
