import type { ButtonHTMLAttributes, ReactNode } from 'react'
import type { Fit } from '../api'

type Variant = 'primary' | 'secondary' | 'quiet' | 'danger'

const VARIANTS: Record<Variant, string> = {
  primary: 'bg-apricot text-ink hover:bg-apricot-deep hover:text-white font-semibold',
  secondary: 'bg-white text-ink border border-line hover:border-ink-faint font-medium',
  quiet: 'text-ink-soft hover:text-ink hover:bg-white/70 font-medium',
  danger: 'bg-white text-low-ink border border-line hover:border-low hover:bg-low-wash font-medium',
}

export function Button({
  variant = 'secondary',
  className = '',
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant }) {
  return (
    <button
      className={`inline-flex items-center justify-center gap-2 rounded-md px-3.5 py-2 text-sm transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${VARIANTS[variant]} ${className}`}
      {...props}
    />
  )
}

export const FIT_STYLE: Record<Fit, { badge: string; bar: string; label: string }> = {
  High: { badge: 'bg-high-wash text-high-ink', bar: 'bg-high', label: 'High fit' },
  Moderate: { badge: 'bg-moderate-wash text-moderate-ink', bar: 'bg-moderate', label: 'Moderate fit' },
  Low: { badge: 'bg-low-wash text-low-ink', bar: 'bg-low', label: 'Low fit' },
}

export function FitBadge({ fit, corrected = false }: { fit: Fit; corrected?: boolean }) {
  return (
    <span
      className={`inline-flex items-center gap-1 whitespace-nowrap rounded px-2 py-0.5 text-xs font-semibold ${FIT_STYLE[fit].badge}`}
      title={corrected ? 'Rated by staff' : undefined}
    >
      {fit}
      {corrected && (
        <svg aria-label="rated by staff" viewBox="0 0 16 16" className="h-3 w-3 fill-current">
          <path d="M8 1.5a2.5 2.5 0 1 1 0 5 2.5 2.5 0 0 1 0-5ZM3 13c0-2.5 2.2-4.5 5-4.5s5 2 5 4.5v1H3v-1Z" />
        </svg>
      )}
    </span>
  )
}

export function Spinner({ className = 'h-4 w-4' }: { className?: string }) {
  return (
    <svg className={`animate-spin ${className}`} viewBox="0 0 24 24" fill="none" aria-hidden>
      <circle cx="12" cy="12" r="9" stroke="currentColor" strokeOpacity="0.25" strokeWidth="3" />
      <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
    </svg>
  )
}

export function Notice({ tone = 'info', children }: { tone?: 'info' | 'warn' | 'error'; children: ReactNode }) {
  const tones = {
    info: 'border-line bg-white text-ink-soft',
    warn: 'border-apricot/50 bg-apricot-wash text-ink',
    error: 'border-low/40 bg-low-wash text-low-ink',
  }
  return <div className={`rounded-md border px-4 py-3 text-sm ${tones[tone]}`}>{children}</div>
}

export function formatDate(iso: string) {
  return new Date(iso).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' })
}
