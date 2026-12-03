import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api, ApiError, exportUrl, type Batch, type Fit, type GrantRow } from '../api'
import { TriageStrip, type Filter } from '../components/TriageStrip'
import { Button, FIT_STYLE, FitBadge, Notice, Spinner, formatDate } from '../components/ui'

const PROFILE_LABEL: Record<string, string> = { 'ardook-data': 'Ardook Data', ardook: 'Ardook' }
const FIT_ORDER: Record<string, number> = { High: 0, Moderate: 1, Low: 2 }
const WORKERS = 4 // grants screened at once; each asks the model six questions

type Phase = 'idle' | 'replaying' | 'screening' | 'offline' | 'finished'

const fitOf = (g: GrantRow): Fit | null => g.staff_fit ?? g.result?.fit ?? null

function parseDeadline(s: string | undefined): number {
  if (!s) return Infinity
  const t = Date.parse(s)
  return Number.isNaN(t) ? Infinity : t
}

/** Screens the batch's waiting grants: first any already-known answers, then live on the model server. */
function useRunner(batchId: number, reload: () => Promise<Batch | undefined>) {
  const [phase, setPhase] = useState<Phase>('idle')
  const [message, setMessage] = useState('')
  const abort = useRef<AbortController | null>(null)

  const run = useCallback(async () => {
    abort.current?.abort()
    const controller = new AbortController()
    abort.current = controller
    setMessage('')
    try {
      setPhase('replaying')
      const cached = await api.screenCached(batchId)
      await reload()
      if (cached.remaining === 0) return setPhase('finished')

      const status = await api.status(true)
      if (!status.online) {
        setMessage(status.error ?? 'The model server is off.')
        return setPhase('offline')
      }
      setPhase('screening')
      let offline = ''
      const worker = async () => {
        while (!controller.signal.aborted && !offline) {
          try {
            const r = await api.screenNext(batchId, controller.signal)
            if (r.done) return
            reload()
          } catch (e) {
            if (controller.signal.aborted) return
            if (e instanceof ApiError && e.status === 503) {
              offline = e.message
              return
            }
            throw e
          }
        }
      }
      await Promise.all(Array.from({ length: WORKERS }, worker))
      const latest = await reload()
      if (offline) {
        setMessage(offline)
        setPhase('offline')
      } else if (!controller.signal.aborted) {
        const stillRunning = latest?.grants.some((g) => g.status === 'running')
        setPhase(stillRunning ? 'screening' : 'finished')
      }
    } catch (e) {
      if (!controller.signal.aborted) {
        setMessage(e instanceof Error ? e.message : 'Screening stopped')
        setPhase('offline')
      }
    }
  }, [batchId, reload])

  useEffect(() => () => abort.current?.abort(), [])
  return { phase, message, run }
}

export default function BatchPage() {
  const { id } = useParams()
  const batchId = Number(id)
  const navigate = useNavigate()
  const [batch, setBatch] = useState<Batch | null>(null)
  const [error, setError] = useState('')
  const [filter, setFilter] = useState<Filter>('all')
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState<'fit' | 'list'>('fit')
  const [open, setOpen] = useState<number | null>(null)
  const [renaming, setRenaming] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const started = useRef(false)

  const reload = useCallback(async () => {
    try {
      const b = await api.batch(batchId)
      setBatch(b)
      return b
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not load the screening')
    }
  }, [batchId])

  const runner = useRunner(batchId, reload)

  useEffect(() => {
    reload().then((b) => {
      if (b && !started.current && b.grants.some((g) => g.status === 'pending')) {
        started.current = true
        runner.run()
      }
    })
  }, [reload]) // eslint-disable-line react-hooks/exhaustive-deps

  // Another tab may be screening this batch: keep the view fresh while grants are in progress.
  const inProgress = batch?.grants.some((g) => g.status === 'running') ?? false
  useEffect(() => {
    if (!inProgress || runner.phase === 'screening') return
    const t = setInterval(reload, 4000)
    return () => clearInterval(t)
  }, [inProgress, runner.phase, reload])

  const counts = useMemo(() => {
    const c = { High: 0, Moderate: 0, Low: 0 } as Record<Fit, number>
    let pending = 0
    let errors = 0
    for (const g of batch?.grants ?? []) {
      const f = g.status === 'done' ? fitOf(g) : null
      if (f) c[f]++
      else if (g.status === 'error') errors++
      else pending++
    }
    return { c, pending, errors }
  }, [batch])

  const rows = useMemo(() => {
    let list = batch?.grants ?? []
    if (filter !== 'all') list = list.filter((g) => g.status === 'done' && fitOf(g) === filter)
    const q = query.trim().toLowerCase()
    if (q) list = list.filter((g) => Object.values(g.fields).some((v) => v.toLowerCase().includes(q)))
    if (sort === 'fit') {
      list = [...list].sort((a, b) => {
        const fa = a.status === 'done' ? FIT_ORDER[fitOf(a) ?? ''] ?? 3 : 4
        const fb = b.status === 'done' ? FIT_ORDER[fitOf(b) ?? ''] ?? 3 : 4
        const ea = a.result?.eligibility === 'Not a lead' ? 1 : 0
        const eb = b.result?.eligibility === 'Not a lead' ? 1 : 0
        return fa - fb || ea - eb || parseDeadline(a.fields.Deadline) - parseDeadline(b.fields.Deadline) || a.position - b.position
      })
    }
    return list
  }, [batch, filter, query, sort])

  if (error) return <Notice tone="error">{error}</Notice>
  if (!batch)
    return (
      <div className="py-16 text-center text-ink-soft">
        <Spinner className="mx-auto h-6 w-6" />
      </div>
    )

  const busy = runner.phase === 'replaying' || runner.phase === 'screening'

  async function rename(name: string) {
    setRenaming(false)
    if (name.trim() && name.trim() !== batch!.name) {
      await api.renameBatch(batchId, name.trim())
      reload()
    }
  }

  return (
    <div className="space-y-6">
      <div className="text-sm">
        <Link to="/" className="text-ink-soft hover:text-ink">
          Screenings
        </Link>
      </div>

      <header className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          {renaming ? (
            <input
              autoFocus
              defaultValue={batch.name}
              onBlur={(e) => rename(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') rename((e.target as HTMLInputElement).value)
                if (e.key === 'Escape') setRenaming(false)
              }}
              className="w-full rounded-md border border-ink bg-white px-2 py-1 text-2xl font-semibold"
            />
          ) : (
            <h1 className="text-2xl font-semibold tracking-tight">
              {batch.name}{' '}
              <button
                type="button"
                onClick={() => setRenaming(true)}
                className="align-middle text-sm font-normal text-ink-faint hover:text-ink"
              >
                Rename
              </button>
            </h1>
          )}
          <p className="mt-1 text-ink-soft">
            {batch.total} grants screened for <strong className="font-semibold text-ink">{PROFILE_LABEL[batch.profile]}</strong>,{' '}
            {formatDate(batch.created_at)}
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <a href={exportUrl(batchId, 'xlsx')} className="rounded-md bg-ink px-3.5 py-2 text-sm font-medium text-white hover:bg-ink/90">
            Download Excel
          </a>
          <a href={exportUrl(batchId, 'csv')} className="rounded-md border border-line bg-white px-3.5 py-2 text-sm font-medium hover:border-ink-faint">
            CSV
          </a>
          {confirmDelete ? (
            <Button
              variant="danger"
              onClick={async () => {
                await api.deleteBatch(batchId)
                navigate('/')
              }}
            >
              Confirm delete
            </Button>
          ) : (
            <Button variant="quiet" onClick={() => setConfirmDelete(true)}>
              Delete
            </Button>
          )}
        </div>
      </header>

      <TriageStrip counts={counts.c} pending={counts.pending} errors={counts.errors} active={filter} onSelect={setFilter} />

      <RunnerStatus
        phase={runner.phase}
        message={runner.message}
        pending={counts.pending}
        errors={counts.errors}
        total={batch.total}
        onRun={runner.run}
        onRetry={async () => {
          await api.retryFailed(batchId)
          await reload()
          runner.run()
        }}
      />

      <div className="flex flex-wrap items-center gap-3">
        <input
          type="search"
          placeholder="Search grants"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          className="w-64 max-w-full rounded-md border border-line bg-white px-3 py-2 text-sm outline-none focus:border-ink"
        />
        <label className="flex items-center gap-2 text-sm text-ink-soft">
          Order
          <select
            value={sort}
            onChange={(e) => setSort(e.target.value as 'fit' | 'list')}
            className="rounded-md border border-line bg-white px-2 py-2 text-sm text-ink"
          >
            <option value="fit">Best fit first</option>
            <option value="list">As uploaded</option>
          </select>
        </label>
        {filter !== 'all' && (
          <button type="button" onClick={() => setFilter('all')} className="text-sm font-medium underline">
            Show all grants
          </button>
        )}
        <span className="ml-auto text-sm text-ink-soft">{rows.length} shown</span>
      </div>

      <ul className="divide-y divide-line overflow-hidden rounded-lg border border-line bg-white">
        {rows.map((g) => (
          <GrantItem
            key={g.id}
            grant={g}
            profileLabel={PROFILE_LABEL[batch.profile]}
            open={open === g.id}
            onToggle={() => setOpen(open === g.id ? null : g.id)}
            onChanged={reload}
            onRescreen={async () => {
              await api.rescreen(g.id)
              await reload()
              if (!busy) runner.run()
            }}
          />
        ))}
        {rows.length === 0 && <li className="px-5 py-10 text-center text-ink-soft">No grants match.</li>}
      </ul>
    </div>
  )
}

function RunnerStatus(props: {
  phase: Phase
  message: string
  pending: number
  errors: number
  total: number
  onRun: () => void
  onRetry: () => void
}) {
  const { phase, message, pending, errors, total, onRun, onRetry } = props
  if (phase === 'replaying' || phase === 'screening') {
    return (
      <div className="flex items-center gap-3 rounded-md border border-line bg-white px-4 py-3 text-sm">
        <Spinner className="h-4 w-4 text-apricot-deep" />
        <span>
          {phase === 'replaying'
            ? 'Checking for grants screened before…'
            : `Screening: ${total - pending - errors} of ${total} done. Each grant takes about half a minute; you can leave this page and come back.`}
        </span>
      </div>
    )
  }
  if (phase === 'offline' && pending > 0) {
    return (
      <Notice tone="warn">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <strong className="font-semibold">{pending} grants are waiting for the model server.</strong>{' '}
            {message.replace(/^Model server problem: /, '')}{' '}
            <Link to="/settings" className="font-medium underline">
              How to start it
            </Link>
          </div>
          <Button variant="secondary" onClick={onRun}>
            Try again
          </Button>
        </div>
      </Notice>
    )
  }
  if (errors > 0) {
    return (
      <Notice tone="error">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <span>{errors} grants could not be screened. Open one to see why.</span>
          <Button variant="secondary" onClick={onRetry}>
            Retry failed grants
          </Button>
        </div>
      </Notice>
    )
  }
  if (pending > 0) {
    return (
      <div className="flex items-center justify-between rounded-md border border-line bg-white px-4 py-3 text-sm">
        <span>{pending} grants are waiting to be screened.</span>
        <Button variant="primary" onClick={onRun}>
          Screen them
        </Button>
      </div>
    )
  }
  return null
}

function GrantItem(props: {
  grant: GrantRow
  profileLabel: string
  open: boolean
  onToggle: () => void
  onChanged: () => void
  onRescreen: () => void
}) {
  const { grant: g, open, onToggle } = props
  const fit = fitOf(g)
  const r = g.result
  return (
    <li>
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        className="grid w-full grid-cols-[88px_1fr] items-start gap-x-4 gap-y-1 px-5 py-3.5 text-left hover:bg-paper/60 md:grid-cols-[88px_1fr_150px_130px]"
      >
        <span className="pt-0.5">
          {g.status === 'done' && fit ? (
            <FitBadge fit={fit} corrected={Boolean(g.staff_fit)} />
          ) : g.status === 'error' ? (
            <span className="text-xs font-semibold text-low-ink">Failed</span>
          ) : g.status === 'running' ? (
            <span className="inline-flex items-center gap-1.5 text-xs text-ink-soft">
              <Spinner className="h-3 w-3" /> Screening
            </span>
          ) : (
            <span className="text-xs text-ink-faint">Waiting</span>
          )}
        </span>
        <span className="min-w-0">
          <span className="block font-medium">{g.program}</span>
          {r && <span className="mt-0.5 line-clamp-2 block text-sm text-ink-soft">{r.why}</span>}
          {g.status === 'error' && <span className="mt-0.5 block text-sm text-low-ink">{g.error}</span>}
        </span>
        <span className="col-start-2 text-sm md:col-start-auto">
          {r && (
            <span
              className={
                r.eligibility === 'Not a lead'
                  ? 'text-low-ink'
                  : r.eligibility === 'Conditional lead'
                    ? 'text-moderate-ink'
                    : 'text-high-ink'
              }
            >
              {r.eligibility === 'Not a lead' ? 'Ruled out' : r.eligibility === 'Conditional lead' ? 'Check first' : 'Eligible'}
            </span>
          )}
          {g.closed && <span className="ml-2 text-ink-faint">closed</span>}
        </span>
        <span className="col-start-2 text-sm text-ink-soft md:col-start-auto">{g.fields.Deadline}</span>
      </button>
      {open && <GrantDetails {...props} />}
    </li>
  )
}

function GrantDetails({ grant: g, profileLabel, onChanged, onRescreen }: Parameters<typeof GrantItem>[0]) {
  const r = g.result
  const f = g.fields
  const extras = Object.entries(f).filter(
    ([k, v]) => v && !['Program', 'Type', 'Amount / Benefit', 'Deadline', 'Core Requirements', 'Official Source'].includes(k),
  )
  return (
    <div className="grid gap-8 border-t border-line bg-paper/50 px-5 py-6 md:grid-cols-[1.3fr_1fr]">
      <div className="space-y-5 text-sm">
        {r && (
          <>
            <section>
              <h3 className="mb-1 font-semibold">Why {r.fit === 'Low' ? 'it is a low fit' : `it is a ${r.fit.toLowerCase()} fit`}</h3>
              <p className="text-base leading-relaxed">{r.why}</p>
              {g.staff_fit && g.staff_fit !== r.fit && (
                <p className="mt-2 text-ink-soft">
                  Staff rated it {g.staff_fit}
                  {g.staff_note ? `: ${g.staff_note}` : '.'}
                </p>
              )}
            </section>
            <section>
              <h3 className="mb-1 font-semibold">Eligibility: {r.eligibility}</h3>
              <p className="text-ink-soft">{r.eligibility_why}</p>
            </section>
            {r.check && (
              <div className="rounded-md border border-apricot/50 bg-apricot-wash px-4 py-3">
                <h3 className="mb-1 font-semibold">Confirm before applying</h3>
                <ul className="list-disc space-y-0.5 pl-5">
                  {r.check.split('; ').map((c) => (
                    <li key={c}>{c}</li>
                  ))}
                </ul>
              </div>
            )}
            {r.notes && <p className="text-ink-soft">Notes: {r.notes}</p>}
            {r.evidence.length > 0 && (
              <section>
                <h3 className="mb-1 font-semibold">From the listing</h3>
                <ul className="space-y-1 text-ink-soft">
                  {r.evidence.slice(0, 8).map((e) => (
                    <li key={e} className={e.startsWith('✗') ? 'text-ink-faint line-through' : ''}>
                      {e.replace(/^[✓✗]\s*/, '')}
                    </li>
                  ))}
                </ul>
              </section>
            )}
            {r.examples.length > 0 && (
              <section>
                <h3 className="mb-1 font-semibold">Similar grants it compared with</h3>
                <ul className="space-y-1">
                  {r.examples.map((e, i) => (
                    <li key={i} className="flex items-center gap-2 text-ink-soft">
                      <span className={`h-2 w-2 shrink-0 rounded-sm ${FIT_STYLE[e.fit]?.bar ?? 'bg-line'}`} title={e.fit} />
                      <span className="truncate">{e.program}</span>
                      <span className="shrink-0 text-xs text-ink-faint">
                        {e.source === 'staff' ? 'staff rating' : e.source === 'synthetic' ? 'practice example' : 'Ardook rating'}
                      </span>
                    </li>
                  ))}
                </ul>
              </section>
            )}
          </>
        )}
        <section>
          <h3 className="mb-1 font-semibold">The grant</h3>
          <dl className="grid grid-cols-[120px_1fr] gap-x-3 gap-y-1 text-ink-soft">
            {f.Type && (
              <>
                <dt>Type</dt>
                <dd className="text-ink">{f.Type}</dd>
              </>
            )}
            {f['Amount / Benefit'] && (
              <>
                <dt>Amount</dt>
                <dd className="text-ink">{f['Amount / Benefit']}</dd>
              </>
            )}
            {f.Deadline && (
              <>
                <dt>Deadline</dt>
                <dd className="text-ink">{f.Deadline}</dd>
              </>
            )}
            {extras.map(([k, v]) => (
              <div key={k} className="contents">
                <dt>{k}</dt>
                <dd className="text-ink">{v}</dd>
              </div>
            ))}
          </dl>
          {f['Core Requirements'] && <p className="mt-2 whitespace-pre-line leading-relaxed">{f['Core Requirements']}</p>}
          {f['Official Source'] && /^https?:\/\//.test(f['Official Source']) && (
            <a href={f['Official Source']} target="_blank" rel="noreferrer" className="mt-2 inline-block font-medium underline">
              Open the official page
            </a>
          )}
        </section>
      </div>

      <aside className="space-y-6">
        {g.status === 'done' && <Correction grant={g} profileLabel={profileLabel} onChanged={onChanged} />}
        <div className="text-sm text-ink-soft">
          {r && (
            <p>
              {r.from_cache ? 'Rated from an earlier screening of the same grant.' : `Screened in ${r.seconds}s.`}
            </p>
          )}
          {(g.status === 'done' || g.status === 'error') && (
            <Button variant="quiet" className="-ml-3 mt-1" onClick={onRescreen}>
              Screen again
            </Button>
          )}
        </div>
      </aside>
    </div>
  )
}

function Correction({ grant: g, profileLabel, onChanged }: { grant: GrantRow; profileLabel: string; onChanged: () => void }) {
  const [fit, setFit] = useState<Fit>(g.staff_fit ?? g.result!.fit)
  const [note, setNote] = useState(g.staff_note ?? '')
  const [saving, setSaving] = useState(false)
  const [saved, setSaved] = useState(false)
  const changed = fit !== (g.staff_fit ?? g.result!.fit) || note !== (g.staff_note ?? '')

  async function save() {
    setSaving(true)
    await api.correct(g.id, fit, note)
    setSaving(false)
    setSaved(true)
    onChanged()
  }

  return (
    <div className="rounded-lg border border-line bg-white p-4">
      <h3 className="font-semibold">Your rating</h3>
      <p className="mt-1 text-sm text-ink-soft">
        Disagree with the screener? Your rating is shown instead, and future {profileLabel} screenings use it as an
        example.
      </p>
      <div className="mt-3 grid grid-cols-3 gap-1 rounded-md bg-paper p-1" role="radiogroup" aria-label="Fit">
        {(['High', 'Moderate', 'Low'] as Fit[]).map((f) => (
          <button
            key={f}
            type="button"
            role="radio"
            aria-checked={fit === f}
            onClick={() => {
              setFit(f)
              setSaved(false)
            }}
            className={`rounded px-2 py-1.5 text-sm font-medium ${fit === f ? `${FIT_STYLE[f].badge} ring-1 ring-current` : 'text-ink-soft hover:text-ink'}`}
          >
            {f}
          </button>
        ))}
      </div>
      <textarea
        rows={2}
        placeholder="Why? (optional, helps the screener learn)"
        value={note}
        onChange={(e) => {
          setNote(e.target.value)
          setSaved(false)
        }}
        className="mt-3 w-full rounded-md border border-line px-3 py-2 text-sm outline-none focus:border-ink"
      />
      <div className="mt-3 flex items-center gap-3">
        <Button variant="primary" disabled={!changed || saving} onClick={save}>
          {saving ? 'Saving…' : 'Save rating'}
        </Button>
        {saved && !changed && <span className="text-sm text-high-ink">Saved</span>}
        {g.staff_fit && (
          <button
            type="button"
            className="ml-auto text-sm text-ink-soft underline hover:text-ink"
            onClick={async () => {
              await api.uncorrect(g.id)
              setFit(g.result!.fit)
              setNote('')
              onChanged()
            }}
          >
            Remove my rating
          </button>
        )}
      </div>
    </div>
  )
}
