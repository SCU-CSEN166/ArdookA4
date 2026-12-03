import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type BatchSummary } from '../api'
import { TriageStrip } from '../components/TriageStrip'
import { Notice, Spinner, formatDate } from '../components/ui'

const PROFILE_LABEL: Record<string, string> = { 'ardook-data': 'Ardook Data', ardook: 'Ardook' }

export default function Home() {
  const [batches, setBatches] = useState<BatchSummary[] | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    api.batches().then(setBatches).catch((e) => setError(e.message))
  }, [])

  return (
    <div>
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Screenings</h1>
          <p className="mt-1 text-ink-soft">Every grant list you have uploaded, newest first.</p>
        </div>
        <Link
          to="/new"
          className="rounded-md bg-apricot px-4 py-2.5 text-sm font-semibold text-ink hover:bg-apricot-deep hover:text-white"
        >
          Screen new grants
        </Link>
      </div>

      {error && <Notice tone="error">{error}</Notice>}
      {!batches && !error && (
        <div className="py-16 text-center text-ink-soft">
          <Spinner className="mx-auto h-6 w-6" />
        </div>
      )}

      {batches && batches.length === 0 && (
        <div className="rounded-lg border border-dashed border-line bg-white px-6 py-14 text-center">
          <h2 className="text-lg font-semibold">No screenings yet</h2>
          <p className="mx-auto mt-2 max-w-md text-ink-soft">
            Upload a spreadsheet of grants (the Grant Tracker works as is) and the screener rates each one for
            Ardook.
          </p>
          <Link
            to="/new"
            className="mt-6 inline-block rounded-md bg-apricot px-4 py-2.5 text-sm font-semibold text-ink hover:bg-apricot-deep hover:text-white"
          >
            Screen your first grants
          </Link>
        </div>
      )}

      {batches && batches.length > 0 && (
        <ul className="divide-y divide-line overflow-hidden rounded-lg border border-line bg-white">
          {batches.map((b) => {
            const pending = b.total - b.done - b.errors
            return (
              <li key={b.id}>
                <Link
                  to={`/batches/${b.id}`}
                  className="grid grid-cols-1 gap-3 px-5 py-4 hover:bg-paper/60 sm:grid-cols-[1fr_220px_150px] sm:items-center"
                >
                  <div className="min-w-0">
                    <div className="truncate font-semibold">{b.name}</div>
                    <div className="mt-0.5 text-sm text-ink-soft">
                      {formatDate(b.created_at)}, for {PROFILE_LABEL[b.profile] ?? b.profile}
                      {b.filename ? `, from ${b.filename}` : ''}
                    </div>
                  </div>
                  <TriageStrip
                    compact
                    counts={{ High: b.high, Moderate: b.moderate, Low: b.low }}
                    pending={pending}
                    errors={b.errors}
                  />
                  <div className="text-sm text-ink-soft sm:text-right">
                    {pending > 0 ? (
                      <span>
                        {b.done} of {b.total} screened
                      </span>
                    ) : (
                      <span>
                        <strong className="font-semibold text-high-ink">{b.high}</strong> high of {b.total}
                      </span>
                    )}
                  </div>
                </Link>
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}
