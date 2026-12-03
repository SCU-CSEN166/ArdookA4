import { useEffect, useRef, useState, type DragEvent, type FormEvent } from 'react'
import { useNavigate } from 'react-router-dom'
import { api, TEMPLATE_URL, type ParsedUpload, type Profile } from '../api'
import { Button, Notice, Spinner } from '../components/ui'

type Mode = 'file' | 'single'

const SINGLE_FIELDS: { key: string; label: string; hint?: string; long?: boolean; required?: boolean }[] = [
  { key: 'Program', label: 'Grant name', required: true },
  { key: 'Type', label: 'Type', hint: 'Grant, prize, accelerator, credits…' },
  { key: 'Amount / Benefit', label: 'Amount or benefit' },
  { key: 'Deadline', label: 'Deadline' },
  {
    key: 'Core Requirements',
    label: 'Requirements and description',
    hint: 'Paste who can apply, where, what it funds. The more of the listing, the better the rating.',
    long: true,
    required: true,
  },
  { key: 'Official Source', label: 'Link to the official page' },
]

function ProfilePicker({ profiles, value, onChange }: { profiles: Profile[]; value: string; onChange: (v: string) => void }) {
  return (
    <fieldset>
      <legend className="mb-2 text-sm font-medium text-ink-soft">Screen these grants for</legend>
      <div className="grid gap-2 sm:grid-cols-2">
        {profiles.map((p) => (
          <label
            key={p.id}
            className={`flex cursor-pointer gap-3 rounded-lg border bg-white p-4 ${
              value === p.id ? 'border-ink ring-1 ring-ink' : 'border-line hover:border-ink-faint'
            }`}
          >
            <input
              type="radio"
              name="profile"
              value={p.id}
              checked={value === p.id}
              onChange={() => onChange(p.id)}
              className="mt-1 accent-ink"
            />
            <span>
              <span className="block font-semibold">{p.label}</span>
              <span className="block text-sm text-ink-soft">{p.blurb}</span>
            </span>
          </label>
        ))}
      </div>
    </fieldset>
  )
}

export default function NewScreening() {
  const navigate = useNavigate()
  const [mode, setMode] = useState<Mode>('file')
  const [profiles, setProfiles] = useState<Profile[]>([])
  const [profile, setProfile] = useState('ardook-data')
  const [file, setFile] = useState<File | null>(null)
  const [parsed, setParsed] = useState<ParsedUpload | null>(null)
  const [name, setName] = useState('')
  const [single, setSingle] = useState<Record<string, string>>({})
  const [busy, setBusy] = useState<'' | 'parsing' | 'creating'>('')
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    api.profiles().then(setProfiles).catch((e) => setError(e.message))
  }, [])

  async function choose(f: File | undefined) {
    if (!f) return
    setFile(f)
    setParsed(null)
    setError('')
    setBusy('parsing')
    try {
      const p = await api.parse(f)
      setParsed(p)
      setName(f.name.replace(/(\.(csv|xlsx|xlsm|txt))+$/i, '').replace(/[_-]+/g, ' ').trim())
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not read the file')
      setFile(null)
    } finally {
      setBusy('')
    }
  }

  function onDrop(e: DragEvent) {
    e.preventDefault()
    setDragging(false)
    choose(e.dataTransfer.files?.[0])
  }

  async function start(e: FormEvent) {
    e.preventDefault()
    setError('')
    setBusy('creating')
    try {
      const body =
        mode === 'file'
          ? {
              name: name.trim() || file?.name || 'Grant list',
              profile,
              filename: file?.name,
              grants: parsed!.grants.map((g) => ({ fields: g.fields, closed: g.closed })),
            }
          : { name: single.Program?.trim() || 'Single grant', profile, grants: [{ fields: single, closed: false }] }
      const { id } = await api.createBatch(body)
      navigate(`/batches/${id}`)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not start the screening')
      setBusy('')
    }
  }

  const singleReady = Boolean(single.Program?.trim() && single['Core Requirements']?.trim())
  const ready = mode === 'file' ? Boolean(parsed) : singleReady

  return (
    <form onSubmit={start} className="mx-auto max-w-3xl space-y-8">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Screen new grants</h1>
        <p className="mt-1 text-ink-soft">Upload a spreadsheet of grants, or paste a single grant you found.</p>
      </div>

      <div className="inline-flex rounded-lg border border-line bg-white p-1" role="tablist">
        {(['file', 'single'] as Mode[]).map((m) => (
          <button
            key={m}
            type="button"
            role="tab"
            aria-selected={mode === m}
            onClick={() => setMode(m)}
            className={`rounded-md px-4 py-1.5 text-sm font-medium ${mode === m ? 'bg-ink text-white' : 'text-ink-soft hover:text-ink'}`}
          >
            {m === 'file' ? 'Upload a spreadsheet' : 'Paste one grant'}
          </button>
        ))}
      </div>

      {mode === 'file' ? (
        <section className="space-y-4">
          <div
            onDragOver={(e) => {
              e.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
            className={`rounded-lg border-2 border-dashed px-6 py-10 text-center transition-colors ${
              dragging ? 'border-apricot bg-apricot-wash' : 'border-line bg-white'
            }`}
          >
            <input
              ref={inputRef}
              type="file"
              accept=".csv,.xlsx,.xlsm,.txt"
              className="sr-only"
              onChange={(e) => choose(e.target.files?.[0])}
            />
            {busy === 'parsing' ? (
              <div className="flex items-center justify-center gap-2 text-ink-soft">
                <Spinner /> Reading {file?.name}…
              </div>
            ) : file && parsed ? (
              <div>
                <div className="font-semibold">{file.name}</div>
                <div className="mt-1 text-sm text-ink-soft">
                  {parsed.grants.length} grants found.{' '}
                  <button type="button" className="font-medium text-ink underline" onClick={() => inputRef.current?.click()}>
                    Choose a different file
                  </button>
                </div>
              </div>
            ) : (
              <div>
                <p className="font-medium">Drop a CSV or Excel file here</p>
                <p className="mt-1 text-sm text-ink-soft">
                  One grant per row. Ardook's Grant Tracker works as is.
                </p>
                <Button type="button" className="mt-4" onClick={() => inputRef.current?.click()}>
                  Choose file
                </Button>
              </div>
            )}
          </div>
          <p className="text-sm text-ink-soft">
            Columns are matched by name: Program, Type, Amount / Benefit, Deadline, Core Requirements and Official
            Source.{' '}
            <a href={TEMPLATE_URL} className="font-medium text-ink underline">
              Download a template
            </a>
            .
          </p>

          {parsed && (
            <div className="space-y-3">
              {parsed.warnings.map((w) => (
                <Notice key={w} tone="warn">
                  {w}
                </Notice>
              ))}
              <div className="overflow-hidden rounded-lg border border-line bg-white">
                <div className="flex flex-wrap justify-between gap-2 border-b border-line px-4 py-2.5 text-sm text-ink-soft">
                  <span>
                    Read: {Object.keys(parsed.columns).join(', ')}
                    {parsed.extra_columns.length > 0 && `, plus ${parsed.extra_columns.join(', ')}`}
                  </span>
                  {parsed.ignored_columns.length > 0 && (
                    <span title="Ratings and notes already in the sheet are not shown to the screener">
                      Not used: {parsed.ignored_columns.length} columns
                    </span>
                  )}
                </div>
                <div className="max-h-80 overflow-auto">
                  <table className="w-full text-left text-sm">
                    <thead className="sticky top-0 bg-paper text-ink-soft">
                      <tr>
                        <th className="px-4 py-2 font-medium">Grant</th>
                        <th className="px-4 py-2 font-medium">Amount</th>
                        <th className="px-4 py-2 font-medium">Deadline</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-line">
                      {parsed.grants.map((g, i) => (
                        <tr key={i}>
                          <td className="px-4 py-2">
                            {g.program}
                            {g.closed && <span className="ml-2 text-xs text-ink-faint">closed</span>}
                          </td>
                          <td className="px-4 py-2 text-ink-soft">{g.fields['Amount / Benefit']}</td>
                          <td className="whitespace-nowrap px-4 py-2 text-ink-soft">{g.fields.Deadline}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
              <label className="block">
                <span className="mb-1.5 block text-sm font-medium text-ink-soft">Name this screening</span>
                <input
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  className="w-full rounded-md border border-line bg-white px-3 py-2.5 outline-none focus:border-ink"
                />
              </label>
            </div>
          )}
        </section>
      ) : (
        <section className="space-y-4">
          {SINGLE_FIELDS.map((f) => (
            <label key={f.key} className="block">
              <span className="mb-1.5 block text-sm font-medium text-ink-soft">
                {f.label}
                {f.required && <span className="text-low"> *</span>}
              </span>
              {f.long ? (
                <textarea
                  rows={8}
                  value={single[f.key] ?? ''}
                  onChange={(e) => setSingle({ ...single, [f.key]: e.target.value })}
                  className="w-full rounded-md border border-line bg-white px-3 py-2.5 outline-none focus:border-ink"
                />
              ) : (
                <input
                  value={single[f.key] ?? ''}
                  onChange={(e) => setSingle({ ...single, [f.key]: e.target.value })}
                  className="w-full rounded-md border border-line bg-white px-3 py-2.5 outline-none focus:border-ink"
                />
              )}
              {f.hint && <span className="mt-1 block text-xs text-ink-faint">{f.hint}</span>}
            </label>
          ))}
        </section>
      )}

      {profiles.length > 0 && <ProfilePicker profiles={profiles} value={profile} onChange={setProfile} />}

      {error && <Notice tone="error">{error}</Notice>}

      <div className="flex items-center gap-3">
        <Button variant="primary" type="submit" disabled={!ready || busy !== ''} className="px-5 py-2.5">
          {busy === 'creating' ? (
            <>
              <Spinner /> Starting…
            </>
          ) : mode === 'file' ? (
            `Screen ${parsed ? parsed.grants.length : ''} grants`.replace('  ', ' ')
          ) : (
            'Screen this grant'
          )}
        </Button>
        <span className="text-sm text-ink-soft">Results are saved, so you can leave and come back.</span>
      </div>
    </form>
  )
}
