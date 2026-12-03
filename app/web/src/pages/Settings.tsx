import { useEffect, useState, type FormEvent } from 'react'
import { api, type CorrectionRow, type Profile, type ServerStatus, type SettingsData } from '../api'
import { Button, FitBadge, Notice, formatDate } from '../components/ui'

export default function SettingsPage() {
  const [settings, setSettings] = useState<SettingsData | null>(null)
  const [url, setUrl] = useState('')
  const [key, setKey] = useState('')
  const [model, setModel] = useState('')
  const [status, setStatus] = useState<ServerStatus | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [profiles, setProfiles] = useState<Profile[]>([])
  const [corrections, setCorrections] = useState<CorrectionRow[]>([])

  useEffect(() => {
    api.settings().then((s) => {
      setSettings(s)
      setUrl(s.model_url)
      setModel(s.model_name)
    })
    api.status(true).then(setStatus).catch(() => {})
    api.profiles().then(setProfiles).catch(() => {})
    api.corrections().then(setCorrections).catch(() => {})
  }, [])

  async function save(e: FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError('')
    try {
      const s = await api.saveSettings({ model_url: url, model_name: model, ...(key ? { model_key: key } : {}) })
      setSettings(s)
      setUrl(s.model_url)
      setKey('')
      setStatus(await api.status(true))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save')
    } finally {
      setBusy(false)
    }
  }

  async function test() {
    setBusy(true)
    setStatus(await api.status(true).catch(() => null))
    setBusy(false)
  }

  const labelOf = (id: string) => profiles.find((p) => p.id === id)?.label ?? id

  return (
    <div className="mx-auto max-w-3xl space-y-12">
      <section>
        <h1 className="text-2xl font-semibold tracking-tight">Settings</h1>
        <p className="mt-1 text-ink-soft">
          Grants are rated by Qwen3-32B running on a rented GPU. Start it when you want to screen new grants, then
          paste its address here. Grants screened before don't need it.
        </p>

        <div className="mt-6">
          {status && (
            <Notice tone={status.online ? 'info' : 'warn'}>
              {status.online ? (
                <span>
                  <span className="mr-2 inline-block h-2 w-2 rounded-full bg-high align-middle" />
                  Connected. The server is running {status.model}.
                </span>
              ) : (
                <span>
                  <strong className="font-semibold">Not connected.</strong> {status.error}
                </span>
              )}
            </Notice>
          )}
        </div>

        <form onSubmit={save} className="mt-6 space-y-4">
          <label className="block">
            <span className="mb-1.5 block text-sm font-medium text-ink-soft">Server address</span>
            <input
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="http://provider.example.com:31234/v1"
              className="w-full rounded-md border border-line bg-white px-3 py-2.5 outline-none focus:border-ink"
            />
          </label>
          <label className="block">
            <span className="mb-1.5 block text-sm font-medium text-ink-soft">
              Server key {settings?.has_key && <span className="text-ink-faint">(saved, ends in {settings.key_hint || '…'})</span>}
            </span>
            <input
              type="password"
              value={key}
              onChange={(e) => setKey(e.target.value)}
              placeholder={settings?.has_key ? 'Leave empty to keep the saved key' : 'Paste the key'}
              autoComplete="off"
              className="w-full rounded-md border border-line bg-white px-3 py-2.5 outline-none focus:border-ink"
            />
          </label>
          <label className="block">
            <span className="mb-1.5 block text-sm font-medium text-ink-soft">Model</span>
            <input
              value={model}
              onChange={(e) => setModel(e.target.value)}
              className="w-full rounded-md border border-line bg-white px-3 py-2.5 outline-none focus:border-ink"
            />
            <span className="mt-1 block text-xs text-ink-faint">
              Keep Qwen3-32B: the ratings were tested with it. On our GPU server it is Qwen/Qwen3-32B; on OpenRouter,
              qwen/qwen3-32b.
            </span>
          </label>
          {error && <Notice tone="error">{error}</Notice>}
          <div className="flex gap-2">
            <Button variant="primary" type="submit" disabled={busy}>
              Save and connect
            </Button>
            <Button type="button" onClick={test} disabled={busy}>
              Test connection
            </Button>
          </div>
        </form>

        <details className="mt-6 rounded-lg border border-line bg-white px-4 py-3 text-sm">
          <summary className="cursor-pointer font-medium">Use OpenRouter instead of the GPU server</summary>
          <p className="mt-3 text-ink-soft">
            OpenRouter runs Qwen3-32B for you, so there is no server to start or stop, and you pay per grant screened.
            Create a key at openrouter.ai (Keys), then enter:
          </p>
          <ul className="mt-2 list-disc space-y-1.5 pl-5 text-ink-soft">
            <li>
              Server address: <code className="rounded bg-paper px-1">https://openrouter.ai/api/v1</code>
            </li>
            <li>Server key: the OpenRouter key</li>
            <li>
              Model: <code className="rounded bg-paper px-1">qwen/qwen3-32b</code>
            </li>
          </ul>
        </details>

        <details className="mt-3 rounded-lg border border-line bg-white px-4 py-3 text-sm">
          <summary className="cursor-pointer font-medium">How to start the GPU server</summary>
          <ol className="mt-3 list-decimal space-y-1.5 pl-5 text-ink-soft">
            <li>
              In the project folder, run <code className="rounded bg-paper px-1">python deploy/akash/akash_llm.py up</code>, then{' '}
              <code className="rounded bg-paper px-1">lease</code> to rent the cheapest GPU.
            </li>
            <li>
              Run <code className="rounded bg-paper px-1">python deploy/akash/akash_llm.py wait</code>. When the model is ready it
              prints the address and saves the key as AKASH_LLM_KEY in the project's .env file.
            </li>
            <li>Paste both here and choose Save and connect. Waiting grants then screen when you open their screening.</li>
            <li>
              When you are done, <code className="rounded bg-paper px-1">python deploy/akash/akash_llm.py down</code> stops the
              rental (it also stops by itself after a few hours).
            </li>
          </ol>
        </details>
      </section>

      <section>
        <h2 className="text-lg font-semibold">What the screener has learned</h2>
        <p className="mt-1 text-ink-soft">
          Ratings the screener compares new grants against. Staff ratings you save on a grant are added here.
        </p>
        <div className="mt-4 grid gap-3 sm:grid-cols-2">
          {profiles.map((p) => (
            <div key={p.id} className="rounded-lg border border-line bg-white p-4">
              <div className="font-semibold">{p.label}</div>
              <div className="mt-1 text-sm text-ink-soft">
                {p.examples} rated examples, plus {p.corrections} staff {p.corrections === 1 ? 'rating' : 'ratings'}
              </div>
            </div>
          ))}
        </div>
        {corrections.length > 0 && (
          <ul className="mt-4 divide-y divide-line overflow-hidden rounded-lg border border-line bg-white text-sm">
            {corrections.map((c) => (
              <li key={c.id} className="flex items-center gap-3 px-4 py-2.5">
                <FitBadge fit={c.fit} />
                <span className="min-w-0 flex-1">
                  <span className="font-medium">{c.program}</span>
                  {c.note && <span className="text-ink-soft">: {c.note}</span>}
                </span>
                <span className="hidden text-ink-faint sm:inline">
                  {labelOf(c.profile)}, {formatDate(c.created_at)}
                </span>
                <button
                  type="button"
                  className="text-ink-soft underline hover:text-low-ink"
                  onClick={async () => {
                    await api.deleteCorrection(c.id)
                    setCorrections(corrections.filter((x) => x.id !== c.id))
                    api.profiles().then(setProfiles)
                  }}
                >
                  Remove
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  )
}
