import { useState, type FormEvent } from 'react'
import { api } from '../api'
import { Button, Notice } from '../components/ui'

export default function Login({ onLogin }: { onLogin: (user: string) => void }) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function submit(e: FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError('')
    try {
      const r = await api.login(username, password)
      onLogin(r.user)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sign-in failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="grid min-h-screen md:grid-cols-[1.1fr_1fr]">
      <section className="flex flex-col justify-between bg-ink p-8 text-white md:p-12">
        <div className="flex items-center gap-2.5 font-semibold">
          <img src="/favicon.svg" alt="" className="h-8 w-8" />
          Ardook Grant Screener
        </div>
        <div className="my-12 max-w-md">
          <div className="mb-8 space-y-2" aria-hidden>
            <div className="h-5 w-[78%] rounded bg-high" />
            <div className="h-5 w-[52%] rounded bg-moderate" />
            <div className="h-5 w-[30%] rounded bg-low" />
          </div>
          <h1 className="text-3xl font-semibold leading-tight tracking-tight md:text-4xl">
            Upload a list of grants. See which ones are worth applying to.
          </h1>
          <p className="mt-4 text-white/70">
            Each grant is checked against Ardook's eligibility and rated High, Moderate or Low fit, with the
            reason and anything to confirm before applying.
          </p>
        </div>
        <p className="text-xs text-white/45">Built by SCU CSEN 166 Team A4 for Ardook.</p>
      </section>

      <section className="flex items-center justify-center p-8">
        <form onSubmit={submit} className="w-full max-w-sm space-y-5">
          <h2 className="text-xl font-semibold">Sign in</h2>
          <label className="block">
            <span className="mb-1.5 block text-sm font-medium text-ink-soft">Username</span>
            <input
              autoFocus
              autoComplete="username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              className="w-full rounded-md border border-line bg-white px-3 py-2.5 outline-none focus:border-ink"
            />
          </label>
          <label className="block">
            <span className="mb-1.5 block text-sm font-medium text-ink-soft">Password</span>
            <input
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded-md border border-line bg-white px-3 py-2.5 outline-none focus:border-ink"
            />
          </label>
          {error && <Notice tone="error">{error}</Notice>}
          <Button variant="primary" type="submit" disabled={busy || !username || !password} className="w-full py-2.5">
            {busy ? 'Signing in…' : 'Sign in'}
          </Button>
        </form>
      </section>
    </div>
  )
}
