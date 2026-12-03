import { useEffect, useState, type ReactNode } from 'react'
import { Link, NavLink } from 'react-router-dom'
import { api, type ServerStatus } from '../api'

export function useServerStatus(intervalMs = 30000) {
  const [status, setStatus] = useState<ServerStatus | null>(null)
  useEffect(() => {
    let alive = true
    const load = () => api.status().then((s) => alive && setStatus(s)).catch(() => {})
    load()
    const timer = setInterval(load, intervalMs)
    return () => {
      alive = false
      clearInterval(timer)
    }
  }, [intervalMs])
  return status
}

function ServerPill() {
  const status = useServerStatus()
  if (!status) return null
  const online = status.online
  return (
    <Link
      to="/settings"
      className="inline-flex items-center gap-2 rounded-full border border-white/15 px-3 py-1 text-xs text-white/80 hover:border-white/40 hover:text-white"
      title={online ? `Connected to ${status.model}` : status.error ?? 'Model server offline'}
    >
      <span className={`h-2 w-2 rounded-full ${online ? 'bg-[#5fd3b4]' : 'bg-white/35'}`} />
      {online ? 'Model server on' : 'Model server off'}
    </Link>
  )
}

const navClass = ({ isActive }: { isActive: boolean }) =>
  `rounded-md px-3 py-1.5 text-sm ${isActive ? 'bg-white/12 text-white' : 'text-white/70 hover:text-white'}`

export function Layout({ children, onLogout }: { children: ReactNode; onLogout: () => void }) {
  return (
    <div className="min-h-screen">
      <header className="bg-ink text-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-2 px-5 py-3">
          <Link to="/" className="flex items-center gap-2.5 font-semibold tracking-tight">
            <img src="/favicon.svg" alt="" className="h-7 w-7" />
            <span>Ardook Grant Screener</span>
          </Link>
          <nav className="flex items-center gap-1">
            <NavLink to="/" end className={navClass}>
              Screenings
            </NavLink>
            <NavLink to="/new" className={navClass}>
              New screening
            </NavLink>
            <NavLink to="/settings" className={navClass}>
              Settings
            </NavLink>
          </nav>
          <div className="ml-auto flex items-center gap-3">
            <ServerPill />
            <button type="button" onClick={onLogout} className="text-sm text-white/70 hover:text-white">
              Sign out
            </button>
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-5 py-8">{children}</main>
    </div>
  )
}
