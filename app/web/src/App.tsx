import { useCallback, useEffect, useState } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import { api, setUnauthorizedHandler } from './api'
import { Layout } from './components/Layout'
import { Spinner } from './components/ui'
import BatchPage from './pages/Batch'
import Home from './pages/Home'
import Login from './pages/Login'
import NewScreening from './pages/NewScreening'
import SettingsPage from './pages/Settings'

export default function App() {
  const [user, setUser] = useState<string | null | undefined>(undefined)

  useEffect(() => {
    setUnauthorizedHandler(() => setUser(null))
    api
      .me()
      .then((r) => setUser(r.user))
      .catch(() => setUser(null))
  }, [])

  const logout = useCallback(async () => {
    await api.logout().catch(() => {})
    setUser(null)
  }, [])

  if (user === undefined) {
    return (
      <div className="flex min-h-screen items-center justify-center text-ink-soft">
        <Spinner className="h-6 w-6" />
      </div>
    )
  }
  if (user === null) return <Login onLogin={setUser} />

  return (
    <Layout onLogout={logout}>
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/new" element={<NewScreening />} />
        <Route path="/batches/:id" element={<BatchPage />} />
        <Route path="/settings" element={<SettingsPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Layout>
  )
}
