export type Fit = 'High' | 'Moderate' | 'Low'
export type Eligibility = 'Lead' | 'Conditional lead' | 'Not a lead'

export interface BatchSummary {
  id: number
  name: string
  profile: string
  filename: string | null
  created_at: string
  total: number
  done: number
  errors: number
  high: number
  moderate: number
  low: number
}

export interface Result {
  fit: Fit
  eligibility: Eligibility
  why: string
  eligibility_why: string
  check: string
  notes: string
  needs_review: boolean
  judge_fit: Fit | null
  judge_reason: string
  checklist_fit: Fit
  theme_areas: string
  location: string
  evidence: string[]
  examples: { program: string; fit: Fit; source: string }[]
  from_cache: boolean
  seconds: number
}

export interface GrantRow {
  id: number
  position: number
  program: string
  fields: Record<string, string>
  closed: boolean
  status: 'pending' | 'running' | 'done' | 'error'
  error: string | null
  result: Result | null
  staff_fit: Fit | null
  staff_note: string | null
}

export interface Batch extends BatchSummary {
  grants: GrantRow[]
}

export interface ParsedUpload {
  grants: { program: string; fields: Record<string, string>; text: string; closed: boolean }[]
  columns: Record<string, string>
  extra_columns: string[]
  ignored_columns: string[]
  warnings: string[]
}

export interface ServerStatus {
  online: boolean
  configured: boolean
  error: string | null
  model: string
  url: string | null
}

export interface Profile {
  id: string
  label: string
  blurb: string
  examples: number
  corrections: number
}

export interface SettingsData {
  model_url: string
  model_name: string
  has_key: boolean
  key_hint: string
}

export interface CorrectionRow {
  id: number
  profile: string
  program: string
  fit: Fit
  note: string
  created_at: string
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

let onUnauthorized: () => void = () => {}
export function setUnauthorizedHandler(fn: () => void) {
  onUnauthorized = fn
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  if (init.body && !(init.body instanceof FormData)) headers.set('Content-Type', 'application/json')
  const res = await fetch(path, { ...init, headers, credentials: 'same-origin' })
  if (!res.ok) {
    let message = `Request failed (${res.status})`
    try {
      const body = await res.json()
      if (typeof body.detail === 'string') message = body.detail
      else if (Array.isArray(body.detail)) message = body.detail.map((d: { msg: string }) => d.msg).join('; ')
    } catch {
      /* not JSON */
    }
    if (res.status === 401 && path !== '/api/login') onUnauthorized()
    throw new ApiError(res.status, message)
  }
  return res.json() as Promise<T>
}

const json = (body: unknown) => JSON.stringify(body)

export const api = {
  me: () => request<{ user: string }>('/api/me'),
  login: (username: string, password: string) =>
    request<{ user: string }>('/api/login', { method: 'POST', body: json({ username, password }) }),
  logout: () => request('/api/logout', { method: 'POST' }),

  status: (refresh = false) => request<ServerStatus>(`/api/status${refresh ? '?refresh=1' : ''}`),
  settings: () => request<SettingsData>('/api/settings'),
  saveSettings: (body: Partial<{ model_url: string; model_key: string; model_name: string }>) =>
    request<SettingsData>('/api/settings', { method: 'PUT', body: json(body) }),
  profiles: () => request<Profile[]>('/api/profiles'),

  parse: (file: File) => {
    const form = new FormData()
    form.append('file', file)
    return request<ParsedUpload>('/api/parse', { method: 'POST', body: form })
  },
  createBatch: (body: {
    name: string
    profile: string
    filename?: string
    grants: { fields: Record<string, string>; closed: boolean }[]
  }) => request<{ id: number }>('/api/batches', { method: 'POST', body: json(body) }),
  batches: () => request<BatchSummary[]>('/api/batches'),
  batch: (id: number) => request<Batch>(`/api/batches/${id}`),
  renameBatch: (id: number, name: string) =>
    request(`/api/batches/${id}`, { method: 'PATCH', body: json({ name }) }),
  deleteBatch: (id: number) => request(`/api/batches/${id}`, { method: 'DELETE' }),

  screenCached: (id: number) =>
    request<{ screened: number; remaining: number }>(`/api/batches/${id}/cached`, { method: 'POST' }),
  screenNext: (id: number, signal?: AbortSignal) =>
    request<{ done: boolean; grant_id?: number; status?: string }>(`/api/batches/${id}/next`, {
      method: 'POST',
      signal,
    }),
  retryFailed: (id: number) => request<{ requeued: number }>(`/api/batches/${id}/retry`, { method: 'POST' }),
  rescreen: (grantId: number) => request(`/api/grants/${grantId}/rescreen`, { method: 'POST' }),

  correct: (grantId: number, fit: Fit, note: string) =>
    request(`/api/grants/${grantId}/correction`, { method: 'PUT', body: json({ fit, note }) }),
  uncorrect: (grantId: number) => request(`/api/grants/${grantId}/correction`, { method: 'DELETE' }),
  corrections: () => request<CorrectionRow[]>('/api/corrections'),
  deleteCorrection: (id: number) => request(`/api/corrections/${id}`, { method: 'DELETE' }),
}

export const exportUrl = (id: number, format: 'xlsx' | 'csv') => `/api/batches/${id}/export?format=${format}`
export const TEMPLATE_URL = '/api/template.csv'
