export type Mode = 'bm25' | 'vector' | 'hybrid'
export type Query = { query: string; mode: Mode; top_k: number; rerank: boolean }
export type Chunk = {
  id: string; document_id: string; name: string; ordinal: number; section: string | null
  page: number | null; text: string; score: number; retrieval_score: number; reranker_score: number | null
}
export type SearchResult = Query & { hits: Chunk[]; latency_ms: number }
export type Comparison = SearchResult & { strategy: string; label: string }
export type Claim = { text: string; source: number; quote: string; chunk_id: string; support_check: string }
export type Answer = SearchResult & {
  answer: string; claims: Claim[]; abstained: boolean; provider: string; fallback: boolean; e2e_ms: number
  audit: { proposed_claims: number; citation_validity: number | null; unsupported_claims: number; support_method: string }
}
export type Document = {
  id: string; name: string; digest: string; created_at: string; size_bytes: number
  chunk_count: number; chunk_words: number; chunk_overlap: number
}
export type Job = { id: string; status: 'queued' | 'running' | 'completed' | 'failed'; error: string | null }
export type Settings = {
  public_demo: boolean; provider: string; model: string; judge: string; embedding_model: string
  rerank_model: string; device: string; chunk_words: number; chunk_overlap: number; max_top_k: number
  max_upload_bytes: number; max_documents: number; max_chunks: number; rate_per_minute: number
  candidate_limit: number; vector_store: string; timeout: number
}
export type ReportSummary = {
  id: string; dataset: string; queries: number; top_k?: number; created_at: string | null
  type: 'benchmark' | 'evaluation'; unit?: 'document' | 'passage'; judge_status?: string
}
export type Overview = { documents: number; chunks: number; live_latency_ms: number | null; live_samples: number; reports: ReportSummary[]; suggestions: string[] }
export type Ragas = { scores: Record<string, number | null>; scored_queries: Record<string, number>; input_queries: number; judge_model: string }
export type Evaluation = {
  offline: { reference_token_f1: number | null; citation_validity: number | null; unsupported_claims: number | null; abstained: number | null }
  ragas: Ragas | null; judge_status: string; dataset: string
  rows: { question_id: string; reference_token_f1: number | null; citation_validity: number | null; unsupported_claims: number; abstained: boolean }[]
}
export type Metric = 'precision' | 'recall' | 'mrr' | 'ndcg' | 'retrieval_ms' | 'retrieval_ms_p50' | 'retrieval_ms_p95'
export type Strategy = Record<Metric, number | null> & {
  strategy: string; label: string; e2e_ms: number | null; e2e_ms_p50: number | null; e2e_ms_p95: number | null
  stage_rss_max_mib: number; reference_token_f1: number | null; citation_validity: number | null
  input_tokens: number | null; output_tokens: number | null; evaluation: Evaluation | null
}
export type Report = {
  dataset: string; unit: 'document' | 'passage'; documents: number; chunks: number; queries: number
  judged_queries: number; top_k: number; created_at: string; strategies: Strategy[]
  environment: Record<string, string | number | null>; resources: { warm_rss_mib: number; peak_rss_mib: number }
  optimization: { passages: number; trials: number; encode_batch_ms: number; encode_individual_ms: number; warm_cache_lookup_ms: number } | null
  rows: Record<string, { question_id: string; ranking: string[]; recall: number | null; retrieval_ms: number }[]>
}
const BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, '') ?? ''

export class APIError extends Error {
  status: number
  constructor(status: number, message: string) { super(message); this.status = status }
}

function headersFor(init: RequestInit, key: string): Headers {
  const headers = new Headers(init.headers)
  if (key) headers.set('Authorization', `Bearer ${key}`)
  if (typeof init.body === 'string') headers.set('Content-Type', 'application/json')
  return headers
}

async function responseFor(path: string, init: RequestInit, key: string): Promise<Response> {
  const response = await fetch(`${BASE}/api/v1${path}`, { ...init, headers: headersFor(init, key) })
  if (response.ok) return response
  const data = await response.json().catch(() => null)
  const message = typeof data?.detail === 'string' ? data.detail : data?.detail?.[0]?.msg
  throw new APIError(response.status, message ?? `The service returned HTTP ${response.status}.`)
}

export async function api<T>(path: string, init: RequestInit = {}, key = ''): Promise<T> {
  const response = await responseFor(path, init, key)
  return response.json()
}

export async function getFile(path: string, filename: string, key: string) {
  const response = await responseFor(path, {}, key)
  const url = URL.createObjectURL(await response.blob())
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  anchor.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export async function streamAnswer(
  query: Query, key: string, onStage: (stage: string) => void, signal?: AbortSignal,
): Promise<Answer> {
  const response = await responseFor('/answer/stream', { method: 'POST', body: JSON.stringify(query), signal }, key)
  if (!response.body) throw new Error('The answer stream is unavailable.')
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += value
      let index = buffer.indexOf('\n\n')
      while (index !== -1) {
        const event = buffer.slice(0, index)
        buffer = buffer.slice(index + 2)
        const [type, payload] = event.split('\n')
        const data = JSON.parse(payload.slice(6))
        if (type === 'event: status') onStage(data.stage)
        else if (type === 'event: result') return data
        else if (type === 'event: failure') throw new Error(data.detail)
        index = buffer.indexOf('\n\n')
      }
    }
  } finally {
    void reader.cancel()
  }
  throw new Error('The service closed the answer stream. Try again.')
}

export async function waitJob(id: string, key: string, signal?: AbortSignal): Promise<Job> {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    if (signal?.aborted) throw new DOMException('Cancelled', 'AbortError')
    const job = await api<Job>(`/jobs/${id}`, { signal }, key)
    if (job.status === 'completed') return job
    if (job.status === 'failed') throw new Error(job.error ?? 'The job failed.')
    await new Promise(resolve => setTimeout(resolve, attempt < 2 ? 600 : 2200))
  }
  throw new Error('The job is still running. Refresh the report or document list shortly.')
}

export const titleFor = (id: string) => {
  if (id === 'ops-handbook' || id === 'Ops handbook') return 'Ops handbook'
  if (id === 'scifact-test-60') return 'SciFact test subset'
  return id
}
export const percent = (value: number | null | undefined) => value == null ? '—' : `${(value * 100).toFixed(1)}%`
export const millis = (value: number | null | undefined) => value == null ? '—' : `${value.toFixed(1)} ms`
export const fixed = (value: number | null | undefined, decimals = 3) => value == null ? '—' : value.toFixed(decimals)
export const displayDate = (value: string | null) => value ? new Intl.DateTimeFormat(undefined, { dateStyle: 'medium' }).format(new Date(value)) : '—'
export const message = (error: unknown) => error instanceof Error ? error.message : 'The request failed.'
export const post = (body: object): RequestInit => ({ method: 'POST', body: JSON.stringify(body) })
