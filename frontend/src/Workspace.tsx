import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import {
  Check, ChevronRight, CircleHelp, Clock3, Database, FileText, Fingerprint, Info, Layers3,
  LockKeyhole, RefreshCw, Search, ShieldCheck, Trash2, Upload,
} from 'lucide-react'
import { api, displayDate, message, millis, percent, post, streamAnswer, waitJob } from './api'
import type { Answer, Comparison, Document, Job, Mode, Query, Settings } from './api'
import { Loading, Notice, Passage, SearchForm, SectionHeader } from './components'

export function SearchPage({ mode, token, starter, defaults, settings, suggestions }: {
  mode: 'search' | 'comparison'; token: string; starter: string; defaults: Query; settings: Settings; suggestions: string[]
}) {
  const [query, setQuery] = useState({ ...defaults, query: starter })
  const [response, setResponse] = useState<Answer | null>(null)
  const [comparison, setComparison] = useState<Comparison[] | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [source, setSource] = useState<string | null>(null)
  const [request, setRequest] = useState<AbortController | null>(null)
  useEffect(() => () => request?.abort(), [request])
  const compare = mode === 'comparison'

  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusy(compare ? 'Comparing strategies…' : 'Retrieving passages…')
    setError('')
    setResponse(null)
    setComparison(null)
    setSource(null)
    const controller = new AbortController()
    setRequest(controller)
    try {
      if (compare) {
        setComparison(await api<Comparison[]>('/compare', { ...post(query), signal: controller.signal }, token))
      } else {
        setResponse(await streamAnswer(query, token, stage => {
          setBusy(stage === 'validating' ? 'Checking citations…' : 'Retrieving passages…')
        }, controller.signal))
      }
    } catch (error) { if (!controller.signal.aborted) setError(message(error)) }
    finally { if (!controller.signal.aborted) setBusy('') }
  }

  function openSource(id: string) {
    setSource(id)
    const element = document.getElementById(`chunk-${id}`) as HTMLDetailsElement | null
    if (element) {
      element.open = true
      element.scrollIntoView({ block: 'nearest' })
      element.querySelector('summary')?.focus()
    }
  }

  return <>
    <SectionHeader title={compare ? 'Retrieval Comparison' : 'Intelligent Search'}
      description={compare ? 'Run one query through each retrieval strategy and inspect the ranked passages.' :
        'Ask a question, read a grounded answer, and open the original cited passages.'} />
    <SearchForm value={query} change={setQuery} submit={run} maxK={settings.max_top_k} busy={Boolean(busy)} compare={compare} />
    {suggestions.length > 0 && <div className="suggestions">{suggestions.slice(0, 3).map(q =>
      <button key={q} type="button" onClick={() => setQuery({ ...query, query: q })}>{q}</button>)}</div>}
    {busy && <div className="panel busy-panel"><Loading>{busy}</Loading></div>}
    {error && <Notice error>{error}</Notice>}
    {!busy && !error && !response && !comparison && <div className="panel empty search-empty">
      {compare ? <Layers3 size={31} /> : <Search size={30} />}
      <h2>{compare ? 'Compare the rankings' : 'Search the collection'}</h2>
      <p>{compare ? 'Enter a query to see all four result lists side by side.' : 'Enter a question or select a sample to get started.'}</p>
    </div>}
    {response && <div className="answer-grid">
      <section className="panel answer-card">
        <div className="panel-header"><div><h2>Grounded answer</h2><p>{response.provider === 'extractive' ? 'Extractive' : response.provider} · {millis(response.e2e_ms)}</p></div><ShieldCheck size={22} className="accent" /></div>
        {response.abstained ? <div className="answer-text"><Notice>{response.answer}</Notice></div> : <div className="answer-text">
          {response.claims.map((claim, i) => <p key={`${claim.chunk_id}-${i}`}>{claim.text}{' '}
            <button className={source === claim.chunk_id ? 'inline-citation current' : 'inline-citation'}
              aria-label={`Open source ${claim.source}`} title={claim.quote} onClick={() => openSource(claim.chunk_id)}>{claim.source}</button>
          </p>)}
        </div>}
        {response.fallback && <div className="answer-text"><Notice>The generation provider was unavailable. The answer quotes the source directly.</Notice></div>}
        <div className="answer-audit">
          <span><Check size={16} /> Citation validity {percent(response.audit.citation_validity)}</span>
          <span><Info size={16} /> {response.audit.unsupported_claims} flagged claims</span>
        </div>
        <div className="card-foot">{response.audit.support_method}</div>
      </section>
      <section className="panel">
        <div className="panel-header"><div><h2>Source passages</h2><p>{response.hits.length} retrieved · {millis(response.latency_ms)}</p></div><FileText size={20} className="soft" /></div>
        <div className="passages">{response.hits.length ? response.hits.map((chunk, i) => <Passage key={chunk.id} chunk={chunk} index={i + 1} />) :
          <div className="empty small">No matching passages.</div>}</div>
      </section>
    </div>}
    {comparison && <>
      <Notice>Each strategy has its own scoring scale. Compare ranks and passages across columns.</Notice>
      <div className="comparison-grid">{comparison.map(result => <section className="panel" key={result.strategy}>
        <div className="panel-header"><div><h2>{result.label}</h2><p>{result.hits.length} passages · {millis(result.latency_ms)}</p></div><Clock3 size={18} className="soft" /></div>
        <div className="passages">{result.hits.length ? result.hits.map((chunk, i) =>
          <Passage key={chunk.id} chunk={chunk} index={i + 1} compact />) : <div className="empty small">No matching passages.</div>}</div>
      </section>)}</div>
    </>}
  </>
}

function humanSize(value: number) {
  if (value < 1024) return `${value} B`
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`
  return `${(value / (1024 * 1024)).toFixed(1)} MB`
}

export function Documents({ token, settings, onChange }: { token: string; settings: Settings; onChange: () => void }) {
  const [docs, setDocs] = useState<Document[] | null>(null)
  const [filter, setFilter] = useState('')
  const [error, setError] = useState('')
  const [status, setStatus] = useState('')
  const [busy, setBusy] = useState(false)
  const [file, setFile] = useState<File | null>(null)
  const [words, setWords] = useState(settings.chunk_words)
  const [overlap, setOverlap] = useState(settings.chunk_overlap)
  const [dialog, setDialog] = useState<{ action: 'delete' | 'reindex'; doc: Document } | null>(null)
  const [newWords, setNewWords] = useState(settings.chunk_words)
  const [newOverlap, setNewOverlap] = useState(settings.chunk_overlap)

  useEffect(() => {
    const controller = new AbortController()
    api<Document[]>('/documents', { signal: controller.signal }, token).then(setDocs).catch(error => {
      if (!controller.signal.aborted) setError(message(error))
    })
    return () => controller.abort()
  }, [token])

  async function run(path: string, init: RequestInit) {
    setBusy(true)
    setError('')
    setStatus('Processing job…')
    try {
      const job = await api<Job>(path, init, token)
      await waitJob(job.id, token)
      setDocs(await api<Document[]>('/documents', {}, token))
      setStatus('The document collection is up to date.')
      onChange()
    } catch (error) { setStatus(''); setError(message(error)) }
    finally { setBusy(false) }
  }

  function upload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!file || busy) return
    if (file.size > settings.max_upload_bytes) { setError('This file exceeds the upload limit.'); return }
    if (overlap >= words) { setError('Overlap must be smaller than the chunk size.'); return }
    const data = new FormData()
    data.set('file', file)
    data.set('chunk_words', String(words))
    data.set('overlap', String(overlap))
    void run('/documents', { method: 'POST', body: data })
  }

  function edit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!dialog || busy) return
    const path = `/documents/${dialog.doc.id}`
    if (dialog.action === 'reindex') {
      if (newOverlap >= newWords) { setError('Overlap must be smaller than the chunk size.'); return }
      void run(`${path}/reindex`, post({ chunk_words: newWords, overlap: newOverlap }))
    } else void run(path, { method: 'DELETE' })
    setDialog(null)
  }

  const filtered = docs?.filter(doc => doc.name.toLowerCase().includes(filter.toLowerCase()))
  return <>
    <SectionHeader title="Document Manager" description="Inspect the indexed collection and manage source documents." />
    {settings.public_demo ? <Notice>The demo library is read-only. Uploading, deleting and reindexing are available in a private workspace.</Notice> :
      <form className="panel job-form" onSubmit={upload}>
        <div><h2>Upload a document</h2><p>PDF, TXT, Markdown, DOCX or CSV · up to {humanSize(settings.max_upload_bytes)}</p></div>
        <div className="query-controls">
          <label className="sr-only" htmlFor="upload-file">Document file</label>
          <input id="upload-file" type="file" accept=".pdf,.txt,.md,.markdown,.docx,.csv" required onChange={e => setFile(e.target.files?.[0] ?? null)} />
          <label className="inline-field">Chunk words <input type="number" min={4} max={250} value={words} onChange={e => setWords(Number(e.target.value))} /></label>
          <label className="inline-field">Overlap <input type="number" min={0} max={100} value={overlap} onChange={e => setOverlap(Number(e.target.value))} /></label>
          <button className="primary" type="submit" disabled={busy}><Upload size={17} /> Upload</button>
        </div>
      </form>}
    {status && <Notice>{status}</Notice>}
    {error && <Notice error>{error}</Notice>}
    {dialog && <form className="panel job-form" onSubmit={edit}>
      <div><h2>{dialog.action === 'delete' ? 'Delete document' : 'Reindex document'}</h2><p>{dialog.doc.name}</p></div>
      <div className="query-controls">
        {dialog.action === 'reindex' && <>
          <label className="inline-field">Chunk words <input type="number" min={4} max={250} value={newWords} onChange={e => setNewWords(Number(e.target.value))} /></label>
          <label className="inline-field">Overlap <input type="number" min={0} max={100} value={newOverlap} onChange={e => setNewOverlap(Number(e.target.value))} /></label>
        </>}
        <button className="secondary" type="button" onClick={() => setDialog(null)}>Cancel</button>
        <button className={dialog.action === 'delete' ? 'danger' : 'primary'} type="submit">{dialog.action === 'delete' ? 'Delete permanently' : 'Reindex'}</button>
      </div>
    </form>}
    <section className="panel">
      <div className="panel-header">
        <div><h2>Indexed library</h2><p>{docs ? `${docs.length} documents` : 'Loading documents…'}</p></div>
        <label className="table-search"><Search size={17} /><input aria-label="Filter documents" value={filter} onChange={e => setFilter(e.target.value)} placeholder="Filter documents" /></label>
      </div>
      {!docs && !error && <Loading />}
      {filtered && (filtered.length ? <div className="table-wrap"><table>
        <thead><tr><th>Document</th><th>Chunks</th><th>Size</th><th>Indexed</th>{!settings.public_demo && <th>Actions</th>}</tr></thead>
        <tbody>{filtered.map(doc => <tr key={doc.id}>
          <td><div className="file-cell"><span className="run-icon"><FileText size={17} /></span>
            <div><strong>{doc.name}</strong><small><Fingerprint size={13} /> {doc.digest.slice(0, 12)}</small></div></div></td>
          <td>{doc.chunk_count}</td><td>{humanSize(doc.size_bytes)}</td><td>{displayDate(doc.created_at)}</td>
          {!settings.public_demo && <td><div className="table-actions">
            <button className="icon-button" aria-label={`Reindex ${doc.name}`} disabled={busy} onClick={() => {
              setNewWords(doc.chunk_words); setNewOverlap(doc.chunk_overlap); setDialog({ action: 'reindex', doc })
            }}><RefreshCw size={17} /></button>
            <button className="icon-button" aria-label={`Delete ${doc.name}`} disabled={busy} onClick={() => setDialog({ action: 'delete', doc })}><Trash2 size={17} /></button>
          </div></td>}
        </tr>)}</tbody>
      </table></div> : <div className="empty small">{filter ? 'No document matches that filter.' : 'The collection is empty.'}</div>)}
    </section>
  </>
}

export function SystemSettings({ settings, defaults, persist, disconnect }: {
  settings: Settings; defaults: Query; persist: (settings: Query) => void; disconnect: () => void
}) {
  const [draft, setDraft] = useState(defaults)
  const [saved, setSaved] = useState(false)
  return <>
    <SectionHeader title="System Settings" description="Set your search defaults and inspect the running service configuration." />
    <div className="setting-grid">
      <form className="panel" onSubmit={e => { e.preventDefault(); persist(draft); setSaved(true) }}>
        <div className="panel-header"><div><h2>Search defaults</h2><p>Saved in this browser</p></div><Search size={19} className="soft" /></div>
        <div className="settings-fields">
          <label>Retrieval strategy<select value={draft.mode} onChange={e => { setSaved(false); setDraft({ ...draft, mode: e.target.value as Mode }) }}>
            <option value="hybrid">Hybrid</option><option value="bm25">BM25</option><option value="vector">Vector</option>
          </select></label>
          <label>Top K<input type="number" min={1} max={settings.max_top_k} required value={draft.top_k} onChange={e => {
            setSaved(false); setDraft({ ...draft, top_k: Number(e.target.value) })
          }} /></label>
          <label className="check"><input type="checkbox" checked={draft.rerank} onChange={e => {
            setSaved(false); setDraft({ ...draft, rerank: e.target.checked })
          }} /> Enable cross-encoder reranking</label>
          <button className="primary" type="submit">{saved ? <Check size={17} /> : null}{saved ? 'Defaults saved' : 'Save defaults'}</button>
        </div>
      </form>
      <section className="panel">
        <div className="panel-header"><div><h2>Models and storage</h2><p>Server configuration</p></div><Database size={19} className="soft" /></div>
        <dl className="details-list">
          <div><dt>Vector index</dt><dd>{settings.vector_store}</dd></div>
          <div><dt>Embedding model</dt><dd>{settings.embedding_model}</dd></div>
          <div><dt>Reranker</dt><dd>{settings.rerank_model}</dd></div>
          <div><dt>Generation</dt><dd>{settings.model || settings.provider}</dd></div>
          <div><dt>Ragas judge</dt><dd>{settings.judge === 'disabled' ? 'Unavailable' : settings.judge}</dd></div>
          <div><dt>Device preference</dt><dd>{settings.device.toUpperCase()}</dd></div>
        </dl>
      </section>
      <section className="panel">
        <div className="panel-header"><div><h2>Service limits</h2><p>Indexing and request limits</p></div><CircleHelp size={19} className="soft" /></div>
        <dl className="details-list">
          <div><dt>Chunk size and overlap</dt><dd>{settings.chunk_words} / {settings.chunk_overlap} words</dd></div>
          <div><dt>Reranking candidates</dt><dd>{settings.candidate_limit}</dd></div>
          <div><dt>Maximum chunks</dt><dd>{settings.max_chunks.toLocaleString()}</dd></div>
          <div><dt>Request timeout</dt><dd>{settings.timeout} seconds</dd></div>
          <div><dt>Rate limit</dt><dd>{settings.rate_per_minute} requests / min</dd></div>
        </dl>
      </section>
      <section className="panel">
        <div className="panel-header"><div><h2>Workspace access</h2><p>{settings.public_demo ? 'Public read-only library' : 'Authenticated private library'}</p></div><LockKeyhole size={19} className="soft" /></div>
        <div className="settings-fields">
          <p className="text-muted">{settings.public_demo ? 'Search and historical reports are available here. Index changes and new evaluation runs require a private workspace.' : 'This session has access to the document library and privileged operations.'}</p>
          {!settings.public_demo && <button className="secondary" onClick={disconnect}>Disconnect <ChevronRight size={16} /></button>}
        </div>
      </section>
    </div>
  </>
}
