import type { FormEvent, ReactNode } from 'react'
import { useState } from 'react'
import { Activity, AlertCircle, ChevronRight, FileText, LoaderCircle, Search, SlidersHorizontal } from 'lucide-react'
import { displayDate, fixed, millis, percent, titleFor } from './api'
import type { Chunk, Metric, Mode, Query, Report, ReportSummary } from './api'

export const metricLabels: Record<Metric, string> = {
  precision: 'Precision', recall: 'Recall', mrr: 'MRR', ndcg: 'nDCG', retrieval_ms: 'Mean latency',
  retrieval_ms_p50: 'P50 latency', retrieval_ms_p95: 'P95 latency',
}

export function SectionHeader({ title, description, action }: { title: string; description: string; action?: ReactNode }) {
  return <header className="section-header"><div><h1>{title}</h1><p>{description}</p></div>{action}</header>
}

export function Notice({ children, error = false }: { children: ReactNode; error?: boolean }) {
  return <div className={error ? 'notice notice-error' : 'notice'} role={error ? 'alert' : 'status'}>
    <AlertCircle size={18} /><span>{children}</span>
  </div>
}

export function Loading({ children = 'Loading…' }: { children?: ReactNode }) {
  return <div className="loading" role="status"><LoaderCircle className="animate-spin" size={19} />{children}</div>
}

export function MetricCard({ icon, title, value, detail }: {
  icon: ReactNode; title: string; value: ReactNode; detail: string
}) {
  return <div className="panel metric-card">
    <div className="metric-heading"><span className="metric-icon">{icon}</span><span>{title}</span></div>
    <strong>{value}</strong><small>{detail}</small>
  </div>
}

export function StrategyChart({ report }: { report: Report }) {
  const [metric, setMetric] = useState<Metric>('recall')
  const isTime = metric.startsWith('retrieval')
  const max = isTime ? Math.max(1, ...report.strategies.map(s => s[metric] ?? 0)) * 1.2 : 1
  const display = (x: number | null) => isTime ? millis(x) : percent(x)
  return <section className="panel chart-card">
    <div className="panel-header chart-heading">
      <div><h2>Retrieval strategy comparison</h2><p>{titleFor(report.dataset)} · {report.judged_queries} judged queries · K = {report.top_k}</p></div>
      <label className="sr-only" htmlFor="chart-metric">Chart metric</label>
      <select id="chart-metric" value={metric} onChange={e => setMetric(e.target.value as Metric)}>
        {Object.entries(metricLabels).map(([key, label]) => <option key={key} value={key}>{label}{['precision', 'recall', 'ndcg'].includes(key) ? `@${report.top_k}` : ''}</option>)}
      </select>
    </div>
    <div className="bar-chart" aria-label={`${metricLabels[metric]} by retrieval strategy`}>
      <div className="chart-axis" aria-hidden="true">
        {[1, .75, .5, .25, 0].map(fraction => <span key={fraction} style={{ top: `${(1 - fraction) * 100}%` }}>{isTime ? Math.round(max * fraction) : `${fraction * 100}%`}</span>)}
      </div>
      <div className="chart-plot">
        <div className="chart-grid" aria-hidden="true">{Array.from({ length: 5 }, (_, i) => <i key={i} />)}</div>
        {report.strategies.map((item, i) => <div className="bar-group" key={item.strategy}>
          <div className="bar-holder"><div tabIndex={0} className={`bar bar-${i}`} style={{ height: `${(item[metric] ?? 0) / max * 100}%` }}
            aria-label={`${item.label} ${display(item[metric])}`}>
            <span className="bar-value">{display(item[metric])}</span>
          </div></div>
          <span className="bar-label">{item.label}</span>
        </div>)}
      </div>
    </div>
  </section>
}

export function RecentRuns({ runs, onRun }: { runs: ReportSummary[]; onRun: (run: ReportSummary) => void }) {
  return <section className="panel runs-card">
    <div className="panel-header"><div><h2>Recent runs</h2><p>Saved benchmarks and evaluations</p></div><Activity size={19} className="soft" /></div>
    {runs.length ? <div className="run-list">{runs.slice(0, 4).map(run => <button key={run.id} onClick={() => onRun(run)} className="run-row">
      <span className="run-icon"><FileText size={17} /></span>
      <span className="run-info"><strong>{titleFor(run.dataset)}</strong><small>{run.type === 'benchmark' ? 'Benchmark' : 'Evaluation'} · {run.queries} queries</small></span>
      <ChevronRight size={16} className="soft" />
    </button>)}</div> : <div className="empty small">No runs have been saved.</div>}
    {runs[0]?.created_at && <div className="card-foot"><span className="status-dot" /> Last run {displayDate(runs[0].created_at)}</div>}
  </section>
}

export function SearchForm({ value, change, submit, maxK, busy, compare = false }: {
  value: Query; change: (value: Query) => void; submit: (event: FormEvent<HTMLFormElement>) => void
  maxK: number; busy: boolean; compare?: boolean
}) {
  return <form className="panel query-form" onSubmit={submit}>
    <label htmlFor="workspace-question">{compare ? 'Query to compare' : 'Your question'}</label>
    <div className="search-input"><Search size={21} /><input id="workspace-question" autoComplete="off" required minLength={2} maxLength={600}
      placeholder="Ask a question about the indexed documents…" value={value.query}
      onChange={e => change({ ...value, query: e.target.value })} /></div>
    <div className="query-controls">
      <span className="control-prefix"><SlidersHorizontal size={16} /> Retrieval</span>
      {!compare && <label className="inline-field">Strategy <select aria-label="Strategy" value={value.mode} onChange={e => change({ ...value, mode: e.target.value as Mode })}>
        <option value="hybrid">Hybrid</option><option value="bm25">BM25</option><option value="vector">Vector</option>
      </select></label>}
      <label className="inline-field">Top K <input type="number" min={1} max={maxK} value={value.top_k}
        onChange={e => change({ ...value, top_k: Number(e.target.value) })} /></label>
      {!compare && <label className="check"><input type="checkbox" checked={value.rerank} onChange={e => change({ ...value, rerank: e.target.checked })} /> Rerank</label>}
      <button className="primary query-submit" type="submit" disabled={busy || value.query.trim().length < 2}>
        {busy ? <LoaderCircle className="animate-spin" size={17} /> : <Search size={17} />} {compare ? 'Compare strategies' : 'Search documents'}
      </button>
    </div>
  </form>
}

export function Passage({ chunk, index, compact = false }: { chunk: Chunk; index: number; compact?: boolean }) {
  return <details className={compact ? 'passage compact' : 'passage'} id={compact ? undefined : `chunk-${chunk.id}`}>
    <summary>
      <span className="citation-number">{index}</span>
      <span className="passage-title"><strong>{chunk.name}</strong><small>{chunk.section ?? (chunk.page ? `Page ${chunk.page}` : `Chunk ${chunk.ordinal}`)}</small></span>
      {!compact && <span className="score" title={chunk.reranker_score == null ? 'Retrieval score' : 'Cross-encoder logit'}>{fixed(chunk.score)}</span>}
      <ChevronRight size={17} className="passage-chevron" />
    </summary>
    <div className="passage-body">
      <p>{chunk.text}</p><small>{chunk.page ? `Page ${chunk.page} · ` : ''}Chunk {chunk.ordinal} · {chunk.id}</small>
    </div>
  </details>
}
