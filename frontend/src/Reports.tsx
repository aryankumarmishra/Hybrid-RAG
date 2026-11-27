import { useEffect, useState } from 'react'
import { Activity, ArrowDownToLine, BookOpen, CheckCircle2, Cpu, FlaskConical, Play, ShieldCheck } from 'lucide-react'
import { api, displayDate, fixed, getFile, message, millis, percent, post, titleFor, waitJob } from './api'
import type { Evaluation, Job, Report, ReportSummary, Settings } from './api'
import { Loading, MetricCard, Notice, SectionHeader, StrategyChart } from './components'

type ReportProps = { token: string; settings: Settings; selected: string; refresh: number; onChange: () => void }

function useReport<T>(kind: ReportSummary['type'], token: string, selected: string, refresh: number) {
  const [runs, setRuns] = useState<ReportSummary[]>([])
  const [id, setId] = useState('')
  const [report, setReport] = useState<T | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  useEffect(() => {
    const controller = new AbortController()
    api<ReportSummary[]>('/reports', { signal: controller.signal }, token).then(all => {
      const eligible = all.filter(item => item.type === kind)
      setRuns(eligible)
      setId(previous => eligible.some(item => item.id === selected) ? selected :
        eligible.some(item => item.id === previous) ? previous : eligible[0]?.id ?? '')
      if (!eligible.length) setLoading(false)
    }).catch(error => { if (!controller.signal.aborted) { setError(message(error)); setLoading(false) } })
    return () => controller.abort()
  }, [kind, token, refresh, selected])
  useEffect(() => {
    if (!id) return
    setError('')
    setLoading(true)
    setReport(null)
    const controller = new AbortController()
    api<T>(`/reports/${id}`, { signal: controller.signal }, token).then(setReport).catch(error => {
      if (!controller.signal.aborted) setError(message(error))
    }).finally(() => { if (!controller.signal.aborted) setLoading(false) })
    return () => controller.abort()
  }, [id, token])
  return { runs, id, setId, report, error, loading }
}

function RunPicker({ runs, id, pick }: { runs: ReportSummary[]; id: string; pick: (id: string) => void }) {
  return runs.length > 0 && <label className="inline-field run-picker">Saved run
    <select value={id} onChange={e => pick(e.target.value)}>
      {runs.map(row => <option value={row.id} key={row.id}>{titleFor(row.dataset)} · {displayDate(row.created_at)} · {row.id}</option>)}
    </select>
  </label>
}

function RunExperiment({ settings, token, kind, onChange, picked }: {
  settings: Settings; token: string; kind: 'benchmark' | 'evaluation'; onChange: () => void; picked: (id: string) => void
}) {
  const [k, setK] = useState(Math.min(5, settings.max_top_k))
  const [judge, setJudge] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  if (settings.public_demo) return null
  return <form className="panel job-form" onSubmit={async e => {
    e.preventDefault()
    setBusy(true); setError('')
    try {
      const job = await api<Job>(kind === 'benchmark' ? '/benchmarks' : '/evaluations', post({ top_k: k, judge }), token)
      const finished = await waitJob(job.id, token) as Job & { result: { report_id: string } }
      picked(finished.result.report_id)
      onChange()
    } catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }}>
    <div><h2>Run {kind === 'benchmark' ? 'a benchmark' : 'an evaluation'}</h2><p>Uses the labeled ops handbook. Retrieve the saved result when the job finishes.</p></div>
    <div className="query-controls">
      <label className="inline-field">Top K <input type="number" min={1} max={settings.max_top_k} required value={k} onChange={e => setK(Number(e.target.value))} /></label>
      <label className="check"><input type="checkbox" checked={judge} disabled={settings.judge === 'disabled'} onChange={e => setJudge(e.target.checked)} /> Include Ragas judge</label>
      <button className="primary" type="submit" disabled={busy}><Play size={16} />{busy ? 'Running…' : `Run ${kind}`}</button>
    </div>
    {error && <Notice error>{error}</Notice>}
  </form>
}

export function BenchmarkReports({ token, settings, selected, refresh, onChange }: ReportProps) {
  const data = useReport<Report>('benchmark', token, selected, refresh)
  const [downloadError, setDownloadError] = useState('')
  const [strategy, setStrategy] = useState('hybrid_rerank')
  const report = data.report
  function download(format: string) {
    setDownloadError('')
    getFile(`/reports/${data.id}/download/${format}`, `${data.id}.${format}`, token)
      .catch(error => setDownloadError(message(error)))
  }
  return <>
    <SectionHeader title="Benchmark Reports" description="Compare measured retrieval accuracy, latency and resource use across configurations." />
    <RunExperiment settings={settings} token={token} kind="benchmark" onChange={onChange} picked={data.setId} />
    <div className="report-toolbar">
      <RunPicker runs={data.runs} id={data.id} pick={data.setId} />
      {data.id && <div className="flex flex-wrap gap-2"><button className="secondary" onClick={() => download('csv')}><ArrowDownToLine size={16} /> CSV</button>
        <button className="secondary" onClick={() => download('json')}><ArrowDownToLine size={16} /> JSON</button></div>}
    </div>
    {(data.error || downloadError) && <Notice error>{data.error || downloadError}</Notice>}
    {data.loading && <Loading>Loading benchmark…</Loading>}
    {!data.loading && !data.error && !report && <div className="panel empty">No saved benchmark is available.</div>}
    {report && <>
      <div className="benchmark-intro">
        <div><BookOpen size={17} /> <strong>{titleFor(report.dataset)}</strong></div>
        <span>{report.documents} documents</span><span>{report.chunks} chunks</span>
        <span>{report.queries} queries · K = {report.top_k}</span>
        <span>{report.unit === 'document' ? 'Document labels' : 'Passage labels'}</span>
      </div>
      <StrategyChart report={report} />
      <section className="panel">
        <div className="panel-header"><div><h2>Accuracy and answer checks</h2><p>Rank metrics are macro-averages over labeled queries.</p></div></div>
        <div className="table-wrap"><table>
          <thead><tr><th>Strategy</th><th>Precision@{report.top_k}</th><th>Recall@{report.top_k}</th><th>MRR@{report.top_k}</th><th>nDCG@{report.top_k}</th><th>Answer token F1</th><th>Citation validity</th></tr></thead>
          <tbody>{report.strategies.map(s => <tr key={s.strategy}><td><strong>{s.label}</strong></td><td>{percent(s.precision)}</td><td>{percent(s.recall)}</td>
            <td>{fixed(s.mrr)}</td><td>{fixed(s.ndcg)}</td><td>{percent(s.reference_token_f1)}</td><td>{percent(s.citation_validity)}</td></tr>)}</tbody>
        </table></div>
      </section>
      <section className="panel">
        <div className="panel-header"><div><h2>Latency and resource use</h2><p>Warm model timing, sampled process RSS, and provider-reported tokens.</p></div><Cpu size={20} className="soft" /></div>
        <div className="table-wrap"><table>
          <thead><tr><th>Strategy</th><th>Retrieval P50</th><th>Retrieval P95</th><th>E2E P50</th><th>E2E P95</th><th>Max end RSS</th><th>Input / output tokens</th></tr></thead>
          <tbody>{report.strategies.map(s => <tr key={s.strategy}><td><strong>{s.label}</strong></td><td>{millis(s.retrieval_ms_p50)}</td><td>{millis(s.retrieval_ms_p95)}</td>
            <td>{millis(s.e2e_ms_p50)}</td><td>{millis(s.e2e_ms_p95)}</td><td>{fixed(s.stage_rss_max_mib, 0)} MiB</td>
            <td>{fixed(s.input_tokens, 0)} / {fixed(s.output_tokens, 0)}</td></tr>)}</tbody>
        </table></div>
      </section>
      {report.optimization && <section className="panel">
        <div className="panel-header"><div><h2>Embedding optimization</h2><p>{report.optimization.passages} passages · {report.optimization.trials} warm trials</p></div></div>
        <dl className="details-list">
          <div><dt>Batch encoding</dt><dd>{millis(report.optimization.encode_batch_ms)}</dd></div>
          <div><dt>Individual encoding</dt><dd>{millis(report.optimization.encode_individual_ms)}</dd></div>
          <div><dt>Persistent cache lookup</dt><dd>{millis(report.optimization.warm_cache_lookup_ms)}</dd></div>
        </dl>
      </section>}
      <section className="panel">
        <div className="panel-header"><div><h2>Per-query results</h2><p>Ranked {report.unit === 'document' ? 'document IDs' : 'passage labels'}</p></div>
          <label className="sr-only" htmlFor="query-strategy">Strategy for per-query results</label>
          <select id="query-strategy" value={strategy} onChange={e => setStrategy(e.target.value)}>
            {report.strategies.map(s => <option key={s.strategy} value={s.strategy}>{s.label}</option>)}
          </select>
        </div>
        <div className="table-wrap limited-table"><table><thead><tr><th>Query ID</th><th>Recall</th><th>Retrieval</th><th>Ranked sources</th></tr></thead>
          <tbody>{report.rows[strategy]?.map(row => <tr key={row.question_id}><td>{row.question_id}</td><td>{percent(row.recall)}</td>
            <td>{millis(row.retrieval_ms)}</td><td className="ranking-cell">{row.ranking.join(', ') || '—'}</td></tr>)}</tbody>
        </table></div>
      </section>
    </>}
  </>
}

const ragasLabel: Record<string, string> = {
  faithfulness: 'Faithfulness', answer_relevancy: 'Answer relevance', llm_context_precision_with_reference: 'Context precision',
  context_recall: 'Context recall', answer_correctness: 'Answer correctness',
}

export function EvaluationDashboard({ token, settings, selected, refresh, onChange }: ReportProps) {
  const data = useReport<Evaluation>('evaluation', token, selected, refresh)
  const [filter, setFilter] = useState('all')
  const report = data.report
  const rows = report?.rows.filter(row => filter === 'all' || (filter === 'abstained' ? row.abstained : row.unsupported_claims > 0)) ?? []
  return <>
    <SectionHeader title="Evaluation Dashboard" description="Inspect citation checks, reference overlap and automated judge estimates." />
    <RunExperiment settings={settings} token={token} kind="evaluation" onChange={onChange} picked={data.setId} />
    <RunPicker runs={data.runs} id={data.id} pick={data.setId} />
    {data.error && <Notice error>{data.error}</Notice>}
    {data.loading && <Loading>Loading evaluation…</Loading>}
    {!data.loading && !data.error && !report && <div className="panel empty">No saved evaluation is available.</div>}
    {report && <>
      <div className="metrics-grid">
        <MetricCard icon={<CheckCircle2 size={18} />} title="Citation validity" value={percent(report.offline.citation_validity)} detail="Proposed citations with valid quotes" />
        <MetricCard icon={<BookOpen size={18} />} title="Reference token F1" value={percent(report.offline.reference_token_f1)} detail="Overlap with labeled answers" />
        <MetricCard icon={<Activity size={18} />} title="Abstention rate" value={percent(report.offline.abstained)} detail={`Across ${report.rows.length} questions`} />
        <MetricCard icon={<ShieldCheck size={18} />} title="Flagged claims" value={report.rows.reduce((sum, row) => sum + row.unsupported_claims, 0)} detail="Claims rejected by automated checks" />
      </div>
      <section className="panel">
        <div className="panel-header"><div><h2>Ragas judge results</h2><p>Model estimates for this evaluation run</p></div><FlaskConical size={20} className="accent" /></div>
        {report.ragas ? <dl className="details-list">
          <div><dt>Judge model</dt><dd>{report.ragas.judge_model}</dd></div>
          {Object.entries(report.ragas.scores).map(([key, value]) => <div key={key}>
            <dt>{ragasLabel[key] ?? key}</dt><dd>{percent(value)} · {report.ragas!.scored_queries[key]} / {report.ragas!.input_queries} queries</dd>
          </div>)}
        </dl> : <div className="empty small">This run contains offline citation and reference checks. No Ragas scores were recorded.</div>}
        <div className="card-foot">Citation validity checks that a quote exists in the source. Factual correctness requires review of the claims and context.</div>
      </section>
      <section className="panel">
        <div className="panel-header">
          <div><h2>Evaluation questions</h2><p>{rows.length} of {report.rows.length} questions</p></div>
          <label className="sr-only" htmlFor="question-filter">Filter questions</label>
          <select id="question-filter" value={filter} onChange={event => setFilter(event.target.value)}>
            <option value="all">All questions</option><option value="abstained">Abstained</option><option value="flagged">Flagged claims</option>
          </select>
        </div>
        {rows.length ? <div className="table-wrap limited-table"><table><thead><tr><th>ID</th><th>Reference F1</th><th>Citation validity</th><th>Flagged claims</th><th>Outcome</th></tr></thead>
          <tbody>{rows.map(row => <tr key={row.question_id}><td>{row.question_id}</td><td>{percent(row.reference_token_f1)}</td>
            <td>{percent(row.citation_validity)}</td><td>{row.unsupported_claims}</td><td>{row.abstained ? 'Abstained' : 'Answered'}</td></tr>)}</tbody>
        </table></div> : <div className="empty small">No questions match this filter.</div>}
      </section>
    </>}
  </>
}
