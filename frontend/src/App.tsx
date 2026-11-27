import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import {
  Activity, ArrowDownToLine, BarChart3, BookOpen, ChevronRight, CircleHelp, Database, FileText, FlaskConical,
  GitCompareArrows, Layers3, LayoutDashboard, Menu, Moon, Search, Settings2, ShieldCheck, Sun,
} from 'lucide-react'
import { APIError, api, message, millis, percent } from './api'
import type { Evaluation, Overview, Query, Report, ReportSummary, Settings } from './api'
import { Loading, MetricCard, Notice, RecentRuns, SectionHeader, StrategyChart } from './components'
import { Documents, SearchPage, SystemSettings } from './Workspace'
import { BenchmarkReports, EvaluationDashboard } from './Reports'

const pages = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'search', label: 'Intelligent Search', icon: Search },
  { id: 'documents', label: 'Document Manager', icon: FileText },
  { id: 'comparison', label: 'Retrieval Comparison', icon: GitCompareArrows },
  { id: 'evaluation', label: 'Evaluation Dashboard', icon: FlaskConical },
  { id: 'benchmarks', label: 'Benchmark Reports', icon: BarChart3 },
  { id: 'settings', label: 'System Settings', icon: Settings2 },
] as const
type Page = typeof pages[number]['id']

function route(): Page {
  const id = location.hash.slice(1)
  return pages.find(page => page.id === id)?.id ?? 'overview'
}

function storedDefaults(): Query {
  const defaults: Query = { query: '', mode: 'hybrid', top_k: 5, rerank: true }
  try {
    const data = JSON.parse(localStorage.getItem('rag-defaults') || '{}')
    return {
      query: '',
      mode: ['bm25', 'vector', 'hybrid'].includes(data.mode) ? data.mode : defaults.mode,
      top_k: Number.isInteger(data.top_k) && data.top_k > 0 && data.top_k <= 40 ? data.top_k : defaults.top_k,
      rerank: typeof data.rerank === 'boolean' ? data.rerank : defaults.rerank,
    }
  } catch { return defaults }
}

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, '') ?? ''

export function App() {
  const [page, setPage] = useState<Page>(route)
  const [dark, setDark] = useState(() => localStorage.getItem('rag-theme') === 'dark')
  const [menu, setMenu] = useState(false)
  const [key, setKey] = useState('')
  const [draftKey, setDraftKey] = useState('')
  const [settings, setSettings] = useState<Settings | null>(null)
  const [overview, setOverview] = useState<Overview | null>(null)
  const [report, setReport] = useState<Report | null>(null)
  const [faithfulness, setFaithfulness] = useState<number | null>(null)
  const [error, setError] = useState('')
  const [locked, setLocked] = useState(false)
  const [loading, setLoading] = useState(true)
  const [refresh, setRefresh] = useState(0)
  const [defaults, setDefaults] = useState(storedDefaults)
  const [selected, setSelected] = useState('')
  const [starter, setStarter] = useState('')

  useEffect(() => {
    const syncRoute = () => { setPage(route()); setMenu(false); window.scrollTo(0, 0) }
    window.addEventListener('hashchange', syncRoute)
    return () => window.removeEventListener('hashchange', syncRoute)
  }, [])
  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    localStorage.setItem('rag-theme', dark ? 'dark' : 'light')
  }, [dark])
  useEffect(() => {
    const controller = new AbortController()
    const init = { signal: controller.signal }
    setLoading(true)
    setError('')
    Promise.all([api<Settings>('/settings', init, key), api<Overview>('/overview', init, key)]).then(([s, o]) => {
      setSettings(s)
      setOverview(o)
      setLocked(false)
      const chart = o.reports.find(item => item.dataset === 'scifact-test-60') ?? o.reports.find(item => item.type === 'benchmark')
      const judged = o.reports.find(item => item.type === 'evaluation' && item.judge_status === 'completed')
      if (judged) {
        api<Evaluation>(`/reports/${judged.id}`, init, key)
          .then(data => setFaithfulness(data.ragas?.scores.faithfulness ?? null))
          .catch(error => { if (!controller.signal.aborted) setError(message(error)) })
      } else setFaithfulness(null)
      if (chart) {
        api<Report>(`/reports/${chart.id}`, init, key).then(setReport).catch(error => {
          if (!controller.signal.aborted) setError(message(error))
        })
      }
    }).catch(error => {
      if (!controller.signal.aborted) {
        setLocked(error instanceof APIError && error.status === 401)
        setError(message(error))
      }
    }).finally(() => { if (!controller.signal.aborted) setLoading(false) })
    return () => controller.abort()
  }, [key, refresh])

  function go(target: Page) {
    if (page === target) setMenu(false)
    location.hash = target
  }
  function openRun(run: ReportSummary) {
    setSelected(run.id)
    go(run.type === 'benchmark' ? 'benchmarks' : 'evaluation')
  }
  function openSearch(query: string) {
    setStarter(query)
    go('search')
  }
  function updateDefaults(next: Query) {
    setDefaults(next)
    localStorage.setItem('rag-defaults', JSON.stringify(next))
  }
  function unlock(event: FormEvent) {
    event.preventDefault()
    if (draftKey === key) setRefresh(x => x + 1)
    else setKey(draftKey)
    setDraftKey('')
  }
  const current = pages.find(item => item.id === page)!
  const workingDefaults = { ...defaults, top_k: Math.min(defaults.top_k, settings?.max_top_k ?? 5) }
  const reload = () => setRefresh(x => x + 1)

  return <div className="shell">
    {menu && <button className="menu-backdrop" aria-label="Close navigation" onClick={() => setMenu(false)} />}
    <aside className={menu ? 'sidebar sidebar-open' : 'sidebar'}>
      <a className="brand" href="#overview" aria-label="Hybrid RAG overview">
        <span className="brand-mark"><Layers3 size={23} strokeWidth={2.1} /></span>
        <span><strong>Hybrid RAG</strong><small>Evaluation Engine</small></span>
      </a>
      <nav aria-label="Workspace navigation" className="navigation">
        <span className="nav-label">WORKSPACE</span>
        {pages.map(({ id, label, icon: Icon }) => <a href={`#${id}`} key={id}
          aria-current={page === id ? 'page' : undefined} className={page === id ? 'nav-item active' : 'nav-item'}
          onClick={() => { if (id === 'search') setStarter(''); if (id === page) setMenu(false) }}>
          <Icon size={18} strokeWidth={1.7} /> {label}
        </a>)}
      </nav>
      <div className="sidebar-bottom">
        <a href={`${API_BASE}/docs`} target="_blank" rel="noreferrer" className="nav-item"><BookOpen size={18} /> API documentation</a>
        <div className="workspace-profile"><span className="workspace-icon"><Database size={18} /></span>
          <span><strong>{settings?.public_demo === false ? 'Private library' : 'Demo workspace'}</strong><small>{settings?.public_demo === false ? 'Authenticated access' : 'Read-only corpus'}</small></span>
        </div>
      </div>
    </aside>
    <div className="layout">
      <header className="topbar">
        <div className="top-left">
          <button className="icon-button mobile-menu" aria-label="Open navigation" onClick={() => setMenu(true)}><Menu size={22} /></button>
          <span className="breadcrumb-start">Workspace</span><ChevronRight size={14} className="breadcrumb-start soft" />
          <strong>{current.label}</strong>
        </div>
        <div className="top-actions">
          <span className={settings && !error ? 'service-status' : 'service-status subdued'}>
            <span className="status-dot" />{settings && !error ? 'API online' : loading ? 'Connecting' : locked ? 'Locked' : 'Unavailable'}
          </span>
          <span className="top-divider" />
          <button className="icon-button" onClick={() => setDark(value => !value)} aria-label={dark ? 'Use light mode' : 'Use dark mode'} title={dark ? 'Light mode' : 'Dark mode'}>{dark ? <Sun size={19} /> : <Moon size={19} />}</button>
        </div>
      </header>
      <main className="main" id="main-content">
        {locked && <form className="panel unlock" onSubmit={unlock}>
          <ShieldCheck size={25} /><h1>Unlock workspace</h1><p>Enter the workspace key to access the private document collection.</p>
          <label htmlFor="key">Workspace key</label><input id="key" type="password" required value={draftKey} onChange={e => setDraftKey(e.target.value)} />
          <button type="submit" className="primary">Connect</button>
        </form>}
        {!locked && error && <div className="inline-alert"><Notice error>{error}</Notice><button className="secondary" onClick={reload}>Retry</button></div>}
        {!locked && loading && !settings && <Loading>Connecting to the document engine…</Loading>}
        {!locked && settings && <>
          {page === 'overview' && overview && <Dashboard overview={overview} report={report} faithfulness={faithfulness} openSearch={openSearch}
            openRun={openRun} openBenchmarks={() => go('benchmarks')} />}
          {page === 'search' && <SearchPage key={`search-${starter}`} mode="search" token={key} starter={starter} defaults={workingDefaults}
            settings={settings} suggestions={overview?.suggestions ?? []} />}
          {page === 'comparison' && <SearchPage key="comparison" mode="comparison" token={key} starter=""
            defaults={workingDefaults} settings={settings} suggestions={overview?.suggestions ?? []} />}
          {page === 'documents' && <Documents token={key} settings={settings} onChange={reload} />}
          {page === 'evaluation' && <EvaluationDashboard token={key} settings={settings} selected={selected}
            refresh={refresh} onChange={reload} />}
          {page === 'benchmarks' && <BenchmarkReports token={key} settings={settings} selected={selected}
            refresh={refresh} onChange={reload} />}
          {page === 'settings' && <SystemSettings settings={settings} defaults={workingDefaults} persist={updateDefaults}
            disconnect={() => { setSettings(null); setOverview(null); setReport(null); setKey('') }} />}
        </>}
      </main>
    </div>
  </div>
}

function Dashboard({ overview, report, faithfulness, openSearch, openRun, openBenchmarks }: {
  overview: Overview; report: Report | null; faithfulness: number | null; openSearch: (query: string) => void
  openRun: (run: ReportSummary) => void; openBenchmarks: () => void
}) {
  const [text, setText] = useState('')
  const hybrid = report?.strategies.find(s => s.strategy === 'hybrid')
  return <>
    <SectionHeader title="Overview" description="Explore your document index, retrieval performance, and answer quality."
      action={<button className="secondary" onClick={openBenchmarks}><ArrowDownToLine size={17} /> View benchmarks</button>} />
    <section className="search-hero">
      <div className="hero-content">
        <div className="hero-title"><span className="hero-icon"><Search size={23} /></span>
          <div><h2>Search the document library</h2><p>Retrieve evidence and inspect the sources behind every answer.</p></div></div>
        <form className="hero-search" onSubmit={e => { e.preventDefault(); if (text.trim()) openSearch(text.trim()) }}>
          <label htmlFor="overview-question" className="sr-only">Search the document library</label>
          <Search size={19} /><input id="overview-question" value={text} required maxLength={600} onChange={e => setText(e.target.value)} placeholder="Ask a question about the indexed documents…" />
          <button className="primary" type="submit">Search</button>
        </form>
        {overview.suggestions.length > 0 && <div className="hero-samples"><span>Try a sample</span>
          {overview.suggestions.slice(0, 2).map(query => <button type="button" key={query} onClick={() => openSearch(query)}>{query}</button>)}
        </div>}
      </div>
    </section>
    <div className="metrics-grid">
      <MetricCard icon={<FileText size={18} />} title="Indexed documents" value={overview.documents} detail="In the active collection" />
      <MetricCard icon={<Layers3 size={18} />} title="Document chunks" value={overview.chunks} detail="Searchable passages" />
      <MetricCard icon={<Activity size={18} />} title="Avg. retrieval latency"
        value={millis(overview.live_latency_ms ?? hybrid?.retrieval_ms)}
        detail={overview.live_samples ? `${overview.live_samples} recent live searches` : 'Hybrid benchmark mean'} />
      <MetricCard icon={<ShieldCheck size={18} />} title="Answer faithfulness" value={percent(faithfulness)}
        detail={faithfulness == null ? 'Ragas result unavailable' : 'Ragas judge estimate'} />
    </div>
    <div className="overview-grid">
      {report ? <StrategyChart report={report} /> : <section className="panel"><div className="panel-header"><h2>Retrieval strategy comparison</h2></div><div className="empty">No benchmark report is available.</div></section>}
      <RecentRuns runs={overview.reports} onRun={openRun} />
    </div>
    <div className="overview-foot"><CircleHelp size={16} /> Report metrics describe the selected corpus and configuration.</div>
  </>
}
