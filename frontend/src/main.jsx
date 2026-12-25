import React, { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './styles.css'

const API_URL = (import.meta.env.VITE_VERIRAG_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')
const PROMPTS = [
  'What is retrieval augmented generation?',
  'How does VeriRAG verify an answer?',
  'What are the main sources in this library?',
]

function Icon({ name, size = 18, className = '' }) {
  const common = { width: size, height: size, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: 1.8, strokeLinecap: 'round', strokeLinejoin: 'round', 'aria-hidden': true, className }
  const shapes = {
    sparkle: <><path d="m12 3 1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3Z" /><path d="m19 14 .9 2.1L22 17l-2.1.9L19 20l-.9-2.1L16 17l2.1-.9L19 14Z" /></>,
    plus: <><path d="M12 5v14M5 12h14" /></>,
    search: <><circle cx="10.8" cy="10.8" r="6.8" /><path d="m16 16 4.5 4.5" /></>,
    send: <><path d="m21 3-7.2 18-3.7-7.1L3 10.2 21 3Z" /><path d="M10.1 13.9 21 3" /></>,
    file: <><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" /><path d="M14 2v6h6M8 13h8M8 17h6" /></>,
    refresh: <><path d="M20 7v5h-5M4 17v-5h5" /><path d="M5.5 9a7 7 0 0 1 11.8-2L20 12M4 12l2.7 5a7 7 0 0 0 11.8-2" /></>,
    chevron: <path d="m7 10 5 5 5-5" />,
    copy: <><rect x="8" y="8" width="12" height="13" rx="2" /><path d="M16 8V5a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v11a2 2 0 0 0 2 2h2" /></>,
    menu: <><path d="M4 6h16M4 12h16M4 18h16" /></>,
    close: <><path d="m6 6 12 12M18 6 6 18" /></>,
    arrow: <><path d="M5 12h14M13 6l6 6-6 6" /></>,
    check: <path d="m5 12 4 4L19 6" />,
    alert: <><path d="M12 9v4M12 17h.01" /><path d="m10.3 3.9-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.7-3.1l-8-14a2 2 0 0 0-3.4 0Z" /></>,
  }
  return <svg {...common}>{shapes[name] || shapes.sparkle}</svg>
}

function StatusPill({ health, loading }) {
  if (loading) return <span className="status-pill status-loading"><span className="status-dot" />Checking API</span>
  if (!health?.bundle_loaded) return <span className="status-pill status-offline"><span className="status-dot" />API unavailable</span>
  return <span className="status-pill status-online"><span className="status-dot" />Knowledge base ready</span>
}

function SourceCard({ source, index, cited }) {
  const title = source.title || source.source || `Source ${index + 1}`
  const meta = [source.source, source.page_number ? `Page ${source.page_number}` : null, source.section_heading].filter(Boolean)
  const scoreValue = Number.isFinite(source.reranker_score) ? source.reranker_score : source.score
  const scoreLabel = Number.isFinite(source.reranker_score) ? 'Rerank' : 'Score'
  const score = Number.isFinite(scoreValue) ? `${scoreLabel} ${Number(scoreValue).toFixed(2)}` : null
  return (
    <details className="source-card">
      <summary>
        <span className="source-number">{String(index + 1).padStart(2, '0')}</span>
        <span className="source-summary-text">
          <span className="source-title">{title}</span>
          <span className="source-meta">{meta.join(' · ') || 'Indexed passage'}{score ? ` · ${score}` : ''}</span>
        </span>
        {cited && <span className="cited-tag"><Icon name="check" size={12} /> Cited</span>}
        <Icon name="chevron" size={16} className="source-chevron" />
      </summary>
      <div className="source-body">
        <p>{source.text || 'No text preview is available for this passage.'}</p>
        <div className="source-foot">
          <span className="source-id">{source.chunk_id || 'Passage ID unavailable'}</span>
          {source.url && <a href={source.url} target="_blank" rel="noreferrer">Open source <Icon name="arrow" size={13} /></a>}
        </div>
      </div>
    </details>
  )
}

function ResponseBlock({ turn, onCopy }) {
  if (turn.error) {
    return <div className="response-error"><Icon name="alert" size={17} /><div><strong>Couldn’t reach VeriRAG</strong><p>{turn.error}</p></div></div>
  }
  if (turn.loading) {
    return <div className="thinking-card"><span className="thinking-mark"><Icon name="sparkle" size={17} /></span><div><strong>{turn.action === 'retrieve' ? 'Searching your library' : 'Checking the evidence'}</strong><p>Finding the most relevant passages…</p></div><span className="thinking-dots"><i /><i /><i /></span></div>
  }
  const result = turn.result || {}
  const sources = turn.action === 'retrieve' ? (result.results || []) : (result.evidence || [])
  const answer = result.answer
  const cited = new Set((result.citations || []).map(String))
  const noAnswerCopy = result.reason === 'llm_provider_not_configured'
    ? 'Relevant passages were found, but answer generation is not configured yet. Add an LLM provider key to the backend environment to enable generated answers.'
    : result.reason === 'evidence_insufficient_or_verification_failed'
      ? 'I couldn’t verify a complete answer from the retrieved evidence. Review the passages below or try a more specific question.'
      : result.reason === 'invalid_or_missing_citations'
        ? 'The generated response did not include valid source citations, so it was withheld.'
        : result.reason === 'no_evidence_retrieved'
          ? 'No relevant passages were found. Try a broader or differently worded question.'
          : 'Here are the passages retrieved for your question.'
  return (
    <div className="response-content">
      {turn.action === 'retrieve' ? (
        <div className="answer-copy"><div className="answer-label"><Icon name="search" size={15} /> Retrieval results</div><p>{sources.length ? `Found ${sources.length} relevant ${sources.length === 1 ? 'passage' : 'passages'} in the indexed library.` : 'No matching passages were found.'}</p></div>
      ) : answer ? (
        <div className="answer-copy"><div className="answer-label"><span className="verified-symbol"><Icon name="check" size={13} /></span>{result.reason === 'verified' ? 'Evidence checked' : 'Answer'}</div><p className="answer-text">{answer}</p>{result.verification?.supported_claim_rate != null && <span className="confidence-line">{Math.round(result.verification.supported_claim_rate * 100)}% of claims supported by retrieved evidence</span>}</div>
      ) : (
        <div className="answer-copy answer-notice"><div className="answer-label"><Icon name="file" size={15} /> Evidence found</div><p>{noAnswerCopy}</p></div>
      )}
      {sources.length > 0 && <section className="sources-section"><div className="sources-heading"><span>Sources</span><span className="source-count">{String(sources.length).padStart(2, '0')}</span></div><div className="source-list">{sources.map((source, index) => <SourceCard key={source.chunk_id || index} source={source} index={index} cited={cited.has(String(source.chunk_id))} />)}</div></section>}
      {answer && <button className="copy-button" onClick={() => onCopy(answer)}><Icon name="copy" size={14} /> Copy answer</button>}
    </div>
  )
}

function App() {
  const [health, setHealth] = useState(null)
  const [healthLoading, setHealthLoading] = useState(true)
  const [mode, setMode] = useState('hybrid')
  const [topK, setTopK] = useState(5)
  const [action, setAction] = useState('ask')
  const [input, setInput] = useState('')
  const [turns, setTurns] = useState([])
  const [busy, setBusy] = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [toast, setToast] = useState('')
  const bottomRef = useRef(null)
  const fileRef = useRef(null)

  async function refreshHealth() {
    setHealthLoading(true)
    try {
      const response = await fetch(`${API_URL}/health`)
      if (!response.ok) throw new Error(`API returned ${response.status}`)
      setHealth(await response.json())
    } catch {
      setHealth(null)
    } finally {
      setHealthLoading(false)
    }
  }

  useEffect(() => {
    refreshHealth()
    const timer = window.setInterval(refreshHealth, 30000)
    return () => window.clearInterval(timer)
  }, [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [turns])

  useEffect(() => {
    if (!toast) return undefined
    const timer = window.setTimeout(() => setToast(''), 3600)
    return () => window.clearTimeout(timer)
  }, [toast])

  async function submitQuestion(event) {
    event?.preventDefault()
    const query = input.trim()
    if (!query || busy) return
    const id = `${Date.now()}-${Math.random().toString(16).slice(2)}`
    const selectedAction = action
    const selectedMode = mode
    const selectedTopK = topK
    setInput('')
    setBusy(true)
    setSidebarOpen(false)
    setTurns((existing) => [...existing, { id, query, action: selectedAction, loading: true }])
    try {
      const endpoint = selectedAction === 'ask' ? '/ask' : '/retrieve'
      const body = { query, top_k: selectedTopK, mode: selectedMode }
      if (selectedAction === 'ask') body.verify = true
      const response = await fetch(`${API_URL}${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      })
      const data = await response.json().catch(() => ({}))
      if (!response.ok) {
        const detail = typeof data.detail === 'string' ? data.detail : `Request failed with status ${response.status}`
        throw new Error(detail)
      }
      setTurns((existing) => existing.map((turn) => turn.id === id ? { ...turn, loading: false, result: data } : turn))
    } catch (error) {
      setTurns((existing) => existing.map((turn) => turn.id === id ? { ...turn, loading: false, error: error.message || 'Check that the API server is running.' } : turn))
    } finally {
      setBusy(false)
      refreshHealth()
    }
  }

  function startNewChat() {
    setTurns([])
    setInput('')
    setSidebarOpen(false)
  }

  async function uploadFile(event) {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return
    const form = new FormData()
    form.append('file', file)
    setToast(`Uploading ${file.name}…`)
    try {
      const response = await fetch(`${API_URL}/documents/upload`, { method: 'POST', body: form })
      const data = await response.json().catch(() => ({}))
      if (!response.ok) {
        if (response.status === 403) throw new Error('Uploads are disabled. Set VERIRAG_ALLOW_UPLOADS=true in the backend environment and restart it.')
        throw new Error(typeof data.detail === 'string' ? data.detail : `Upload failed (${response.status})`)
      }
      setToast(`${data.new_chunks || 0} passages added from ${file.name}`)
      refreshHealth()
    } catch (error) {
      setToast(error.message || 'Upload failed. Check that the API is running.')
    }
  }

  async function copyAnswer(answer) {
    try {
      await navigator.clipboard.writeText(answer)
      setToast('Answer copied to clipboard')
    } catch {
      setToast('Clipboard access is unavailable in this browser')
    }
  }

  const recent = [...turns].reverse().slice(0, 4)
  const online = Boolean(health?.bundle_loaded)
  const canAsk = input.trim().length > 0 && !busy

  return (
    <div className="app-shell">
      {sidebarOpen && <button className="mobile-scrim" aria-label="Close navigation" onClick={() => setSidebarOpen(false)} />}
      <aside className={`sidebar ${sidebarOpen ? 'sidebar-open' : ''}`}>
        <div className="brand-row">
          <div className="brand-mark"><Icon name="sparkle" size={22} /></div>
          <div className="brand-name">Veri<span>RAG</span><small>evidence workspace</small></div>
          <button className="icon-button sidebar-close" aria-label="Close navigation" onClick={() => setSidebarOpen(false)}><Icon name="close" /></button>
        </div>

        <button className="new-chat-button" onClick={startNewChat}><Icon name="plus" size={17} /> New conversation <span>⌘ K</span></button>

        <div className="sidebar-section">
          <div className="sidebar-label">WORKSPACE</div>
          <div className="library-card">
            <div className="library-icon"><Icon name="file" size={17} /></div>
            <div className="library-copy"><strong>Knowledge library</strong><span>{online ? `${Number(health.chunk_count || 0).toLocaleString()} passages indexed` : 'Waiting for backend'}</span></div>
            <span className={`library-indicator ${online ? 'is-ready' : ''}`} />
          </div>
          <button className="upload-link" onClick={() => fileRef.current?.click()}><span className="upload-plus">+</span> Add documents <span className="upload-type">PDF · TXT · MD</span></button>
          <input ref={fileRef} className="visually-hidden" type="file" accept=".pdf,.txt,.md,.rst,.html,.htm" onChange={uploadFile} />
        </div>

        <div className="sidebar-section settings-section">
          <div className="sidebar-label">RETRIEVAL SETTINGS</div>
          <div className="mode-list" role="group" aria-label="Retrieval method">
            {[['hybrid', 'Hybrid search', 'Dense + keyword'], ['dense', 'Semantic search', 'Meaning based'], ['bm25', 'Keyword search', 'Exact terms']].map(([value, label, sub]) => (
              <button key={value} className={`mode-option ${mode === value ? 'mode-active' : ''}`} onClick={() => setMode(value)} aria-pressed={mode === value}>
                <span className={`mode-radio ${mode === value ? 'radio-active' : ''}`}>{mode === value && <i />}</span>
                <span className="mode-copy"><strong>{label}</strong><small>{sub}</small></span>
              </button>
            ))}
          </div>
          <div className="topk-control"><div><label htmlFor="top-k">Sources to retrieve</label><span>{topK}</span></div><input id="top-k" type="range" min="3" max="10" value={topK} onChange={(event) => setTopK(Number(event.target.value))} /></div>
        </div>

        <div className="sidebar-section recent-section">
          <div className="sidebar-label">RECENT</div>
          {recent.length ? recent.map((turn) => <button className="recent-item" key={turn.id} title={turn.query} onClick={() => { setInput(turn.query); setSidebarOpen(false) }}><Icon name="search" size={14} /><span>{turn.query}</span></button>) : <p className="recent-empty">Your recent questions will show up here.</p>}
        </div>

        <div className="sidebar-bottom">
          <div className="api-status-card">
            <div className="api-status-top"><span className={`status-dot ${online ? 'dot-online' : 'dot-offline'}`} /><strong>{online ? 'API connected' : 'API not connected'}</strong><button onClick={refreshHealth} aria-label="Refresh API status"><Icon name="refresh" size={14} /></button></div>
            <div className="api-details"><span>Answer generation</span><span className={health?.llm_configured ? 'detail-ready' : 'detail-muted'}>{health?.llm_configured ? 'Ready' : 'Not configured'}</span></div>
            <div className="api-url">{API_URL.replace(/^https?:\/\//, '')}</div>
          </div>
          <div className="sidebar-footer"><span className="footer-shield"><Icon name="check" size={13} /></span><span>Answers are grounded in your sources</span></div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="topbar-left"><button className="icon-button menu-button" aria-label="Open navigation" onClick={() => setSidebarOpen(true)}><Icon name="menu" /></button><span className="topbar-context">Workspace</span><span className="topbar-separator">/</span><span className="topbar-current">Ask your library</span></div>
          <div className="topbar-right"><StatusPill health={health} loading={healthLoading} /><div className="avatar" aria-label="VeriRAG user">N</div></div>
        </header>

        <section className={`conversation ${turns.length ? 'conversation-active' : 'conversation-empty'}`}>
          {turns.length === 0 ? (
            <div className="welcome-wrap">
              <div className="welcome-eyebrow"><span className="eyebrow-line" /> YOUR RESEARCH, WITH RECEIPTS <span className="eyebrow-line" /></div>
              <div className="welcome-mark"><Icon name="sparkle" size={27} /></div>
              <h1>Ask a question.<br /><em>See the evidence.</em></h1>
              <p className="welcome-description">Search across your knowledge base and get answers tied to the passages that support them.</p>
              <div className="prompt-grid">
                {PROMPTS.map((prompt, index) => <button key={prompt} className="prompt-card" onClick={() => setInput(prompt)}><span className="prompt-index">0{index + 1}</span><span>{prompt}</span><Icon name="arrow" size={15} /></button>)}
              </div>
              <div className="trust-note"><span className="trust-icon"><Icon name="check" size={13} /></span>Every answer is checked against retrieved evidence</div>
            </div>
          ) : (
            <div className="thread">
              {turns.map((turn) => <article className="turn" key={turn.id}>
                <div className="user-question"><div className="user-avatar">N</div><div><div className="message-meta">YOU <span>·</span> {turn.action === 'ask' ? 'ASK' : 'RETRIEVE'}</div><p>{turn.query}</p></div></div>
                <div className="assistant-response"><div className="assistant-mark"><Icon name="sparkle" size={17} /></div><div className="assistant-body"><div className="message-meta assistant-meta">VERIRAG <span>·</span> {turn.loading ? 'WORKING' : turn.error ? 'UNAVAILABLE' : 'RESPONSE'}</div><ResponseBlock turn={turn} onCopy={copyAnswer} /></div></div>
              </article>)}
              <div ref={bottomRef} className="thread-end" />
            </div>
          )}
        </section>

        <div className={`composer-wrap ${turns.length ? 'composer-thread' : ''}`}>
          <form className="composer" onSubmit={submitQuestion}>
            <textarea value={input} onChange={(event) => setInput(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); submitQuestion() } }} placeholder="Ask anything about your documents…" rows={2} aria-label="Question" />
            <div className="composer-bottom"><div className="composer-actions"><div className="action-switch" role="group" aria-label="Response type"><button type="button" className={action === 'ask' ? 'action-selected' : ''} onClick={() => setAction('ask')}><Icon name="sparkle" size={14} /> Answer</button><button type="button" className={action === 'retrieve' ? 'action-selected' : ''} onClick={() => setAction('retrieve')}><Icon name="search" size={14} /> Sources only</button></div><span className="mode-hint">{mode === 'hybrid' ? 'Hybrid search' : mode === 'dense' ? 'Semantic search' : 'Keyword search'} · {topK} sources</span></div><button className="send-button" type="submit" disabled={!canAsk} aria-label={busy ? 'Searching' : action === 'ask' ? 'Ask VeriRAG' : 'Search sources'}>{busy ? <span className="send-spinner" /> : <Icon name="send" size={17} />}</button></div>
          </form>
          <div className="composer-footnote">VeriRAG can make mistakes. Check the cited passages before relying on an answer.</div>
        </div>
      </main>

      {toast && <div className="toast" role="status"><span className="toast-mark"><Icon name="check" size={14} /></span>{toast}</div>}
    </div>
  )
}

createRoot(document.getElementById('root')).render(<React.StrictMode><App /></React.StrictMode>)
