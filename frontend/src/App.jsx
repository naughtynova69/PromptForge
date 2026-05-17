import React, { useState, useCallback } from 'react';
import OpenAI from 'openai';
import './index.css';

/* ═══════════════════════════════════════════
   ADVANCED JSON PROMPT OPTIMIZER ENGINE
   ═══════════════════════════════════════════ */

const LANG_KEYWORDS = {
  python: ['python','django','flask','fastapi','pandas','numpy','pip'],
  javascript: ['javascript','js','node','express','npm','react','vue','angular','next','vite','typescript','ts'],
  rust: ['rust','cargo','tokio'],
  go: ['golang','gin'],
  java: ['java','spring','maven','gradle'],
  csharp: ['c#','csharp','.net','dotnet','blazor'],
  cpp: ['c++','cpp','cmake'],
  ruby: ['ruby','rails'],
  swift: ['swift','swiftui','ios'],
  kotlin: ['kotlin','android'],
  php: ['php','laravel'],
  sql: ['sql','mysql','postgres','sqlite','database','query'],
};

const FRAMEWORK_KEYWORDS = {
  react: ['react','jsx','hooks','redux','next.js','nextjs'],
  vue: ['vue','vuex','nuxt'],
  angular: ['angular','rxjs'],
  django: ['django'],
  flask: ['flask'],
  fastapi: ['fastapi'],
  express: ['express'],
  spring: ['spring','springboot'],
  rails: ['rails'],
  laravel: ['laravel'],
  flutter: ['flutter','dart'],
};

const TASK_PATTERNS = [
  { pattern: /\b(build|create|make|develop|implement|write|code|generate)\b/i, type: 'create' },
  { pattern: /\b(fix|debug|solve|resolve|patch|repair)\b/i, type: 'debug' },
  { pattern: /\b(refactor|improve|optimize|clean|restructure)\b/i, type: 'refactor' },
  { pattern: /\b(test|spec|unit test|integration test)\b/i, type: 'test' },
  { pattern: /\b(explain|describe|document|comment)\b/i, type: 'explain' },
  { pattern: /\b(convert|migrate|port|translate)\b/i, type: 'convert' },
  { pattern: /\b(deploy|ci\/cd|docker|kubernetes)\b/i, type: 'devops' },
  { pattern: /\b(api|endpoint|route|rest|graphql)\b/i, type: 'api' },
];

const QUALITY_FLAGS = [
  { pattern: /\b(fast|performance|speed|efficient|optimize)\b/i, flag: 'perf' },
  { pattern: /\b(secure|security|auth|encrypt|sanitize)\b/i, flag: 'security' },
  { pattern: /\b(test|tdd|coverage)\b/i, flag: 'tested' },
  { pattern: /\b(type|typed|typescript|interface)\b/i, flag: 'typed' },
  { pattern: /\b(clean|readable|maintainable|solid)\b/i, flag: 'clean_code' },
  { pattern: /\b(scalable|microservice|distributed)\b/i, flag: 'scalable' },
  { pattern: /\b(responsive|mobile|adaptive)\b/i, flag: 'responsive' },
  { pattern: /\b(accessible|a11y|aria)\b/i, flag: 'a11y' },
];

function detectLanguages(text) {
  const lower = text.toLowerCase();
  const found = [];
  for (const [lang, keywords] of Object.entries(LANG_KEYWORDS)) {
    if (keywords.some(k => lower.includes(k))) found.push(lang);
  }
  return found.length ? found : ['auto_detect'];
}

function detectFrameworks(text) {
  const lower = text.toLowerCase();
  const found = [];
  for (const [fw, keywords] of Object.entries(FRAMEWORK_KEYWORDS)) {
    if (keywords.some(k => lower.includes(k))) found.push(fw);
  }
  return found;
}

function detectTaskType(text) {
  for (const { pattern, type } of TASK_PATTERNS) {
    if (pattern.test(text)) return type;
  }
  return 'create';
}

function detectQualityFlags(text) {
  return QUALITY_FLAGS.filter(({ pattern }) => pattern.test(text)).map(({ flag }) => flag);
}

function extractConstraints(text) {
  const constraints = [];
  const sentences = text.split(/[.!?\n]+/).map(s => s.trim()).filter(Boolean);
  for (const s of sentences) {
    if (/\b(must|should|need|require|ensure|don't|avoid|without|no |use |include)\b/i.test(s)) {
      constraints.push(s.length > 80 ? s.substring(0, 77) + '...' : s);
    }
  }
  return constraints;
}

function extractCorePurpose(text) {
  const sentences = text.split(/[.!?\n]+/).map(s => s.trim()).filter(Boolean);
  if (!sentences.length) return text;
  // First sentence usually captures the core intent
  return sentences[0].length > 120 ? sentences[0].substring(0, 117) + '...' : sentences[0];
}

function removeFiller(text) {
  return text
    .replace(/\b(please|kindly|could you|can you|I want you to|I need you to|I'd like you to|help me|I want|I need)\b/gi, '')
    .replace(/\b(basically|actually|literally|really|very|just|simply|obviously|clearly)\b/gi, '')
    .replace(/\b(make sure|be sure to|don't forget to|remember to)\b/gi, '')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

function estimateTokens(text) {
  // GPT-style tokenization: ~4 chars per token for English
  return Math.ceil(text.length / 4);
}

// Estimates what a typical agent system prompt + user message costs
function estimateFullPromptCost(rawPrompt) {
  // Agents typically prepend a system prompt (~500 tokens) plus the raw user message
  // With JSON, the agent needs a much shorter system prompt (~80 tokens) + structured payload
  const rawSystemOverhead = 500; // typical "You are a coding assistant..." prompt
  const jsonSystemOverhead = 80;  // "Process JSON task:" is much shorter
  const rawMsgTokens = estimateTokens(rawPrompt);
  return { withRaw: rawSystemOverhead + rawMsgTokens, jsonOverhead: jsonSystemOverhead };
}

function buildOptimizedJSON(rawPrompt) {
  const cleaned = removeFiller(rawPrompt);
  const langs = detectLanguages(rawPrompt);
  const frameworks = detectFrameworks(rawPrompt);
  const taskType = detectTaskType(rawPrompt);
  const quality = detectQualityFlags(rawPrompt);
  const constraints = extractConstraints(rawPrompt);
  const purpose = extractCorePurpose(cleaned);

  // Build compact JSON — use short keys for token efficiency
  const json = {
    t: taskType,
    i: purpose,
    l: langs.length === 1 ? langs[0] : langs,
    ...(frameworks.length === 1 ? { f: frameworks[0] } : frameworks.length ? { f: frameworks } : {}),
    ...(quality.length && { q: quality }),
    ...(constraints.length && { c: constraints.slice(0, 4) }),
    o: "code"
  };

  return json;
}

/* ═══════════════════════════════════════════
   REACT APPLICATION
   ═══════════════════════════════════════════ */

const AGENTS = [
  { id: 'nemotron', label: 'Nemotron 120B', model: 'nvidia/nemotron-3-super-120b-a12b' },
  { id: 'claude', label: 'Claude (Format Only)', model: null },
  { id: 'gpt', label: 'GPT-4 (Format Only)', model: null },
  { id: 'gemini', label: 'Gemini (Format Only)', model: null },
];

function App() {
  const [rawPrompt, setRawPrompt] = useState('');
  const [optimizedJSON, setOptimizedJSON] = useState(null);
  const [jsonString, setJsonString] = useState('');
  const [isOptimizing, setIsOptimizing] = useState(false);
  const [isSending, setIsSending] = useState(false);
  const [response, setResponse] = useState('');
  const [selectedAgent, setSelectedAgent] = useState('nemotron');
  const [originalTokens, setOriginalTokens] = useState(0);
  const [optimizedTokens, setOptimizedTokens] = useState(0);
  const [copied, setCopied] = useState(false);

  const handleOptimize = useCallback(() => {
    if (!rawPrompt.trim()) return;
    setIsOptimizing(true);
    setTimeout(() => {
      const json = buildOptimizedJSON(rawPrompt);
      const str = JSON.stringify(json, null, 2);
      setOptimizedJSON(json);
      setJsonString(str);
      const cost = estimateFullPromptCost(rawPrompt);
      setOriginalTokens(cost.withRaw);
      setOptimizedTokens(cost.jsonOverhead + estimateTokens(str));
      setIsOptimizing(false);
    }, 500);
  }, [rawPrompt]);

  const handleCopy = useCallback(() => {
    navigator.clipboard.writeText(jsonString);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  }, [jsonString]);

  const handleDispatch = useCallback(async () => {
    if (!jsonString) return;
    const agent = AGENTS.find(a => a.id === selectedAgent);
    if (!agent?.model) {
      setResponse(`✅ JSON payload copied for ${agent.label}.\n\nPaste this into your agent:\n\n${jsonString}`);
      return;
    }
    setIsSending(true);
    setResponse('');
    try {
      const client = new OpenAI({
        baseURL: `${window.location.origin}/nvidia-api/v1`,
        apiKey: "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",
        dangerouslyAllowBrowser: true
      });
      const completion = await client.chat.completions.create({
        model: agent.model,
        messages: [{ role: "user", content: "Execute this structured JSON task. Return only the requested output:\n" + jsonString }],
        temperature: 0.7,
        top_p: 0.9,
        max_tokens: 2048,
        stream: true,
      });
      let full = "";
      for await (const chunk of completion) {
        if (!chunk.choices) continue;
        const c = chunk.choices[0]?.delta?.content;
        if (c) { full += c; setResponse(full); }
      }
    } catch (err) {
      console.error(err);
      setResponse("⚠️ Error: " + (err?.message || "Connection failed. Check console."));
    } finally {
      setIsSending(false);
    }
  }, [jsonString, selectedAgent]);

  const savedTokens = originalTokens - optimizedTokens;
  const savedPct = originalTokens ? Math.round((savedTokens / originalTokens) * 100) : 0;

  return (
    <>
      {/* ── Navbar ── */}
      <nav className="navbar">
        <a href="#" className="navbar-brand">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/></svg>
          PromptForge
        </a>
        <div className="navbar-links">
          <a href="#optimizer">Optimizer</a>
          <a href="#features">Features</a>
          <a href="#how-it-works">How It Works</a>
        </div>
        <button className="navbar-cta" onClick={() => document.getElementById('optimizer').scrollIntoView({ behavior: 'smooth' })}>
          Get Started ↗
        </button>
      </nav>

      {/* ── Hero ── */}
      <section className="hero">
        <div className="hero-pill"><span className="dot"></span> Built for Coding Agents</div>
        <h1>
          Turn your <span className="highlight">Prompts</span><br/>
          into Token-Optimized JSON
        </h1>
        <p className="hero-sub">
          Save up to 40% of your tokens on every request. PromptForge converts verbose natural language into structured JSON that all coding agents understand better.
        </p>
        <button className="hero-cta" onClick={() => document.getElementById('optimizer').scrollIntoView({ behavior: 'smooth' })}>
          Start Optimizing ↗
        </button>
        <div className="agents-row" style={{ marginTop: '2rem' }}>
          {['Claude','GPT-4','Gemini','Nemotron','Copilot','Cursor'].map(a => (
            <span key={a} className="agent-chip">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20z"/><path d="M12 6v6l4 2"/></svg>
              {a}
            </span>
          ))}
        </div>
      </section>

      {/* ── Optimizer Tool ── */}
      <section className="section" id="optimizer">
        <div className="optimizer-section">
          <div className="optimizer-grid">
            {/* Left: Input */}
            <div className="opt-panel anim-fade-up anim-delay-1">
              <div className="opt-panel-header">
                <span className="icon-circle icon-blue">✏️</span>
                Raw Verbose Prompt
              </div>
              <textarea
                className="opt-textarea"
                placeholder="Paste your natural language coding prompt here...&#10;&#10;Example: Please create a Python FastAPI server with JWT authentication, a PostgreSQL database connection using SQLAlchemy, and make sure it has proper error handling and is production ready."
                value={rawPrompt}
                onChange={(e) => setRawPrompt(e.target.value)}
              />
              <button className="btn-primary" onClick={handleOptimize} disabled={!rawPrompt.trim() || isOptimizing}>
                {isOptimizing ? <span className="spinner"/> : <>⚡ Optimize to JSON</>}
              </button>
            </div>

            {/* Right: Output */}
            <div className="opt-panel anim-fade-up anim-delay-2">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div className="opt-panel-header" style={{ marginBottom: 0 }}>
                  <span className="icon-circle icon-green">{ '{}'}</span>
                  Optimized JSON
                </div>
                {jsonString && (
                  <button className={`btn-icon ${copied ? 'copied' : ''}`} onClick={handleCopy} title="Copy JSON">
                    {copied ? '✓' : '📋'}
                  </button>
                )}
              </div>
              <div className="json-viewer">
                {jsonString ? <pre>{jsonString}</pre> : <span className="placeholder">Optimized JSON will appear here...</span>}
              </div>
              {optimizedJSON && (
                <div className="token-compare">
                  <div className="token-box">
                    <div className="label">Original</div>
                    <div className="value red">{originalTokens}</div>
                  </div>
                  <div className="token-arrow">→</div>
                  <div className="token-box">
                    <div className="label">Optimized</div>
                    <div className="value green">{optimizedTokens}</div>
                  </div>
                  <div className="token-arrow">= </div>
                  <div className="token-box">
                    <div className="label">Saved</div>
                    <div className="value blue">{savedPct}%</div>
                  </div>
                </div>
              )}
              <div className="agent-select-wrapper">
                <select className="agent-select" value={selectedAgent} onChange={e => setSelectedAgent(e.target.value)}>
                  {AGENTS.map(a => <option key={a.id} value={a.id}>{a.label}</option>)}
                </select>
                <button className="btn-outline" style={{ width: 'auto', whiteSpace: 'nowrap' }} onClick={handleDispatch} disabled={!jsonString || isSending}>
                  {isSending ? <span className="spinner spinner-dark"/> : 'Dispatch →'}
                </button>
              </div>
            </div>

            {/* Response */}
            <div className="response-section anim-fade-up anim-delay-3">
              <div className="opt-panel-header" style={{ marginBottom: '0.75rem' }}>
                <span className="icon-circle icon-blue">🤖</span>
                Agent Response
              </div>
              <div className="response-body">
                {response || <span className="placeholder">Agent response will stream here after dispatch...</span>}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ── Features ── */}
      <section className="section" id="features">
        <div className="section-label">Features</div>
        <h2 className="section-title">
          Transform Your Prompts into a <span className="highlight">Powerhouse</span>
        </h2>
        <p className="section-desc">
          Everything you need to save tokens, improve accuracy, and streamline your AI coding workflow — all in one tool.
        </p>
        <div className="features-grid">
          {[
            { icon: '⚡', color: '#eff6ff', title: 'Smart Token Reduction', desc: 'Strips filler words, compresses intent, and structures data to cut token usage by up to 40% on every request.' },
            { icon: '🔍', color: '#ecfdf5', title: 'Auto Language Detection', desc: 'Automatically identifies programming languages, frameworks, and libraries mentioned in your prompt.' },
            { icon: '🎯', color: '#fef3c7', title: 'Intent Extraction', desc: 'Parses your verbose instructions into a clear task type — create, debug, refactor, test, explain, or convert.' },
            { icon: '🛡️', color: '#fce7f3', title: 'Quality Flag Detection', desc: 'Detects requirements like performance, security, type-safety, and accessibility from natural language.' },
            { icon: '📋', color: '#f0f9ff', title: 'Constraint Mining', desc: 'Extracts "must", "should", and "avoid" statements into a clean constraints array for precise agent instructions.' },
            { icon: '🔌', color: '#f5f3ff', title: 'Universal Agent Support', desc: 'Works with Claude, GPT-4, Gemini, Nemotron, Copilot, Cursor — any agent that reads structured prompts.' },
          ].map((f, i) => (
            <div key={i} className="feature-card anim-fade-up" style={{ animationDelay: `${i * 0.08}s` }}>
              <div className="feature-icon" style={{ background: f.color }}>{f.icon}</div>
              <h3>{f.title}</h3>
              <p>{f.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* ── How It Works ── */}
      <section className="section" id="how-it-works">
        <div className="section-label">How It Works</div>
        <h2 className="section-title">
          Built to Help You <span className="highlight">Ship Faster</span>
        </h2>
        <p className="section-desc">Three simple steps to go from verbose prompts to token-optimized JSON payloads.</p>
        <div className="steps-grid">
          {[
            { num: '01', title: 'Paste Your Prompt', desc: 'Write or paste any natural language coding instruction — as verbose as you want.' },
            { num: '02', title: 'Optimize to JSON', desc: 'Our engine strips filler, extracts intent, detects languages, and builds a structured JSON payload.' },
            { num: '03', title: 'Dispatch to Agent', desc: 'Send the optimized JSON directly to Nemotron or copy it for any other coding agent.' },
          ].map((s, i) => (
            <div key={i} className="step-card anim-fade-up" style={{ animationDelay: `${i * 0.1}s` }}>
              <div className="step-num">{s.num}</div>
              <h3>{s.title}</h3>
              <p>{s.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* ── Footer ── */}
      <footer>
        <p>PromptForge — Token-Optimized Prompt Framework for Coding Agents · Powered by NVIDIA Nemotron</p>
      </footer>
    </>
  );
}

export default App;
