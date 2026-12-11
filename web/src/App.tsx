import { useState } from 'react';
import { BenchmarkLab } from './components/BenchmarkLab';
import { Playground } from './components/Playground';
import { Simulator } from './components/Simulator';
import { tr } from './lib/i18n';
import type { Lang } from './lib/types';

type Tab = 'playground' | 'simulator' | 'benchmarks';

const TABS: { id: Tab; labelKey: 'tabPlayground' | 'tabSimulator' | 'tabBenchmarks'; hintKey: 'tabPlaygroundHint' | 'tabSimulatorHint' | 'tabBenchmarksHint'; testId: string }[] = [
  { id: 'playground', labelKey: 'tabPlayground', hintKey: 'tabPlaygroundHint', testId: 'tab-playground' },
  { id: 'simulator', labelKey: 'tabSimulator', hintKey: 'tabSimulatorHint', testId: 'tab-simulator' },
  { id: 'benchmarks', labelKey: 'tabBenchmarks', hintKey: 'tabBenchmarksHint', testId: 'tab-benchmarks' },
];

function BrandMark() {
  return (
    <svg width="26" height="26" viewBox="0 0 100 100" aria-hidden="true">
      <rect x="12" y="26" width="48" height="13" rx="3" fill="#10b981" />
      <rect x="12" y="47" width="32" height="13" rx="3" fill="#f59e0b" />
      <rect x="12" y="68" width="19" height="13" rx="3" fill="#f43f5e" />
      <rect x="68" y="26" width="20" height="55" rx="4" fill="none" stroke="#2a3c55" strokeWidth="5" />
    </svg>
  );
}

export default function App() {
  const [lang, setLang] = useState<Lang>('en');
  const [tab, setTab] = useState<Tab>('playground');

  return (
    <div>
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <span className="brand-mark">
              <BrandMark />
            </span>
            <span>
              <span className="brand-title">
                subq<span className="accent">-</span>code<span className="accent">-</span>archivist
              </span>
              <span className="brand-tag" style={{ display: 'block' }}>
                {tr(lang, 'appTagline')}
              </span>
            </span>
          </div>
          <span className="topbar-spacer" />
          <div className="lang-toggle" role="group" aria-label="Language / Язык">
            <button
              type="button"
              className={lang === 'en' ? 'active' : ''}
              aria-pressed={lang === 'en'}
              data-testid="lang-en"
              onClick={() => setLang('en')}
            >
              EN
            </button>
            <button
              type="button"
              className={lang === 'ru' ? 'active' : ''}
              aria-pressed={lang === 'ru'}
              data-testid="lang-ru"
              onClick={() => setLang('ru')}
            >
              RU
            </button>
          </div>
          <a
            className="gh-link"
            href="https://github.com/QRpeachKZ/subq-code-archivist"
            target="_blank"
            rel="noreferrer"
          >
            GitHub ↗
          </a>
        </div>
      </header>

      <main className="page">
        <nav className="tabs" role="tablist" aria-label="Views">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={tab === t.id}
              className={`tab-btn${tab === t.id ? ' active' : ''}`}
              data-testid={t.testId}
              onClick={() => setTab(t.id)}
            >
              <span className="tab-name">{tr(lang, t.labelKey)}</span>
              <span className="tab-hint">{tr(lang, t.hintKey)}</span>
            </button>
          ))}
        </nav>

        {tab === 'playground' && <Playground lang={lang} />}
        {tab === 'simulator' && <Simulator lang={lang} />}
        {tab === 'benchmarks' && <BenchmarkLab lang={lang} />}

        <footer className="footer">
          <span className="mono">subq-code-archivist</span> — {tr(lang, 'footerNote')}
        </footer>
      </main>
    </div>
  );
}
