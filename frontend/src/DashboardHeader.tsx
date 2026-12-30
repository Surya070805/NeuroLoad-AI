import { useEffect, useState } from 'react';

export type NavPage = 'replay' | 'explorer' | 'datasets' | 'lab' | 'sessions' | 'deployment';

const NAV_ITEMS: { id: NavPage; label: string; href: string }[] = [
  { id: 'replay', label: 'EEG replay', href: '/' },
  { id: 'explorer', label: 'Signal Explorer', href: '/explorer' },
  { id: 'datasets', label: 'Datasets', href: '/datasets' },
  { id: 'lab', label: 'Model Lab', href: '/lab' },
  { id: 'sessions', label: 'Sessions', href: '/sessions' },
  { id: 'deployment', label: 'Deployment', href: '/deployment' },
];

export function DashboardHeader({
  sessions = false,
  active,
}: {
  sessions?: boolean;
  active?: NavPage;
}) {
  const current: NavPage = active ?? (sessions ? 'sessions' : 'replay');
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    try {
      return window.localStorage.getItem('neuroload-theme') === 'light' ? 'light' : 'dark';
    } catch {
      return 'dark';
    }
  });

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem('neuroload-theme', theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  return (
    <header className="masthead">
      <div className="wrap brand-row">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true"><i /><i /><i /><i /></span>
          NeuroLoad <strong>AI</strong>
        </div>
        <nav className="dashboard-nav" aria-label="Dashboard">
          {NAV_ITEMS.map((item) => (
            <a
              key={item.id}
              href={item.href}
              aria-current={current === item.id ? 'page' : undefined}
            >
              {item.label}
            </a>
          ))}
        </nav>
        <div className="header-right">
          <button
            className="theme-toggle"
            type="button"
            onClick={() => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))}
            aria-label="Toggle color theme"
          >
            {theme === 'dark' ? 'Light' : 'Dark'}
          </button>
          <span className="research">Research prototype</span>
        </div>
      </div>
    </header>
  );
}
