import React from 'react';
import { SensorTelemetry, TabId } from '../types/grain';

interface NavigationProps {
  activeTab: TabId;
  onSelectTab: (tab: TabId) => void;
  telemetry: SensorTelemetry;
  rejectedCount: number;
}

const NAV_ITEMS: Array<{ id: TabId; label: string; icon: string; badge?: boolean }> = [
  { id: 'analyze', label: 'Analyze', icon: 'document_scanner' },
  { id: 'dashboard', label: 'Dashboard', icon: 'bar_chart_4_bars' },
  { id: 'defects', label: 'Defects', icon: 'biotech', badge: true },
  { id: 'train', label: 'Train', icon: 'model_training' },
  { id: 'reports', label: 'Reports', icon: 'description' },
];

export const Navigation: React.FC<NavigationProps> = ({
  activeTab,
  onSelectTab,
  telemetry,
  rejectedCount,
}) => {
  return (
    <>
      {/* Desktop Left Navigation Rail */}
      <aside
        aria-label="Primary Navigation"
        className="hidden lg:flex fixed left-0 top-16 bottom-0 w-60 bg-surface-container-low/75 border-r border-outline-variant/30 p-4 flex-col justify-between z-40"
      >
        <div className="flex flex-col gap-1.5">
          <span className="px-3 py-1.5 font-code text-[11px] uppercase tracking-wider text-on-surface-variant">
            Terminal North • Silo 4B
          </span>
          {NAV_ITEMS.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={isActive ? 'page' : undefined}
                onClick={() => onSelectTab(item.id)}
                className={`w-full flex items-center justify-between px-3.5 py-3 rounded-xl transition-all duration-150 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary ${
                  isActive
                    ? 'bg-primary-container text-on-primary font-semibold shadow-sm'
                    : 'text-on-surface-variant hover:bg-surface-container hover:text-on-surface'
                }`}
              >
                <span className="flex items-center gap-3">
                  <span className="material-symbols-outlined text-xl">{item.icon}</span>
                  <span className="font-headline text-sm tracking-tight whitespace-nowrap">
                    {item.label}
                  </span>
                </span>
                {item.badge && rejectedCount > 0 && (
                  <span
                    className={`font-code text-[11px] font-bold px-1.5 py-0.5 rounded-full ${
                      isActive
                        ? 'bg-secondary-container text-on-secondary-container'
                        : 'bg-error-container text-on-error-container'
                    }`}
                  >
                    {rejectedCount}
                  </span>
                )}
              </button>
            );
          })}
        </div>

        {/* Station Calibration Card in Desktop Sidebar */}
        <div className="bg-surface-container-lowest rounded-xl p-3.5 shadow-sm flex flex-col gap-2">
          <div className="flex items-center justify-between">
            <span className="font-code text-[11px] text-on-surface-variant uppercase">
              CAM-01 Status
            </span>
            <span className="text-[11px] font-semibold text-secondary">ISO-7971</span>
          </div>
          <div className="grid grid-cols-2 gap-2 pt-1 text-xs">
            <div>
              <span className="block font-code text-[10px] text-on-surface-variant">Lux</span>
              <span className="font-metric font-semibold text-on-surface">
                {telemetry.lensLux}lx
              </span>
            </div>
            <div>
              <span className="block font-code text-[10px] text-on-surface-variant">Spectrum</span>
              <span className="font-metric font-semibold text-secondary">
                {telemetry.spectralTempK}K
              </span>
            </div>
          </div>
          <div className="pt-2 border-t border-outline-variant/30 flex items-center justify-between text-[11px] font-code text-on-surface-variant">
            <span>AG-4091</span>
            <span className="text-secondary font-semibold">Synced</span>
          </div>
        </div>
      </aside>

      {/* Mobile Bottom Tab Bar (Faithful to Stitch Inspector_Dashboard.html) */}
      <nav
        aria-label="Mobile Bottom Navigation"
        className="lg:hidden fixed bottom-0 left-0 right-0 z-50 pb-safe bg-surface/90 backdrop-blur-xl shadow-[0_-2px_12px_rgba(0,0,0,0.05)]"
      >
        <div className="flex items-center justify-around h-20 px-1 gap-1">
          {NAV_ITEMS.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={isActive ? 'page' : undefined}
                onClick={() => onSelectTab(item.id)}
                className={`relative flex-1 flex flex-col items-center justify-center gap-1 h-14 px-1 rounded-xl transition-all duration-200 active:scale-95 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary ${
                  isActive
                    ? 'bg-primary-container text-on-primary font-semibold shadow-sm'
                    : 'text-on-surface-variant hover:text-on-surface'
                }`}
              >
                <span className="material-symbols-outlined text-2xl">{item.icon}</span>
                <span className="font-code text-[0.6875rem] leading-4 tracking-tight whitespace-nowrap">
                  {item.label}
                </span>
              </button>
            );
          })}
        </div>
      </nav>
    </>
  );
};
