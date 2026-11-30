import React, { useMemo, useState } from 'react';
import { CropType, GrainBatch, GradeStatus } from '../types/grain';

interface ReportsViewProps {
  batches: GrainBatch[];
  onInspectBatch: (batchId: string) => void;
  onOpenSummaryModal: () => void;
}

export const ReportsView: React.FC<ReportsViewProps> = ({
  batches,
  onInspectBatch,
  onOpenSummaryModal,
}) => {
  const [search, setSearch] = useState('');
  const [cropFilter, setCropFilter] = useState<'All' | CropType>('All');
  const [gradeFilter, setGradeFilter] = useState<'All' | GradeStatus>('All');

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return batches.filter((b) => {
      const matchesCrop = cropFilter === 'All' || b.crop === cropFilter;
      const matchesGrade = gradeFilter === 'All' || b.grade === gradeFilter;
      const matchesQuery =
        !q ||
        b.title.toLowerCase().includes(q) ||
        b.variety.toLowerCase().includes(q) ||
        b.location.toLowerCase().includes(q);
      return matchesCrop && matchesGrade && matchesQuery;
    });
  }, [batches, search, cropFilter, gradeFilter]);

  const handleExportCsv = () => {
    const headers = [
      'Lot ID',
      'Crop',
      'Variety',
      'Source',
      'Grade',
      'Score',
      'Moisture %',
      'Broken %',
      'Discolor %',
      'Foreign Matter %',
      'Tons',
      'Timestamp',
    ];
    const rows = filtered.map((b) => [
      b.id,
      b.crop,
      `"${b.variety}"`,
      `"${b.location}"`,
      b.grade,
      b.score.toFixed(1),
      b.moisturePct.toFixed(1),
      b.brokenPct.toFixed(1),
      b.discolorPct.toFixed(1),
      b.foreignMatterPct.toFixed(1),
      b.weightTons.toFixed(1),
      `"${b.timestampLabel}"`,
    ]);
    const csv = [headers.join(','), ...rows.map((r) => r.join(','))].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `smart-grain-audit-log-${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex flex-col w-full max-w-[1200px] mx-auto px-4 lg:px-6 pt-2 pb-8 gap-4">
      {/* Header Banner */}
      <section className="bg-surface-container-low rounded-xl p-4 shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <span className="font-code text-xs uppercase tracking-wider text-on-surface-variant">
            Terminal North • Compliance Archive
          </span>
          <h1 className="font-headline text-[1.25rem] font-semibold text-on-surface mt-0.5">
            Analysis History &amp; Audit Reports
          </h1>
          <p className="text-[0.8125rem] text-on-surface-variant">
            {filtered.length} of {batches.length} active intake lots shown
          </p>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          <button
            type="button"
            onClick={handleExportCsv}
            className="px-3.5 py-2 rounded-xl bg-surface-container-lowest hover:bg-surface-container text-on-surface text-xs font-semibold shadow-sm flex items-center gap-1.5 transition-colors"
          >
            <span className="material-symbols-outlined text-base">table_view</span>
            <span>Export CSV</span>
          </button>
          <button
            type="button"
            onClick={onOpenSummaryModal}
            className="px-3.5 py-2 rounded-xl bg-primary hover:bg-primary-container text-on-primary text-xs font-semibold shadow-sm flex items-center gap-1.5 transition-colors"
          >
            <span className="material-symbols-outlined text-base">picture_as_pdf</span>
            <span>Weekly Certificate</span>
          </button>
        </div>
      </section>

      {/* Filter & Search Bar */}
      <section className="bg-surface-container-lowest rounded-xl p-3.5 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div className="relative flex-1">
          <span className="material-symbols-outlined text-on-surface-variant text-lg absolute left-3 top-1/2 -translate-y-1/2">
            search
          </span>
          <input
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search lot ID, cultivar, truck, or railcar..."
            className="w-full pl-9 pr-3 py-2 rounded-lg bg-surface-container-low text-sm text-on-surface placeholder:text-on-surface-variant/70 focus:outline-none focus:ring-2 focus:ring-primary"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 bg-surface-container p-1 rounded-lg">
            {(['All', 'Rice', 'Wheat', 'Maize', 'Millet'] as const).map((c) => (
              <button
                key={c}
                type="button"
                onClick={() => setCropFilter(c)}
                className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${
                  cropFilter === c
                    ? 'bg-surface-container-lowest text-primary font-semibold shadow-xs'
                    : 'text-on-surface-variant hover:text-on-surface'
                }`}
              >
                {c}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1 bg-surface-container p-1 rounded-lg">
            {(['All', 'Premium', 'Good', 'Average', 'Poor'] as const).map((g) => (
              <button
                key={g}
                type="button"
                onClick={() => setGradeFilter(g)}
                className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${
                  gradeFilter === g
                    ? 'bg-primary text-on-primary font-semibold shadow-xs'
                    : 'text-on-surface-variant hover:text-on-surface'
                }`}
              >
                {g}
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Audit Log List / Table */}
      <section className="bg-surface-container-lowest rounded-xl shadow-sm overflow-hidden">
        {filtered.length === 0 ? (
          <div className="p-8 text-center flex flex-col items-center gap-2">
            <span className="material-symbols-outlined text-4xl text-on-surface-variant">
              inventory_2
            </span>
            <p className="font-headline text-base font-semibold text-on-surface">
              No matching intake lots
            </p>
            <p className="text-xs text-on-surface-variant">
              Adjust your search query or clear the commodity and grade filters.
            </p>
            <button
              type="button"
              onClick={() => {
                setSearch('');
                setCropFilter('All');
                setGradeFilter('All');
              }}
              className="mt-2 px-3 py-1.5 rounded-lg bg-surface-container text-primary text-xs font-semibold"
            >
              Reset Filters
            </button>
          </div>
        ) : (
          <div className="divide-y divide-outline-variant/25">
            {filtered.map((batch) => {
              const isPremiumOrGood = batch.grade === 'Premium' || batch.grade === 'Good';
              const isAverage = batch.grade === 'Average';
              return (
                <div
                  key={batch.id}
                  className="p-3.5 hover:bg-surface-container-low/50 transition-colors flex flex-col sm:flex-row sm:items-center justify-between gap-3"
                >
                  <div className="flex items-start sm:items-center gap-3 min-w-0">
                    <div
                      className={`w-10 h-10 rounded-lg flex items-center justify-center flex-shrink-0 ${
                        isPremiumOrGood
                          ? 'bg-secondary-container/40 text-on-secondary-container'
                          : isAverage
                          ? 'bg-tertiary-fixed text-tertiary'
                          : 'bg-error-container text-error'
                      }`}
                    >
                      <span className="material-symbols-outlined">
                        {isPremiumOrGood ? 'verified' : isAverage ? 'warning' : 'fmd_bad'}
                      </span>
                    </div>
                    <div className="min-w-0">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className="font-headline text-base font-semibold text-on-surface">
                          {batch.title}
                        </span>
                        <span
                          className={`px-2 py-0.5 rounded-full text-[0.6875rem] font-bold uppercase ${
                            batch.grade === 'Premium'
                              ? 'bg-secondary-container text-on-secondary-container'
                              : batch.grade === 'Good'
                              ? 'bg-primary-fixed text-on-primary-fixed'
                              : isAverage
                              ? 'bg-tertiary-fixed text-on-tertiary-fixed'
                              : 'bg-error-container text-on-error-container'
                          }`}
                        >
                          {batch.grade}
                        </span>
                      </div>
                      <p className="text-xs text-on-surface-variant truncate">
                        {batch.variety} · {batch.location} · {batch.weightTons}t · {batch.timestampLabel}
                      </p>
                    </div>
                  </div>

                  <div className="flex items-center justify-between sm:justify-end gap-4 font-code text-xs">
                    <div className="flex items-center gap-3 text-on-surface-variant">
                      <span>Moist {batch.moisturePct}%</span>
                      <span>Brk {batch.brokenPct}%</span>
                      <span
                        className={`font-metric text-base font-bold ${
                          isPremiumOrGood
                            ? 'text-secondary'
                            : isAverage
                            ? 'text-tertiary'
                            : 'text-error'
                        }`}
                      >
                        {batch.score.toFixed(1)}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => onInspectBatch(batch.id)}
                      className="px-3 py-1.5 rounded-lg bg-surface-container hover:bg-surface-container-high text-primary font-semibold flex items-center gap-1 transition-colors"
                    >
                      <span>Inspect</span>
                      <span className="material-symbols-outlined text-xs">chevron_right</span>
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
};
