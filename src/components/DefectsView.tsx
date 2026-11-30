import React, { useState } from 'react';
import { STITCH_ASSETS } from '../data/grainData';
import { GrainBatch, GradeStatus, KernelMarker } from '../types/grain';

interface DefectsViewProps {
  batches: GrainBatch[];
  selectedBatchId: string;
  onSelectBatchId: (id: string) => void;
  onUpdateBatchGrade: (batchId: string, grade: GradeStatus, note: string) => void;
  onPromoteToTraining: (batch: GrainBatch) => void;
}

type DefectFilter = 'all' | 'sound' | 'cracked' | 'discolored' | 'foreign';

export const DefectsView: React.FC<DefectsViewProps> = ({
  batches,
  selectedBatchId,
  onSelectBatchId,
  onUpdateBatchGrade,
  onPromoteToTraining,
}) => {
  const activeBatch = batches.find((b) => b.id === selectedBatchId) ?? batches[0];
  const [filter, setFilter] = useState<DefectFilter>('all');
  const [selectedMarker, setSelectedMarker] = useState<KernelMarker | null>(
    activeBatch?.markers[0] ?? null
  );
  const [imgError, setImgError] = useState(false);

  if (!activeBatch) {
    return null;
  }

  const visibleMarkers = activeBatch.markers.filter((m) =>
    filter === 'all' ? true : m.category === filter
  );

  const metrics = [
    {
      label: 'Moisture Content',
      value: `${activeBatch.moisturePct.toFixed(1)}%`,
      limit: '≤ 13.5%',
      status: activeBatch.moisturePct <= 13.5 ? 'Pass' : activeBatch.moisturePct <= 14.8 ? 'Review' : 'Fail',
    },
    {
      label: 'Broken Kernels',
      value: `${activeBatch.brokenPct.toFixed(1)}%`,
      limit: '≤ 2.5%',
      status: activeBatch.brokenPct <= 2.5 ? 'Pass' : activeBatch.brokenPct <= 5.0 ? 'Review' : 'Fail',
    },
    {
      label: 'Chalky / Immature',
      value: `${activeBatch.chalkyPct.toFixed(1)}%`,
      limit: '≤ 2.0%',
      status: activeBatch.chalkyPct <= 2.0 ? 'Pass' : 'Review',
    },
    {
      label: 'Heat / Discolored',
      value: `${activeBatch.discolorPct.toFixed(1)}%`,
      limit: '≤ 3.0%',
      status: activeBatch.discolorPct <= 3.0 ? 'Pass' : 'Fail',
    },
    {
      label: 'Foreign Material',
      value: `${activeBatch.foreignMatterPct.toFixed(1)}%`,
      limit: '≤ 1.0%',
      status: activeBatch.foreignMatterPct <= 1.0 ? 'Pass' : activeBatch.foreignMatterPct <= 2.0 ? 'Review' : 'Fail',
    },
    {
      label: 'Test Weight',
      value: `${activeBatch.testWeightKgHl.toFixed(1)} kg/hL`,
      limit: '≥ 72.0',
      status: activeBatch.testWeightKgHl >= 72.0 ? 'Pass' : 'Review',
    },
  ];

  return (
    <div className="flex flex-col w-full max-w-[1200px] mx-auto px-4 lg:px-6 pt-2 pb-8 gap-4">
      {/* Lot Switcher Strip */}
      <section className="bg-surface-container-low rounded-xl p-4 shadow-sm flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <span className="font-code text-xs uppercase tracking-wider text-on-surface-variant">
              Kernel Morphology &amp; Dockage Lab
            </span>
            <h1 className="font-headline text-[1.25rem] font-semibold text-on-surface mt-0.5">
              {activeBatch.title} — Defect Inspection
            </h1>
          </div>

          <div className="flex items-center gap-2">
            <span
              className={`px-2.5 py-1 rounded-full text-xs font-bold uppercase ${
                activeBatch.grade === 'Premium'
                  ? 'bg-secondary-container text-on-secondary-container'
                  : activeBatch.grade === 'Good'
                  ? 'bg-primary-fixed text-on-primary-fixed'
                  : activeBatch.grade === 'Average'
                  ? 'bg-tertiary-fixed text-on-tertiary-fixed'
                  : 'bg-error-container text-on-error-container'
              }`}
            >
              {activeBatch.grade}
            </span>
            <span className="font-metric text-xl font-bold text-on-surface">
              {activeBatch.score.toFixed(1)}
              <span className="text-xs font-normal text-on-surface-variant"> /100</span>
            </span>
          </div>
        </div>

        {/* Horizontal Lot Selector */}
        <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar pb-1">
          {batches.map((b) => {
            const isSelected = b.id === activeBatch.id;
            return (
              <button
                key={b.id}
                type="button"
                onClick={() => {
                  onSelectBatchId(b.id);
                  setSelectedMarker(b.markers[0] ?? null);
                }}
                className={`px-3 py-1.5 rounded-lg text-xs font-code whitespace-nowrap flex items-center gap-1.5 transition-all flex-shrink-0 ${
                  isSelected
                    ? 'bg-primary text-on-primary font-semibold shadow-sm'
                    : 'bg-surface-container-lowest text-on-surface-variant hover:bg-surface-container'
                }`}
              >
                <span
                  className={`w-1.5 h-1.5 rounded-full ${
                    b.grade === 'Premium' || b.grade === 'Good'
                      ? 'bg-secondary-fixed-dim'
                      : b.grade === 'Average'
                      ? 'bg-tertiary-fixed-dim'
                      : 'bg-error'
                  }`}
                />
                <span>{b.title}</span>
              </button>
            );
          })}
        </div>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        {/* Left: Optical Defect Overlay Map */}
        <section className="lg:col-span-6 bg-surface-container-lowest rounded-xl overflow-hidden shadow-sm">
          <div className="p-3.5 border-b border-outline-variant/25 flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-headline text-[1.0625rem] font-semibold text-on-surface">
              Segmented Kernel Field
            </h2>
            <div className="flex items-center gap-1 flex-wrap">
              {(
                [
                  { id: 'all', label: 'All' },
                  { id: 'sound', label: 'Plump' },
                  { id: 'cracked', label: 'Cracked' },
                  { id: 'discolored', label: 'Discolor' },
                  { id: 'foreign', label: 'Foreign' },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setFilter(tab.id)}
                  className={`px-2 py-1 rounded-md font-code text-[11px] transition-colors ${
                    filter === tab.id
                      ? 'bg-primary text-on-primary font-semibold'
                      : 'bg-surface-container text-on-surface-variant hover:text-on-surface'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          <div className="relative w-full h-64 bg-surface-container-highest overflow-hidden">
            {!imgError ? (
              <img
                src={STITCH_ASSETS.grainMacro}
                alt={`Macro optical frame for ${activeBatch.title}`}
                referrerPolicy="no-referrer"
                onError={() => setImgError(true)}
                className="w-full h-full object-cover"
              />
            ) : (
              <div className="w-full h-full bg-gradient-to-br from-primary-container to-surface-dim flex items-center justify-center text-on-primary font-code text-sm">
                {activeBatch.title} Optical Frame
              </div>
            )}

            {visibleMarkers.map((marker) => {
              const active = selectedMarker?.id === marker.id;
              return (
                <button
                  key={marker.id}
                  type="button"
                  onClick={() => setSelectedMarker(marker)}
                  style={{ left: `${marker.xPercent}%`, top: `${marker.yPercent}%` }}
                  className={`absolute -translate-x-1/2 -translate-y-1/2 px-2 py-1 rounded-md font-code text-xs shadow-md flex items-center gap-1.5 transition-transform ${
                    active ? 'scale-105 ring-2 ring-primary' : 'hover:scale-105'
                  } ${
                    marker.category === 'sound'
                      ? 'bg-surface-container-lowest/95 text-secondary'
                      : marker.category === 'cracked'
                      ? 'bg-surface-container-lowest/95 text-tertiary'
                      : 'bg-surface-container-lowest/95 text-error'
                  }`}
                >
                  <span
                    className={`w-2 h-2 rounded-full ${
                      marker.category === 'sound'
                        ? 'bg-secondary'
                        : marker.category === 'cracked'
                        ? 'bg-tertiary-fixed-dim'
                        : 'bg-error'
                    }`}
                  />
                  <span className="whitespace-nowrap">{marker.label}</span>
                </button>
              );
            })}

            <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/60 via-transparent to-transparent p-3 flex items-center justify-between text-on-primary font-code text-xs pointer-events-none">
              <span>{activeBatch.kernelsSampled.toLocaleString()} kernels sampled</span>
              <span>{activeBatch.location}</span>
            </div>
          </div>

          {/* Selected Kernel Telemetry Card */}
          <div className="p-3.5 bg-surface-container-low/60">
            {selectedMarker ? (
              <div className="flex flex-col gap-1">
                <div className="flex items-center justify-between">
                  <span className="font-code text-xs font-bold text-on-surface">
                    {selectedMarker.label}
                  </span>
                  <span className="font-code text-xs text-secondary font-semibold">
                    {selectedMarker.confidence}% AI conf · {selectedMarker.sizeMm}mm
                  </span>
                </div>
                <p className="text-xs text-on-surface-variant">{selectedMarker.note}</p>
              </div>
            ) : (
              <p className="text-xs text-on-surface-variant">
                No markers match the selected filter layer.
              </p>
            )}
          </div>
        </section>

        {/* Right: Tolerance Table & Disposition Controls */}
        <section className="lg:col-span-6 flex flex-col gap-4">
          <div className="bg-surface-container-lowest rounded-xl p-4 shadow-sm">
            <h2 className="font-headline text-[1.0625rem] font-semibold text-on-surface mb-3">
              FGIS / ISO-7971 Defect Thresholds
            </h2>
            <div className="divide-y divide-outline-variant/25">
              {metrics.map((m) => (
                <div key={m.label} className="py-2.5 flex items-center justify-between gap-3">
                  <div>
                    <span className="text-sm font-medium text-on-surface block">{m.label}</span>
                    <span className="font-code text-xs text-on-surface-variant">
                      Spec limit: {m.limit}
                    </span>
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="font-metric text-base font-semibold text-on-surface">
                      {m.value}
                    </span>
                    <span
                      className={`font-code text-[11px] font-bold px-2 py-0.5 rounded-full ${
                        m.status === 'Pass'
                          ? 'bg-secondary-container text-on-secondary-container'
                          : m.status === 'Review'
                          ? 'bg-tertiary-fixed text-on-tertiary-fixed'
                          : 'bg-error-container text-on-error-container'
                      }`}
                    >
                      {m.status}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Inspector Disposition Card */}
          <div className="bg-surface-container-lowest rounded-xl p-4 shadow-sm flex flex-col gap-3">
            <div>
              <h3 className="font-headline text-base font-semibold text-on-surface">
                Inspector Disposition Override
              </h3>
              <p className="text-xs text-on-surface-variant mt-0.5">
                {activeBatch.inspectorNotes}
              </p>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
              {(
                [
                  { grade: 'Premium', note: 'Inspector AG-4091 verified lot as Premium Export Quality.' },
                  { grade: 'Good', note: 'Inspector AG-4091 cleared lot as Good Standard Grade.' },
                  { grade: 'Average', note: 'Inspector AG-4091 routed lot to Average / Blending Silo.' },
                  { grade: 'Poor', note: 'Inspector AG-4091 flagged lot as Poor / Dockage Quarantine.' },
                ] as const
              ).map((item) => {
                const isCurrent = activeBatch.grade === item.grade;
                return (
                  <button
                    key={item.grade}
                    type="button"
                    onClick={() => onUpdateBatchGrade(activeBatch.id, item.grade, item.note)}
                    className={`py-2.5 px-2 rounded-xl text-xs font-semibold transition-all ${
                      isCurrent
                        ? item.grade === 'Poor'
                          ? 'bg-error text-on-error shadow-sm'
                          : item.grade === 'Average'
                          ? 'bg-tertiary text-on-tertiary shadow-sm'
                          : 'bg-primary text-on-primary shadow-sm'
                        : 'bg-surface-container hover:bg-surface-container-high text-on-surface'
                    }`}
                  >
                    {item.grade}
                  </button>
                );
              })}
            </div>

            <div className="pt-2 border-t border-outline-variant/25 flex items-center justify-between gap-2">
              <span className="font-code text-[11px] text-on-surface-variant">
                Use this verified lot to refine model weights
              </span>
              <button
                type="button"
                onClick={() => onPromoteToTraining(activeBatch)}
                className="px-3 py-1.5 rounded-lg bg-surface-container hover:bg-surface-container-high text-primary font-code text-xs font-semibold flex items-center gap-1 transition-colors"
              >
                <span className="material-symbols-outlined text-sm">model_training</span>
                <span>Add to Training Set</span>
              </button>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
