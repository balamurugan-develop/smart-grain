import React, { useMemo, useState } from 'react';
import { CROP_COMPOSITION, STITCH_ASSETS, WEEKLY_ACTIVITY } from '../data/grainData';
import { CropType, GrainBatch, HybridModelState, SensorTelemetry } from '../types/grain';

interface DashboardViewProps {
  batches: GrainBatch[];
  telemetry: SensorTelemetry;
  activeModel: HybridModelState;
  onQuickScan: () => void;
  onOpenTrain: () => void;
  onInspectBatch: (batchId: string) => void;
  onOpenReports: () => void;
  onOpenSummaryModal: () => void;
  onOpenCalibrationModal: () => void;
  onOpenStandardsModal: () => void;
}

type SpectrumMode = 'RGB+NIR' | 'NIR' | 'DEFECT';

export const DashboardView: React.FC<DashboardViewProps> = ({
  batches,
  telemetry,
  activeModel,
  onQuickScan,
  onOpenTrain,
  onInspectBatch,
  onOpenReports,
  onOpenSummaryModal,
  onOpenCalibrationModal,
  onOpenStandardsModal,
}) => {
  const [selectedCrop, setSelectedCrop] = useState<CropType | null>(null);
  const [showStratDetails, setShowStratDetails] = useState(false);
  const [selectedDayIndex, setSelectedDayIndex] = useState<number>(3); // Peak Thursday
  const [spectrumMode, setSpectrumMode] = useState<SpectrumMode>('RGB+NIR');
  const [macroImgError, setMacroImgError] = useState(false);

  // Baseline historical 7-day totals (1,428 = 1,192 + 184 + 52) plus delta from live session mutations
  const triageStats = useMemo(() => {
    const baseTotal = 1421;
    const gradeA =
      1188 + batches.filter((b) => b.grade === 'Premium' || b.grade === 'Good').length;
    const gradeB = 182 + batches.filter((b) => b.grade === 'Average').length;
    const rejected = 51 + batches.filter((b) => b.grade === 'Poor').length;
    const total = baseTotal + batches.length;

    return {
      total,
      gradeA,
      gradeAPct: ((gradeA / total) * 100).toFixed(1),
      gradeB,
      gradeBPct: ((gradeB / total) * 100).toFixed(1),
      rejected,
      rejectedPct: ((rejected / total) * 100).toFixed(1),
    };
  }, [batches]);

  const activeDay = WEEKLY_ACTIVITY[selectedDayIndex];
  const activeCropInfo = CROP_COMPOSITION.find((c) => c.crop === selectedCrop);

  return (
    <div className="flex flex-col w-full max-w-[1200px] mx-auto px-4 lg:px-6 pt-2 pb-8 gap-4 lg:gap-5">
      {/* Top Row on Desktop: Station Status + Visual AgTech Inspection Banner */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-stretch">
        {/* Top Station Context & Hero Status Bar */}
        <section className="lg:col-span-7 flex">
          <div className="w-full bg-surface-container-low rounded-xl p-4 shadow-sm flex flex-col justify-between">
            <div className="flex items-start justify-between gap-2">
              <div className="flex flex-col min-w-0">
                <div className="flex items-center gap-1.5 text-on-surface-variant">
                  <span className="material-symbols-outlined text-base text-secondary">
                    warehouse
                  </span>
                  <span className="font-code text-xs uppercase tracking-wider text-on-surface-variant truncate">
                    Terminal North • Silo 4B
                  </span>
                </div>
                <h1 className="font-headline text-[1.125rem] leading-6 font-semibold text-on-surface mt-1 tracking-tight truncate">
                  Operational Dashboard
                </h1>
                <div className="flex flex-wrap items-center gap-2 mt-2">
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-secondary-container text-on-secondary-container text-[0.6875rem] font-bold uppercase tracking-wider">
                    <span className="w-1.5 h-1.5 rounded-full bg-secondary animate-ping" />
                    Optical Live Ready
                  </span>
                  <span className="text-[0.8125rem] text-on-surface-variant">
                    Calibrated ISO-7971
                  </span>
                </div>
              </div>

              <button
                type="button"
                id="quickScanBtn"
                onClick={onQuickScan}
                className="flex-shrink-0 flex items-center gap-1.5 px-3.5 py-2.5 bg-primary text-on-primary rounded-xl text-[0.8125rem] font-semibold shadow-md hover:bg-primary-container active:scale-95 transition-all whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
              >
                <span className="material-symbols-outlined text-lg">add_circle</span>
                <span>Scan</span>
              </button>
            </div>

            {/* Quick Session Live Telemetry Strip */}
            <div className="mt-4 pt-3 grid grid-cols-3 gap-2 text-center bg-surface-container-lowest rounded-xl p-2.5 shadow-sm">
              <div className="flex flex-col items-center">
                <span className="font-code text-[0.75rem] text-on-surface-variant">
                  Ambient RH
                </span>
                <span className="font-metric text-[1.25rem] leading-6 font-semibold text-on-surface mt-0.5">
                  {telemetry.ambientRh.toFixed(1)}
                  <span className="text-xs font-normal">%</span>
                </span>
              </div>
              <div className="flex flex-col items-center">
                <span className="font-code text-[0.75rem] text-on-surface-variant">
                  Lens Lux
                </span>
                <span className="font-metric text-[1.25rem] leading-6 font-semibold text-on-surface mt-0.5">
                  {telemetry.lensLux}
                  <span className="text-xs font-normal">lx</span>
                </span>
              </div>
              <div className="flex flex-col items-center">
                <span className="font-code text-[0.75rem] text-on-surface-variant">
                  Spectral Temp
                </span>
                <span className="font-metric text-[1.25rem] leading-6 font-semibold text-secondary mt-0.5">
                  {telemetry.spectralTempK}
                  <span className="text-xs font-normal">K</span>
                </span>
              </div>
            </div>
          </div>
        </section>

        {/* Visual AgTech Inspection Preview Banner */}
        <section className="lg:col-span-5 flex">
          <div className="w-full relative overflow-hidden rounded-xl bg-primary text-on-primary p-4 shadow-md flex flex-col justify-between">
            <div className="relative z-10 flex flex-col justify-between h-full">
              <div>
                <div className="flex items-center justify-between mb-2">
                  <span className="px-2 py-0.5 rounded-full bg-secondary-container text-on-secondary-container text-[0.6875rem] font-bold tracking-wider uppercase">
                    {activeModel.version} · {activeModel.rfAccuracyPct}%
                  </span>
                  <span className="material-symbols-outlined text-secondary-fixed">grain</span>
                </div>
                <h2 className="font-headline text-[1.125rem] leading-6 font-semibold text-on-primary max-w-[78%]">
                  Real-Time Grain Kernel Morphology
                </h2>
                <p className="text-[0.8125rem] text-primary-fixed mt-1">
                  Multi-spectral anomaly classification at 120 FPS
                </p>
              </div>
              <div className="mt-4 flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <div className="flex -space-x-2 overflow-hidden">
                    <span className="inline-flex h-6 w-6 rounded-full bg-secondary-container text-on-secondary-container items-center justify-center text-xs font-bold">
                      R
                    </span>
                    <span className="inline-flex h-6 w-6 rounded-full bg-tertiary-fixed text-on-tertiary-fixed items-center justify-center text-xs font-bold">
                      W
                    </span>
                    <span className="inline-flex h-6 w-6 rounded-full bg-surface-container-high text-on-surface items-center justify-center text-xs font-bold">
                      M
                    </span>
                  </div>
                  <span className="font-code text-xs text-on-primary-container">
                    {activeModel.sampleCount} Samples · {activeModel.rfTreesCount} Trees
                  </span>
                </div>
                <button
                  type="button"
                  onClick={onOpenTrain}
                  className="px-2.5 py-1.5 rounded-lg bg-secondary-container text-on-secondary-fixed hover:bg-secondary-fixed text-xs font-bold flex items-center gap-1 shadow-xs active:scale-95 transition-all whitespace-nowrap"
                >
                  <span className="material-symbols-outlined text-sm">model_training</span>
                  <span>Train</span>
                </button>
              </div>
            </div>
            <div className="absolute -right-6 -bottom-6 w-36 h-36 rounded-full bg-secondary/20 blur-2xl pointer-events-none" />
            <div className="absolute right-3 top-3 opacity-15 pointer-events-none">
              <span className="material-symbols-outlined text-8xl">biotech</span>
            </div>
          </div>
        </section>
      </div>

      {/* 2x2 (4-up on lg) Metric Cards Grid */}
      <section>
        <div className="flex items-center justify-between mb-2">
          <h2 className="font-headline text-[1.125rem] font-semibold text-on-surface">
            Weekly Quality Triage
          </h2>
          <span className="font-code text-xs text-on-surface-variant">LOTS: #8800–8952</span>
        </div>
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5 lg:gap-3">
          {/* Metric 1: Total Analyses */}
          <div className="bg-surface-container-lowest p-3 rounded-xl shadow-sm flex flex-col justify-between">
            <div className="flex items-center justify-between mb-1.5">
              <div className="w-8 h-8 rounded-lg bg-surface-container-high flex items-center justify-center text-primary">
                <span className="material-symbols-outlined text-xl">analytics</span>
              </div>
              <span className="inline-flex items-center text-secondary text-[0.6875rem] font-bold">
                <span className="material-symbols-outlined text-xs">trending_up</span>+12%
              </span>
            </div>
            <div>
              <span className="text-[0.8125rem] text-on-surface-variant block">
                Total Analyses
              </span>
              <span className="font-metric text-[1.25rem] text-on-surface font-semibold tracking-tight">
                {triageStats.total.toLocaleString()}
              </span>
            </div>
            <div className="mt-2 pt-1.5 flex items-center justify-between text-on-surface-variant font-code text-xs">
              <span>7-Day Volume</span>
              <span className="text-on-surface">98.4% cap</span>
            </div>
          </div>

          {/* Metric 2: Premium Quality */}
          <div className="bg-surface-container-lowest p-3 rounded-xl shadow-sm flex flex-col justify-between">
            <div className="flex items-center justify-between mb-1.5">
              <div className="w-8 h-8 rounded-lg bg-secondary-container/40 flex items-center justify-center text-on-secondary-container">
                <span className="material-symbols-outlined text-xl">verified</span>
              </div>
              <span className="px-1.5 py-0.5 rounded-full bg-secondary-container text-on-secondary-container text-[0.6875rem] font-semibold">
                {triageStats.gradeAPct}%
              </span>
            </div>
            <div>
              <span className="text-[0.8125rem] text-on-surface-variant block">
                Good / Premium
              </span>
              <span className="font-metric text-[1.25rem] text-on-secondary-container font-semibold tracking-tight">
                {triageStats.gradeA.toLocaleString()}
              </span>
            </div>
            <div className="mt-2 pt-1.5 flex items-center justify-between text-on-surface-variant font-code text-xs">
              <span>Grade A Certified</span>
              <span className="text-secondary font-semibold">Pass</span>
            </div>
          </div>

          {/* Metric 3: Medium / Average */}
          <div className="bg-surface-container-lowest p-3 rounded-xl shadow-sm flex flex-col justify-between">
            <div className="flex items-center justify-between mb-1.5">
              <div className="w-8 h-8 rounded-lg bg-tertiary-fixed flex items-center justify-center text-tertiary">
                <span className="material-symbols-outlined text-xl">warning</span>
              </div>
              <span className="px-1.5 py-0.5 rounded-full bg-tertiary-fixed text-on-tertiary-fixed text-[0.6875rem] font-semibold">
                {triageStats.gradeBPct}%
              </span>
            </div>
            <div>
              <span className="text-[0.8125rem] text-on-surface-variant block">
                Medium Grade
              </span>
              <span className="font-metric text-[1.25rem] text-tertiary font-semibold tracking-tight">
                {triageStats.gradeB.toLocaleString()}
              </span>
            </div>
            <div className="mt-2 pt-1.5 flex items-center justify-between text-on-surface-variant font-code text-xs">
              <span>Feed / Blend Lot</span>
              <span className="text-tertiary-fixed-dim font-semibold">Review</span>
            </div>
          </div>

          {/* Metric 4: Poor / Defective */}
          <div className="bg-surface-container-lowest p-3 rounded-xl shadow-sm flex flex-col justify-between">
            <div className="flex items-center justify-between mb-1.5">
              <div className="w-8 h-8 rounded-lg bg-error-container flex items-center justify-center text-on-error-container">
                <span className="material-symbols-outlined text-xl">cancel</span>
              </div>
              <span className="px-1.5 py-0.5 rounded-full bg-error-container text-on-error-container text-[0.6875rem] font-semibold">
                {triageStats.rejectedPct}%
              </span>
            </div>
            <div>
              <span className="text-[0.8125rem] text-on-surface-variant block">
                Poor / Defective
              </span>
              <span className="font-metric text-[1.25rem] text-error font-semibold tracking-tight">
                {triageStats.rejected.toLocaleString()}
              </span>
            </div>
            <div className="mt-2 pt-1.5 flex items-center justify-between text-on-surface-variant font-code text-xs">
              <span>Dockage Flag</span>
              <span className="text-error font-semibold">Rejected</span>
            </div>
          </div>
        </div>
      </section>

      {/* Middle Row on Desktop: Quality Stratification + Weekly Activity */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Grain Quality Distribution Chart Widget */}
        <section className="bg-surface-container-lowest rounded-xl p-4 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-3">
              <div>
                <h2 className="font-headline text-[1.125rem] font-semibold text-on-surface">
                  Quality Stratification
                </h2>
                <p className="text-[0.8125rem] text-on-surface-variant">
                  Class breakdown across current harvest intake
                </p>
              </div>
              <button
                type="button"
                aria-label="Toggle distribution details"
                onClick={() => setShowStratDetails((prev) => !prev)}
                className={`p-1.5 rounded-lg transition-colors ${
                  showStratDetails
                    ? 'bg-primary text-on-primary'
                    : 'text-on-surface-variant hover:text-primary hover:bg-surface-container'
                }`}
              >
                <span className="material-symbols-outlined text-xl">tune</span>
              </button>
            </div>

            {/* Segmented Distribution Horizontal Stack */}
            <div className="w-full flex flex-col gap-1.5 my-2">
              <div className="w-full h-4 rounded-full overflow-hidden flex bg-surface-container-high shadow-inner">
                <div
                  className="h-full bg-secondary transition-all"
                  style={{ width: '68%' }}
                  title="Premium: 68%"
                />
                <div
                  className="h-full bg-secondary-fixed-dim transition-all"
                  style={{ width: '15%' }}
                  title="Grade 1: 15%"
                />
                <div
                  className="h-full bg-tertiary-fixed-dim transition-all"
                  style={{ width: '13%' }}
                  title="Grade 2: 13%"
                />
                <div
                  className="h-full bg-error transition-all"
                  style={{ width: '4%' }}
                  title="Below Spec: 4%"
                />
              </div>
              <div className="grid grid-cols-4 gap-1 text-center font-code text-xs mt-1">
                <div className="flex flex-col items-center">
                  <span className="flex items-center gap-1 text-on-surface">
                    <span className="w-2 h-2 rounded-full bg-secondary" />
                    68%
                  </span>
                  <span className="text-on-surface-variant truncate w-full">Premium</span>
                </div>
                <div className="flex flex-col items-center">
                  <span className="flex items-center gap-1 text-on-surface">
                    <span className="w-2 h-2 rounded-full bg-secondary-fixed-dim" />
                    15%
                  </span>
                  <span className="text-on-surface-variant truncate w-full">Grade 1</span>
                </div>
                <div className="flex flex-col items-center">
                  <span className="flex items-center gap-1 text-on-surface">
                    <span className="w-2 h-2 rounded-full bg-tertiary-fixed-dim" />
                    13%
                  </span>
                  <span className="text-on-surface-variant truncate w-full">Grade 2</span>
                </div>
                <div className="flex flex-col items-center">
                  <span className="flex items-center gap-1 text-on-surface">
                    <span className="w-2 h-2 rounded-full bg-error" />
                    4%
                  </span>
                  <span className="text-on-surface-variant truncate w-full">Sub-spec</span>
                </div>
              </div>
            </div>
          </div>

          {showStratDetails && (
            <div className="mt-2 p-2.5 rounded-lg bg-surface-container-low text-xs font-code text-on-surface-variant flex flex-wrap items-center justify-between gap-2">
              <span>Export Grade Avg Score: 92.8 / 100</span>
              <span className="text-secondary font-semibold">1,428t Total Intake</span>
            </div>
          )}

          {/* Circular Doughnut Visual & Crop Composition */}
          <div className="mt-4 pt-3 flex items-center justify-between gap-4 border-t border-outline-variant/25">
            <div className="relative w-24 h-24 flex-shrink-0 flex items-center justify-center">
              <svg className="w-24 h-24 -rotate-90" viewBox="0 0 36 36">
                <circle
                  className="text-surface-container"
                  cx="18"
                  cy="18"
                  fill="none"
                  r="14"
                  stroke="currentColor"
                  strokeWidth="4.5"
                />
                {CROP_COMPOSITION.map((item) => {
                  const dimmed = selectedCrop && selectedCrop !== item.crop;
                  return (
                    <circle
                      key={item.crop}
                      cx="18"
                      cy="18"
                      fill="none"
                      r="14"
                      stroke={item.strokeColor}
                      strokeDasharray={item.dash}
                      strokeDashoffset={item.offset}
                      strokeWidth={selectedCrop === item.crop ? '5.5' : '4.5'}
                      opacity={dimmed ? 0.3 : 1}
                      className="transition-opacity duration-150 cursor-pointer"
                      onClick={() =>
                        setSelectedCrop((prev) => (prev === item.crop ? null : item.crop))
                      }
                    />
                  );
                })}
              </svg>
              <div className="absolute flex flex-col items-center justify-center pointer-events-none">
                <span className="font-metric text-[1.125rem] text-on-surface font-semibold leading-none">
                  {activeCropInfo ? `${activeCropInfo.pct}%` : '4'}
                </span>
                <span className="text-[0.6875rem] font-bold text-on-surface-variant uppercase mt-0.5">
                  {activeCropInfo ? activeCropInfo.crop : 'Crops'}
                </span>
              </div>
            </div>

            {/* Crop Legends */}
            <div className="flex-1 grid grid-cols-2 gap-y-2 gap-x-2">
              {CROP_COMPOSITION.map((item) => {
                const isSelected = selectedCrop === item.crop;
                return (
                  <button
                    key={item.crop}
                    type="button"
                    onClick={() =>
                      setSelectedCrop((prev) => (prev === item.crop ? null : item.crop))
                    }
                    className={`flex items-center gap-1.5 min-w-0 text-left rounded-lg px-1.5 py-1 transition-colors ${
                      isSelected ? 'bg-surface-container' : 'hover:bg-surface-container-low'
                    }`}
                  >
                    <div
                      className="w-2.5 h-2.5 rounded-full flex-shrink-0"
                      style={{ backgroundColor: item.color }}
                    />
                    <div className="truncate">
                      <span className="text-[0.8125rem] font-medium text-on-surface truncate block">
                        {item.crop}
                      </span>
                      <span className="font-code text-xs text-on-surface-variant font-semibold">
                        {item.pct}% • {item.tons}t
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        {/* Weekly Throughput & Activity Histogram */}
        <section className="bg-surface-container-lowest rounded-xl p-4 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-2">
              <div>
                <h2 className="font-headline text-[1.125rem] font-semibold text-on-surface">
                  Weekly Analysis Activity
                </h2>
                <span className="text-[0.8125rem] text-on-surface-variant">
                  Throughput surges on delivery days
                </span>
              </div>
              <div className="flex items-center gap-1 bg-surface-container px-2.5 py-1 rounded-lg">
                <span className="material-symbols-outlined text-secondary text-sm">speed</span>
                <span className="font-code text-xs font-semibold text-on-surface whitespace-nowrap">
                  48 batches/hr
                </span>
              </div>
            </div>

            {/* Bar Chart */}
            <div className="pt-6 pb-1">
              <div className="h-36 flex items-end justify-between gap-2 px-1">
                {WEEKLY_ACTIVITY.map((day, idx) => {
                  const isSelected = selectedDayIndex === idx;
                  return (
                    <button
                      key={`${day.dayFull}-${idx}`}
                      type="button"
                      onClick={() => setSelectedDayIndex(idx)}
                      aria-label={`${day.dayFull}: ${day.batches} batches`}
                      className="flex-1 h-full flex flex-col items-center justify-end gap-1.5 group focus-visible:outline-none"
                    >
                      <div
                        className={`w-full rounded-t-sm transition-all relative flex flex-col justify-end ${
                          day.isPeak || isSelected
                            ? 'bg-primary shadow-sm'
                            : 'bg-surface-container-high group-hover:bg-primary-container'
                        }`}
                        style={{ height: `${day.heightPct}%` }}
                      >
                        <span
                          className={`absolute -top-5 left-1/2 -translate-x-1/2 font-code text-xs px-1 rounded transition-opacity whitespace-nowrap ${
                            day.isPeak || isSelected
                              ? 'opacity-100 text-secondary font-bold bg-secondary-container/40'
                              : 'opacity-0 group-hover:opacity-100 text-on-surface font-semibold bg-surface shadow-xs'
                          }`}
                        >
                          {day.batches}
                        </span>
                      </div>
                      <span
                        className={`font-code text-xs ${
                          day.isPeak || isSelected
                            ? 'text-primary font-bold'
                            : 'text-on-surface-variant'
                        }`}
                      >
                        {day.dayShort}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          <div className="mt-3 pt-2.5 border-t border-outline-variant/25 flex flex-wrap items-center justify-between gap-2 text-on-surface-variant text-[0.8125rem]">
            <span className="flex items-center gap-1.5">
              <span className="w-1.5 h-1.5 rounded-full bg-secondary" />
              {activeDay.dayFull}: {activeDay.batches} batches ({activeDay.throughputRate}/hr · Avg{' '}
              {activeDay.avgScore})
            </span>
            <span className="font-code text-xs text-on-surface font-medium">
              99.1% Optical Uptime
            </span>
          </div>
        </section>
      </div>

      {/* Bottom Workspace Grid on Desktop: Active Sensor Viewport + Recent Analysis Queue */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        {/* Interactive Optical Sample Inspection Visual Card */}
        <section className="lg:col-span-5 bg-surface-container-lowest rounded-xl overflow-hidden shadow-sm">
          <div className="p-3 pb-2.5 flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0">
              <span className="material-symbols-outlined text-secondary">crop_free</span>
              <h2 className="font-headline text-[1.125rem] font-semibold text-on-surface truncate">
                Active Sensor Viewport
              </h2>
            </div>
            <div className="flex items-center gap-1 bg-surface-container p-0.5 rounded-lg">
              {(['RGB+NIR', 'NIR', 'DEFECT'] as SpectrumMode[]).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setSpectrumMode(mode)}
                  className={`px-2 py-0.5 rounded text-[11px] font-code transition-colors ${
                    spectrumMode === mode
                      ? 'bg-primary text-on-primary font-semibold'
                      : 'text-on-surface-variant hover:text-on-surface'
                  }`}
                >
                  {mode}
                </button>
              ))}
            </div>
          </div>

          {/* Visual Grain Canvas Simulation */}
          <div className="relative w-full h-52 lg:h-64 bg-surface-container-highest overflow-hidden">
            {!macroImgError ? (
              <img
                className={`w-full h-full object-cover transition-all duration-300 ${
                  spectrumMode === 'NIR'
                    ? 'grayscale contrast-125 brightness-95'
                    : spectrumMode === 'DEFECT'
                    ? 'saturate-50 contrast-125 brightness-90'
                    : ''
                }`}
                alt="High resolution macro agricultural photography of golden wheat grains and kernels arranged on an inspection tray"
                src={STITCH_ASSETS.grainMacro}
                referrerPolicy="no-referrer"
                onError={() => setMacroImgError(true)}
              />
            ) : (
              <div className="w-full h-full bg-gradient-to-br from-primary-container via-surface-dim to-tertiary-fixed flex flex-col items-center justify-center text-on-surface p-4">
                <span className="material-symbols-outlined text-4xl text-primary mb-1">
                  grain
                </span>
                <span className="font-code text-xs">CAM-01 Macro Tray • Wheat #W-8902</span>
              </div>
            )}

            {/* Augmented Detection Overlays */}
            <button
              type="button"
              onClick={() => onInspectBatch('W-8902')}
              className="absolute top-4 left-5 px-2 py-1 rounded bg-surface-container-lowest/90 backdrop-blur-md shadow-sm text-on-surface flex items-center gap-1.5 text-xs font-code hover:bg-surface-container-lowest transition-colors"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-secondary" />
              <span>Kernel #094 • Plump (98.6%)</span>
            </button>

            <button
              type="button"
              onClick={() => onInspectBatch('W-8902')}
              className="absolute bottom-9 right-6 px-2 py-1 rounded bg-surface-container-lowest/90 backdrop-blur-md shadow-sm text-error flex items-center gap-1.5 text-xs font-code hover:bg-surface-container-lowest transition-colors"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-error" />
              <span>Crack detected • 0.8mm</span>
            </button>

            <div className="absolute inset-0 bg-gradient-to-t from-black/55 via-transparent to-transparent pointer-events-none" />
            <div className="absolute bottom-2.5 left-3 right-3 flex items-center justify-between text-on-primary font-code text-xs">
              <span className="flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-full bg-secondary animate-pulse" />
                CAM-01 • 2160x1440 @ 60fps
              </span>
              <span>Scale: 100μm/px</span>
            </div>
          </div>
        </section>

        {/* Recent Analysis Queue */}
        <section className="lg:col-span-7">
          <div className="flex items-center justify-between mb-2">
            <div className="flex items-center gap-2">
              <h2 className="font-headline text-[1.125rem] font-semibold text-on-surface">
                Recent Analysis Queue
              </h2>
              <span className="px-2 py-0.5 rounded-full bg-primary-container text-on-primary-container text-[0.6875rem] font-bold uppercase tracking-wider">
                LIVE SYNC
              </span>
            </div>
            <button
              type="button"
              onClick={onOpenReports}
              className="text-[0.8125rem] text-secondary hover:text-primary font-semibold flex items-center gap-0.5 transition-colors"
            >
              <span>All Logs</span>
              <span className="material-symbols-outlined text-sm">arrow_forward</span>
            </button>
          </div>

          <div className="flex flex-col gap-2">
            {batches.slice(0, 3).map((batch) => {
              const isPremiumOrGood = batch.grade === 'Premium' || batch.grade === 'Good';
              const isAverage = batch.grade === 'Average';
              const isPoor = batch.grade === 'Poor';

              return (
                <div
                  key={batch.id}
                  className="bg-surface-container-lowest rounded-xl p-3 shadow-sm flex flex-col gap-2 hover:bg-surface-bright transition-colors"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2.5 min-w-0">
                      <div
                        className={`w-10 h-10 rounded-lg flex items-center justify-center flex-shrink-0 ${
                          isPoor
                            ? 'bg-error-container text-error'
                            : isAverage
                            ? 'bg-surface-container-high text-tertiary'
                            : 'bg-surface-container-high text-primary'
                        }`}
                      >
                        <span className="material-symbols-outlined">
                          {isPoor ? 'fmd_bad' : isAverage ? 'scatter_plot' : 'grain'}
                        </span>
                      </div>
                      <div className="min-w-0">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="font-headline text-[1rem] font-semibold text-on-surface truncate">
                            {batch.title}
                          </span>
                          <span
                            className={`px-2 py-0.5 rounded-full text-[0.6875rem] font-bold uppercase tracking-wider ${
                              isPremiumOrGood
                                ? 'bg-secondary-container text-on-secondary-container'
                                : isAverage
                                ? 'bg-tertiary-fixed text-on-tertiary-fixed'
                                : 'bg-error-container text-on-error-container'
                            }`}
                          >
                            {batch.grade}
                          </span>
                        </div>
                        <span className="text-[0.8125rem] text-on-surface-variant truncate block">
                          {batch.variety} • {batch.location}
                        </span>
                      </div>
                    </div>

                    <div className="text-right flex-shrink-0">
                      <span
                        className={`font-metric text-[1.25rem] font-bold ${
                          isPremiumOrGood
                            ? 'text-secondary'
                            : isAverage
                            ? 'text-tertiary'
                            : 'text-error'
                        }`}
                      >
                        {batch.score.toFixed(1)}
                      </span>
                      <span className="font-code text-xs text-on-surface-variant block">
                        / 100
                      </span>
                    </div>
                  </div>

                  <div className="flex items-center justify-between pt-1 text-on-surface-variant font-code text-xs">
                    <div className="flex items-center gap-3 flex-wrap">
                      {isPremiumOrGood && (
                        <>
                          <span className="flex items-center gap-1 text-secondary">
                            <span className="material-symbols-outlined text-sm">
                              check_circle
                            </span>
                            Moisture: {batch.moisturePct}%
                          </span>
                          <span>Broken: {batch.brokenPct}%</span>
                        </>
                      )}
                      {isAverage && (
                        <>
                          <span className="flex items-center gap-1 text-tertiary">
                            <span className="material-symbols-outlined text-sm">info</span>
                            Broken: {batch.brokenPct}%
                          </span>
                          <span>Chalky: {batch.chalkyPct}%</span>
                        </>
                      )}
                      {isPoor && (
                        <>
                          <span className="flex items-center gap-1 text-error font-semibold">
                            <span className="material-symbols-outlined text-sm">warning</span>
                            Discolor: {batch.discolorPct}%
                          </span>
                          <span className="text-error">
                            Foreign Mat: {batch.foreignMatterPct}%
                          </span>
                        </>
                      )}
                    </div>

                    <div className="flex items-center gap-2 flex-shrink-0">
                      <span className="hidden sm:inline text-on-surface-variant">
                        {batch.timestampLabel}
                      </span>
                      <button
                        type="button"
                        onClick={() => onInspectBatch(batch.id)}
                        className={`px-2.5 py-1.5 rounded font-code font-semibold flex items-center gap-0.5 active:scale-95 transition-all ${
                          isPoor
                            ? 'bg-error-container text-on-error-container font-bold'
                            : 'bg-surface-container hover:bg-surface-container-high text-primary'
                        }`}
                      >
                        <span>{isPoor ? 'Alert' : 'View'}</span>
                        <span className="material-symbols-outlined text-xs">
                          {isPoor ? 'priority_high' : 'chevron_right'}
                        </span>
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      </div>

      {/* Quick Access Tactical Shortcuts */}
      <section>
        <h2 className="font-headline text-[1.125rem] font-semibold text-on-surface mb-2">
          Field Calibration &amp; Tools
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
          <button
            type="button"
            onClick={onOpenSummaryModal}
            className="w-full flex items-center justify-between p-3 rounded-xl bg-surface-container-lowest hover:bg-surface-container transition-colors shadow-sm active:scale-[0.99] text-left"
          >
            <div className="flex items-center gap-3 min-w-0">
              <div className="w-9 h-9 rounded-lg bg-surface-container-high flex items-center justify-center text-primary flex-shrink-0">
                <span className="material-symbols-outlined">picture_as_pdf</span>
              </div>
              <div className="min-w-0">
                <span className="text-[0.9375rem] font-semibold text-on-surface block truncate">
                  Download Weekly Summary (PDF)
                </span>
                <span className="text-[0.8125rem] text-on-surface-variant truncate block">
                  Audited USDA &amp; ISO compliance certificate
                </span>
              </div>
            </div>
            <span className="material-symbols-outlined text-on-surface-variant flex-shrink-0">
              download
            </span>
          </button>

          <button
            type="button"
            onClick={onOpenCalibrationModal}
            className="w-full flex items-center justify-between p-3 rounded-xl bg-surface-container-lowest hover:bg-surface-container transition-colors shadow-sm active:scale-[0.99] text-left"
          >
            <div className="flex items-center gap-3 min-w-0">
              <div className="w-9 h-9 rounded-lg bg-surface-container-high flex items-center justify-center text-secondary flex-shrink-0">
                <span className="material-symbols-outlined">tune</span>
              </div>
              <div className="min-w-0">
                <span className="text-[0.9375rem] font-semibold text-on-surface block truncate">
                  Calibrate Optical Sensor
                </span>
                <span className="text-[0.8125rem] text-on-surface-variant truncate block">
                  White balance and laser micron depth zeroing
                </span>
              </div>
            </div>
            <span className="material-symbols-outlined text-on-surface-variant flex-shrink-0">
              chevron_right
            </span>
          </button>

          <button
            type="button"
            onClick={onOpenStandardsModal}
            className="w-full flex items-center justify-between p-3 rounded-xl bg-surface-container-lowest hover:bg-surface-container transition-colors shadow-sm active:scale-[0.99] text-left"
          >
            <div className="flex items-center gap-3 min-w-0">
              <div className="w-9 h-9 rounded-lg bg-surface-container-high flex items-center justify-center text-tertiary flex-shrink-0">
                <span className="material-symbols-outlined">menu_book</span>
              </div>
              <div className="min-w-0">
                <span className="text-[0.9375rem] font-semibold text-on-surface block truncate">
                  Grain Standards Guide
                </span>
                <span className="text-[0.8125rem] text-on-surface-variant truncate block">
                  FGIS dockage tolerances &amp; defect thresholds
                </span>
              </div>
            </div>
            <span className="material-symbols-outlined text-on-surface-variant flex-shrink-0">
              open_in_new
            </span>
          </button>
        </div>

        {/* Inspector Operational Footer Badge */}
        <div className="mt-4 p-3 bg-surface-container rounded-xl flex items-center justify-between text-on-surface-variant">
          <div className="flex items-center gap-2 min-w-0">
            <span className="material-symbols-outlined text-secondary text-base flex-shrink-0">
              verified_user
            </span>
            <span className="font-code text-xs truncate">
              Inspector ID: AG-4091 (Terminal North)
            </span>
          </div>
          <span className="font-code text-xs text-secondary font-semibold whitespace-nowrap">
            Synced Local
          </span>
        </div>
      </section>
    </div>
  );
};
