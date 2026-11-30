import React, { useState } from 'react';
import { GRAIN_STANDARDS, STITCH_ASSETS } from '../data/grainData';
import { GrainBatch, SensorTelemetry } from '../types/grain';

interface ModalBackdropProps {
  title: string;
  subtitle?: string;
  onClose: () => void;
  children: React.ReactNode;
}

const ModalShell: React.FC<ModalBackdropProps> = ({ title, subtitle, onClose, children }) => (
  <div
    className="fixed inset-0 z-50 flex items-end sm:items-center justify-center bg-on-surface/45 backdrop-blur-xs p-0 sm:p-4"
    role="dialog"
    aria-modal="true"
    onClick={onClose}
  >
    <div
      className="w-full sm:max-w-lg bg-surface-container-lowest rounded-t-2xl sm:rounded-2xl shadow-xl overflow-hidden max-h-[88vh] flex flex-col"
      onClick={(e) => e.stopPropagation()}
    >
      <div className="px-4 py-3.5 border-b border-outline-variant/30 flex items-center justify-between gap-2 bg-surface-container-low/60">
        <div>
          <h2 className="font-headline text-base font-semibold text-on-surface">{title}</h2>
          {subtitle && <p className="font-code text-xs text-on-surface-variant">{subtitle}</p>}
        </div>
        <button
          type="button"
          aria-label="Close dialog"
          onClick={onClose}
          className="w-9 h-9 rounded-lg flex items-center justify-center text-on-surface-variant hover:bg-surface-container transition-colors"
        >
          <span className="material-symbols-outlined">close</span>
        </button>
      </div>
      <div className="p-4 overflow-y-auto">{children}</div>
    </div>
  </div>
);

interface CalibrationModalProps {
  telemetry: SensorTelemetry;
  onSave: (next: SensorTelemetry) => void;
  onClose: () => void;
}

export const CalibrationModal: React.FC<CalibrationModalProps> = ({
  telemetry,
  onSave,
  onClose,
}) => {
  const [lensLux, setLensLux] = useState(telemetry.lensLux);
  const [spectralTempK, setSpectralTempK] = useState(telemetry.spectralTempK);
  const [micronOffsetUm, setMicronOffsetUm] = useState(telemetry.micronOffsetUm);
  const [calibrating, setCalibrating] = useState(false);

  const handleRunZeroing = () => {
    setCalibrating(true);
    setTimeout(() => {
      setCalibrating(false);
      onSave({
        ...telemetry,
        lensLux,
        spectralTempK,
        micronOffsetUm: 0.1,
        whiteBalanceGain: 1.0,
        lastCalibrated: 'Just now (ISO-7971 Verified)',
      });
      onClose();
    }, 650);
  };

  return (
    <ModalShell
      title="Calibrate Optical Sensor"
      subtitle="CAM-01 White Balance & Laser Micron Depth Zeroing"
      onClose={onClose}
    >
      <div className="flex flex-col gap-4">
        <div className="bg-surface-container-low rounded-xl p-3 font-code text-xs flex items-center justify-between">
          <span className="text-on-surface-variant">Last Verified</span>
          <span className="text-secondary font-semibold">{telemetry.lastCalibrated}</span>
        </div>

        <div>
          <div className="flex justify-between text-xs font-code mb-1">
            <span className="text-on-surface-variant">Illumination Intensity (Lux)</span>
            <span className="font-semibold text-on-surface">{lensLux} lx</span>
          </div>
          <input
            type="range"
            min={700}
            max={1000}
            step={10}
            value={lensLux}
            onChange={(e) => setLensLux(Number(e.target.value))}
            className="w-full accent-primary"
          />
        </div>

        <div>
          <div className="flex justify-between text-xs font-code mb-1">
            <span className="text-on-surface-variant">Spectral Color Temp (K)</span>
            <span className="font-semibold text-secondary">{spectralTempK} K</span>
          </div>
          <input
            type="range"
            min={4800}
            max={5600}
            step={50}
            value={spectralTempK}
            onChange={(e) => setSpectralTempK(Number(e.target.value))}
            className="w-full accent-primary"
          />
        </div>

        <div className="flex items-center justify-between p-3 rounded-xl bg-surface-container-low text-xs font-code">
          <span className="text-on-surface-variant">Current Laser Micron Drift</span>
          <span className="font-semibold text-on-surface">±{micronOffsetUm} μm</span>
        </div>

        <div className="flex items-center justify-end gap-2 pt-2">
          <button
            type="button"
            onClick={onClose}
            className="px-3.5 py-2 rounded-xl bg-surface-container text-on-surface text-xs font-semibold"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={handleRunZeroing}
            disabled={calibrating}
            className="px-4 py-2 rounded-xl bg-primary text-on-primary text-xs font-semibold flex items-center gap-1.5"
          >
            <span className="material-symbols-outlined text-sm">tune</span>
            <span>{calibrating ? 'Zeroing Laser...' : 'Zero & Save Calibration'}</span>
          </button>
        </div>
      </div>
    </ModalShell>
  );
};

export const StandardsModal: React.FC<{ onClose: () => void }> = ({ onClose }) => (
  <ModalShell
    title="Grain Standards Guide"
    subtitle="FGIS Dockage Tolerances & ISO-7971 Defect Thresholds"
    onClose={onClose}
  >
    <div className="flex flex-col gap-3">
      {GRAIN_STANDARDS.map((std) => (
        <div
          key={std.crop}
          className="p-3 rounded-xl bg-surface-container-low flex flex-col gap-1.5"
        >
          <div className="flex items-center justify-between">
            <span className="font-headline text-sm font-semibold text-primary">{std.crop}</span>
            <span className="font-code text-xs text-on-surface-variant">
              Min TW: {std.minTestWeight}
            </span>
          </div>
          <div className="font-code text-xs flex flex-col gap-1">
            <span className="text-secondary">Grade A: {std.gradeA}</span>
            <span className="text-tertiary">Grade B: {std.gradeB}</span>
            <span className="text-error">Reject: {std.reject}</span>
          </div>
        </div>
      ))}
    </div>
  </ModalShell>
);

export const WeeklySummaryModal: React.FC<{
  batches: GrainBatch[];
  onClose: () => void;
}> = ({ batches, onClose }) => {
  const gradeACount =
    1188 + batches.filter((b) => b.grade === 'Premium' || b.grade === 'Good').length;
  const gradeBCount = 182 + batches.filter((b) => b.grade === 'Average').length;
  const rejectedCount = 51 + batches.filter((b) => b.grade === 'Poor').length;
  const totalCount = 1421 + batches.length;

  const handleDownloadCertificate = () => {
    const content = [
      'SMART GRAIN AI — AUDITED WEEKLY COMPLIANCE SUMMARY',
      'Terminal North • Silo 4B | Calibrated ISO-7971 | Inspector ID: AG-4091',
      `Generated: ${new Date().toISOString()}`,
      '------------------------------------------------------------',
      `Total Weekly Analyses: ${totalCount}`,
      `Grade A (Good / Premium): ${gradeACount}`,
      `Grade B (Medium / Blend): ${gradeBCount}`,
      `Rejected (Dockage Flag): ${rejectedCount}`,
      '',
      'RECENT LOT LOGS:',
      ...batches.map(
        (b) =>
          `- ${b.title} | ${b.variety} | ${b.location} | Score: ${b.score.toFixed(
            1
          )}/100 | ${b.grade} | Moist: ${b.moisturePct}% | Broken: ${b.brokenPct}%`
      ),
    ].join('\n');

    const blob = new Blob([content], { type: 'text/plain;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `USDA-ISO7971-Weekly-Summary-${new Date().toISOString().slice(0, 10)}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <ModalShell
      title="Weekly Compliance Certificate"
      subtitle="Audited USDA FGIS & ISO-7971 Summary"
      onClose={onClose}
    >
      <div className="flex flex-col gap-3">
        <div className="p-3 rounded-xl bg-primary text-on-primary flex items-center justify-between">
          <div>
            <span className="font-code text-xs text-primary-fixed block">
              Terminal North • Silo 4B
            </span>
            <span className="font-headline text-base font-semibold">
              ISO-7971 Optical Audit Ready
            </span>
          </div>
          <span className="material-symbols-outlined text-2xl text-secondary-fixed">
            verified_user
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2 font-code text-xs">
          <div className="p-3 rounded-xl bg-surface-container-low">
            <span className="text-on-surface-variant block">Total Analyses</span>
            <span className="font-metric text-lg font-bold text-on-surface">{totalCount}</span>
          </div>
          <div className="p-3 rounded-xl bg-surface-container-low">
            <span className="text-on-surface-variant block">Grade A Pass</span>
            <span className="font-metric text-lg font-bold text-secondary">{gradeACount}</span>
          </div>
          <div className="p-3 rounded-xl bg-surface-container-low">
            <span className="text-on-surface-variant block">Medium / Blend</span>
            <span className="font-metric text-lg font-bold text-tertiary">{gradeBCount}</span>
          </div>
          <div className="p-3 rounded-xl bg-surface-container-low">
            <span className="text-on-surface-variant block">Dockage Rejected</span>
            <span className="font-metric text-lg font-bold text-error">{rejectedCount}</span>
          </div>
        </div>

        <div className="flex items-center justify-end gap-2 pt-2">
          <button
            type="button"
            onClick={() => window.print()}
            className="px-3.5 py-2 rounded-xl bg-surface-container text-on-surface text-xs font-semibold flex items-center gap-1.5"
          >
            <span className="material-symbols-outlined text-sm">print</span>
            <span>Print</span>
          </button>
          <button
            type="button"
            onClick={handleDownloadCertificate}
            className="px-4 py-2 rounded-xl bg-primary text-on-primary text-xs font-semibold flex items-center gap-1.5"
          >
            <span className="material-symbols-outlined text-sm">download</span>
            <span>Download Summary</span>
          </button>
        </div>
      </div>
    </ModalShell>
  );
};

export const ProfileModal: React.FC<{
  telemetry: SensorTelemetry;
  onClose: () => void;
}> = ({ telemetry, onClose }) => {
  const [avatarError, setAvatarError] = useState(false);

  return (
    <ModalShell
      title="Inspector Credentials"
      subtitle="Terminal North • Silo 4B Operations"
      onClose={onClose}
    >
      <div className="flex flex-col gap-4">
        <div className="flex items-center gap-3 p-3 rounded-xl bg-surface-container-low">
          {!avatarError ? (
            <img
              src={STITCH_ASSETS.avatar}
              alt="Inspector AG-4091"
              referrerPolicy="no-referrer"
              onError={() => setAvatarError(true)}
              className="w-12 h-12 rounded-full object-cover"
            />
          ) : (
            <div className="w-12 h-12 rounded-full bg-primary text-on-primary flex items-center justify-center font-headline font-bold">
              AG
            </div>
          )}
          <div>
            <span className="font-headline text-base font-semibold text-on-surface block">
              Inspector ID: AG-4091
            </span>
            <span className="font-code text-xs text-secondary font-semibold">
              FGIS / ISO-7971 Certified Lead
            </span>
          </div>
        </div>

        <div className="divide-y divide-outline-variant/25 font-code text-xs">
          <div className="py-2 flex justify-between">
            <span className="text-on-surface-variant">Assigned Station</span>
            <span className="text-on-surface font-semibold">Terminal North • Silo 4B</span>
          </div>
          <div className="py-2 flex justify-between">
            <span className="text-on-surface-variant">Optical Engine</span>
            <span className="text-on-surface font-semibold">AI Model v4.8 (CAM-01)</span>
          </div>
          <div className="py-2 flex justify-between">
            <span className="text-on-surface-variant">Last Sensor Calibration</span>
            <span className="text-secondary font-semibold">{telemetry.lastCalibrated}</span>
          </div>
          <div className="py-2 flex justify-between">
            <span className="text-on-surface-variant">Sync Mode</span>
            <span className="text-secondary font-semibold">Synced Local</span>
          </div>
        </div>
      </div>
    </ModalShell>
  );
};
