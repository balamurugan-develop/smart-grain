import React, { useRef, useState } from 'react';
import { STITCH_ASSETS } from '../data/grainData';
import {
  CropType,
  GrainBatch,
  GradeStatus,
  HybridModelState,
  OpenCvMetrics,
  SensorTelemetry,
} from '../types/grain';
import {
  HIGH_QUALITY_REFERENCE_ASSETS,
  LOW_QUALITY_REFERENCE_ASSETS,
  predictWithHybridPipeline,
  runOpenCvAndYoloExtraction,
  synthesizeSampleFeatures,
} from '../utils/grainModelEngine';

interface AnalyzeViewProps {
  telemetry: SensorTelemetry;
  activeModel: HybridModelState;
  onAddBatch: (batch: GrainBatch) => void;
  onInspectNewBatch: (batch: GrainBatch) => void;
}

type SamplePreset = 'premium' | 'good' | 'average' | 'poor';

const VARIETY_OPTIONS: Record<CropType, string[]> = {
  Rice: ['Extra Long Grain Basmati', '1121 Steam Aged', 'Jasmine Long'],
  Wheat: ['Hard Red Winter', 'Soft White Spring', 'Durum Amber'],
  Maize: ['Dent Corn #2', 'Yellow Flint', 'White Milling Corn'],
  Millet: ['Pearl Millet', 'Finger Millet', 'Foxtail Millet'],
};

const LOCATION_OPTIONS = [
  'Lot Truck T-19',
  'Intake Hopper 2',
  'Intake Hopper 4',
  'Railcar CN-9104',
  'Silo 4B Conveyor',
];

export const AnalyzeView: React.FC<AnalyzeViewProps> = ({
  telemetry,
  activeModel,
  onAddBatch,
  onInspectNewBatch,
}) => {
  const [crop, setCrop] = useState<CropType>('Wheat');
  const [variety, setVariety] = useState<string>('Hard Red Winter');
  const [location, setLocation] = useState<string>('Lot Truck T-19');
  const [lotCode, setLotCode] = useState<string>('W-8914');
  const [weightTons, setWeightTons] = useState<string>('32.0');
  const [moistureSensor, setMoistureSensor] = useState<string>('11.8');
  const [preset, setPreset] = useState<SamplePreset>('premium');
  const [viewMode, setViewMode] = useState<'RAW' | 'OPENCV' | 'YOLO11'>('YOLO11');
  const [uploadedPreview, setUploadedPreview] = useState<string | null>(null);
  const [preprocessedPreview, setPreprocessedPreview] = useState<string | null>(null);
  const [refGroup, setRefGroup] = useState<'high' | 'low'>('high');
  const [macroError, setMacroError] = useState(false);

  const [isScanning, setIsScanning] = useState(false);
  const [scanStageLabel, setScanStageLabel] = useState('');
  const [scanProgress, setScanProgress] = useState(0);
  const [scannedResult, setScannedResult] = useState<GrainBatch | null>(null);
  const [committed, setCommitted] = useState(false);
  const [pipelineMeta, setPipelineMeta] = useState<{
    cropConf: number;
    gradeConf: number;
    predictedCrop: CropType;
    opencv: OpenCvMetrics;
    votes: Record<GradeStatus, number>;
  } | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleCropChange = (nextCrop: CropType) => {
    setCrop(nextCrop);
    setVariety(VARIETY_OPTIONS[nextCrop][0]);
    const prefix = nextCrop === 'Millet' ? 'L' : nextCrop[0];
    const randNum = Math.floor(1000 + Math.random() * 8999);
    setLotCode(`${prefix}-${randNum}`);
    setScannedResult(null);
    setCommitted(false);
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    setUploadedPreview(url);
    setPreprocessedPreview(null);
    setScannedResult(null);
    setCommitted(false);
  };

  const runHybridPipelineScan = async () => {
    if (isScanning) return;
    setIsScanning(true);
    setScanProgress(15);
    setScanStageLabel('OpenCV Resize, Denoise & Enhance...');
    setScannedResult(null);
    setCommitted(false);

    const moistureVal = parseFloat(moistureSensor) || 12.0;
    const presetGrade: GradeStatus =
      preset === 'premium'
        ? 'Premium'
        : preset === 'good'
        ? 'Good'
        : preset === 'average'
        ? 'Average'
        : 'Poor';

    let cnnFeatures: number[];
    let rfFeatures: number[];
    let opencvMetrics: OpenCvMetrics;
    let kernelsCount = 2540;
    let markers;

    if (uploadedPreview) {
      try {
        const extracted = await runOpenCvAndYoloExtraction(
          uploadedPreview,
          activeModel.opencvDenoiseKernel,
          activeModel.yoloConfThreshold,
          activeModel.defectCnnWeights
        );
        setPreprocessedPreview(extracted.preprocessedDataUrl);
        cnnFeatures = extracted.cnnFeatures;
        opencvMetrics = extracted.opencvMetrics;
        kernelsCount = extracted.yoloSummary.kernelsDetected;
        rfFeatures = [
          extracted.opencvMetrics.meanLengthMm,
          extracted.opencvMetrics.aspectRatio,
          extracted.opencvMetrics.shapeUniformityPct,
          extracted.opencvMetrics.colorUniformityPct,
          extracted.yoloSummary.brokenPct,
          extracted.yoloSummary.damagedPct,
          extracted.yoloSummary.discoloredPct,
          extracted.yoloSummary.impurityPct,
          moistureVal,
        ];
        markers = extracted.markers;
      } catch {
        const synth = synthesizeSampleFeatures(crop, presetGrade, moistureVal, Date.now() % 89);
        cnnFeatures = synth.cnnFeatures;
        rfFeatures = synth.rfFeatures;
        opencvMetrics = {
          meanLengthMm: rfFeatures[0],
          meanWidthMm: Number((rfFeatures[0] / rfFeatures[1]).toFixed(2)),
          aspectRatio: rfFeatures[1],
          shapeUniformityPct: rfFeatures[2],
          colorUniformityPct: rfFeatures[3],
        };
      }
    } else {
      const synth = synthesizeSampleFeatures(crop, presetGrade, moistureVal, Date.now() % 89);
      cnnFeatures = synth.cnnFeatures;
      rfFeatures = synth.rfFeatures;
      opencvMetrics = {
        meanLengthMm: rfFeatures[0],
        meanWidthMm: Number((rfFeatures[0] / rfFeatures[1]).toFixed(2)),
        aspectRatio: rfFeatures[1],
        shapeUniformityPct: rfFeatures[2],
        colorUniformityPct: rfFeatures[3],
      };
    }

    const prediction = predictWithHybridPipeline(activeModel, cnnFeatures, rfFeatures);
    const activeCrop = uploadedPreview ? prediction.crop : crop;
    const activeGrade = prediction.grade;

    const brokenPct = rfFeatures[4];
    const damagedPct = rfFeatures[5];
    const discolorPct = rfFeatures[6];
    const foreignMatterPct = rfFeatures[7];

    const finalMarkers = markers ?? [
      {
        id: 'Y11-01',
        label:
          activeGrade === 'Poor'
            ? `Discolored • ${discolorPct}%`
            : `Kernel #101 • Sound (${prediction.gradeConfidence}%)`,
        category: activeGrade === 'Poor' ? ('discolored' as const) : ('sound' as const),
        confidence: prediction.gradeConfidence,
        sizeMm: opencvMetrics.meanLengthMm,
        xPercent: 26,
        yPercent: 32,
        note: `OpenCV Uniformity ${opencvMetrics.shapeUniformityPct}% · ${activeModel.cnnBackbone} ID ${prediction.crop} (${prediction.cropConfidence}%).`,
      },
      {
        id: 'Y11-02',
        label:
          activeGrade === 'Premium'
            ? `${activeModel.cnnBackbone}: ${prediction.crop} (${prediction.cropConfidence}%)`
            : `YOLO11 Broken • ${brokenPct}%`,
        category: activeGrade === 'Premium' ? ('sound' as const) : ('cracked' as const),
        confidence: prediction.cropConfidence,
        sizeMm: activeGrade === 'Premium' ? opencvMetrics.meanLengthMm : 1.5,
        xPercent: 66,
        yPercent: 58,
        note: `Random Forest tree votes: ${prediction.rfTreeVotes[activeGrade]}/${activeModel.rfTreesCount} → ${activeGrade}.`,
      },
    ];

    const computedBatch: GrainBatch = {
      id: lotCode.trim() || `${activeCrop[0]}-9001`,
      title: `${activeCrop === 'Rice' ? 'Basmati' : activeCrop} #${lotCode.trim() || '9001'}`,
      crop: activeCrop,
      variety,
      location,
      grade: activeGrade,
      score: prediction.estimatedScore,
      moisturePct: moistureVal,
      brokenPct,
      chalkyPct: Number((damagedPct * 0.6).toFixed(1)),
      discolorPct,
      foreignMatterPct,
      testWeightKgHl:
        activeCrop === 'Wheat'
          ? 79.4
          : activeCrop === 'Rice'
          ? 74.8
          : activeCrop === 'Maize'
          ? 72.1
          : 73.2,
      timestampLabel: 'Just now',
      analyzedAtIso: new Date().toISOString(),
      weightTons: parseFloat(weightTons) || 30.0,
      kernelsSampled: kernelsCount,
      opencvMetrics,
      rfTreeVotes: prediction.rfTreeVotes,
      inspectorNotes: `Analyzed ${kernelsCount} separated grains (${prediction.crop}, ${prediction.cropConfidence}%). Broken ${brokenPct}%, Discolored ${discolorPct}%. Graded ${activeGrade} (${prediction.rfTreeVotes[activeGrade]}/${activeModel.rfTreesCount} votes).`,
      markers: finalMarkers,
    };

    const stages = [
      { pct: 38, label: `${activeModel.cnnBackbone} Grain ID + YOLO11 Segmentation...` },
      { pct: 68, label: 'OpenCV Size, Shape & Color Uniformity...' },
      { pct: 90, label: `Random Forest (${activeModel.rfTreesCount} Trees) Grading...` },
      { pct: 100, label: 'Final Grain Quality Report Ready' },
    ];

    stages.forEach((st, idx) => {
      setTimeout(() => {
        setScanProgress(st.pct);
        setScanStageLabel(st.label);
        if (st.pct === 100) {
          setIsScanning(false);
          setPipelineMeta({
            cropConf: prediction.cropConfidence,
            gradeConf: prediction.gradeConfidence,
            predictedCrop: prediction.crop,
            opencv: opencvMetrics,
            votes: prediction.rfTreeVotes,
          });
          setScannedResult(computedBatch);
        }
      }, (idx + 1) * 280);
    });
  };

  const handleCommit = () => {
    if (!scannedResult || committed) return;
    onAddBatch(scannedResult);
    setCommitted(true);
  };

  const activeImgSrc =
    viewMode === 'OPENCV' && preprocessedPreview
      ? preprocessedPreview
      : uploadedPreview ?? STITCH_ASSETS.grainMacro;

  return (
    <div className="flex flex-col w-full max-w-[1200px] mx-auto px-4 lg:px-6 pt-2 pb-8 gap-4">
      <section className="bg-surface-container-low rounded-xl p-4 shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-1.5 text-on-surface-variant">
            <span className="material-symbols-outlined text-base text-secondary">
              document_scanner
            </span>
            <span className="font-code text-xs uppercase tracking-wider">
              CAM-01 Optical Chamber • {activeModel.version}
            </span>
          </div>
          <h1 className="font-headline text-[1.25rem] font-semibold text-on-surface mt-1">
            Optical Sample Inspection
          </h1>
          <p className="text-[0.8125rem] text-on-surface-variant">
            Upload a grain tray image and enter moisture sensor reading for quality grading
          </p>
        </div>

        <div className="flex items-center gap-2 bg-surface-container-lowest px-3 py-2 rounded-xl shadow-sm self-start sm:self-auto">
          <span className="material-symbols-outlined text-secondary text-lg">verified</span>
          <div className="font-code text-xs">
            <span className="block text-on-surface font-semibold">
              RF Acc {activeModel.rfAccuracyPct}%
            </span>
            <span className="text-on-surface-variant">
              {activeModel.rfTreesCount} Trees · {telemetry.spectralTempK}K
            </span>
          </div>
        </div>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        {/* Left: Input + Moisture Sensor */}
        <section className="lg:col-span-5 bg-surface-container-lowest rounded-xl p-4 shadow-sm flex flex-col gap-3.5">
          <div>
            <h2 className="font-headline text-[1.0625rem] font-semibold text-on-surface">
              1. Grain Image &amp; Moisture Sensor
            </h2>
            <p className="text-xs text-on-surface-variant mt-0.5">
              Rice / Wheat / Maize / Millet intake parameters
            </p>
          </div>

          <div>
            <label className="block font-code text-xs text-on-surface-variant mb-1.5">
              Grain Library
            </label>
            <div className="grid grid-cols-4 gap-1.5 bg-surface-container p-1 rounded-xl">
              {(['Rice', 'Wheat', 'Maize', 'Millet'] as CropType[]).map((c) => (
                <button
                  key={c}
                  type="button"
                  onClick={() => handleCropChange(c)}
                  className={`py-2 px-2 rounded-lg text-xs font-semibold transition-all ${
                    crop === c
                      ? 'bg-primary text-on-primary shadow-sm'
                      : 'text-on-surface-variant hover:text-on-surface'
                  }`}
                >
                  {c}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2">
            <div>
              <label className="block font-code text-[11px] text-on-surface-variant mb-1">
                Lot ID
              </label>
              <input
                type="text"
                value={lotCode}
                onChange={(e) => setLotCode(e.target.value)}
                className="w-full px-2.5 py-2 rounded-lg bg-surface-container-low border border-outline-variant/40 text-xs font-code text-on-surface"
              />
            </div>
            <div>
              <label className="block font-code text-[11px] text-on-surface-variant mb-1">
                Moisture %
              </label>
              <input
                type="number"
                step="0.1"
                min="8"
                max="22"
                value={moistureSensor}
                onChange={(e) => setMoistureSensor(e.target.value)}
                className="w-full px-2.5 py-2 rounded-lg bg-surface-container-low border border-outline-variant/40 text-xs font-code text-on-surface"
              />
            </div>
            <div>
              <label className="block font-code text-[11px] text-on-surface-variant mb-1">
                Mass (Tons)
              </label>
              <input
                type="number"
                step="0.5"
                min="1"
                value={weightTons}
                onChange={(e) => setWeightTons(e.target.value)}
                className="w-full px-2.5 py-2 rounded-lg bg-surface-container-low border border-outline-variant/40 text-xs font-code text-on-surface"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="block font-code text-[11px] text-on-surface-variant mb-1">
                Variety
              </label>
              <select
                value={variety}
                onChange={(e) => setVariety(e.target.value)}
                className="w-full px-2.5 py-2 rounded-lg bg-surface-container-low border border-outline-variant/40 text-xs text-on-surface"
              >
                {VARIETY_OPTIONS[crop].map((v) => (
                  <option key={v} value={v}>
                    {v}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block font-code text-[11px] text-on-surface-variant mb-1">
                Intake Source
              </label>
              <select
                value={location}
                onChange={(e) => setLocation(e.target.value)}
                className="w-full px-2.5 py-2 rounded-lg bg-surface-container-low border border-outline-variant/40 text-xs text-on-surface"
              >
                {LOCATION_OPTIONS.map((loc) => (
                  <option key={loc} value={loc}>
                    {loc}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div>
            <label className="block font-code text-xs text-on-surface-variant mb-1.5">
              Optical Tray Sample Profile (or Upload Photo)
            </label>
            <div className="grid grid-cols-4 gap-1">
              {(
                [
                  { id: 'premium', label: 'Premium', moist: '11.6' },
                  { id: 'good', label: 'Good', moist: '12.6' },
                  { id: 'average', label: 'Average', moist: '13.8' },
                  { id: 'poor', label: 'Poor', moist: '15.8' },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setPreset(item.id);
                    setMoistureSensor(item.moist);
                    setUploadedPreview(null);
                    setPreprocessedPreview(null);
                    setScannedResult(null);
                    setCommitted(false);
                  }}
                  className={`py-2 px-1 rounded-lg text-xs font-medium border transition-colors ${
                    preset === item.id
                      ? 'bg-secondary-container/50 border-secondary text-on-secondary-fixed font-semibold'
                      : 'bg-surface-container-low border-transparent text-on-surface-variant hover:bg-surface-container'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between gap-2 mb-1.5">
              <label className="block font-code text-[11px] text-on-surface-variant">
                Trained Reference Samples
              </label>
              <div className="flex items-center gap-1 bg-surface-container p-0.5 rounded-lg font-code text-[10px]">
                <button
                  type="button"
                  onClick={() => setRefGroup('high')}
                  className={`px-2 py-0.5 rounded-md transition-colors ${
                    refGroup === 'high'
                      ? 'bg-primary text-on-primary font-semibold'
                      : 'text-on-surface-variant hover:text-on-surface'
                  }`}
                >
                  Good–Prem ({HIGH_QUALITY_REFERENCE_ASSETS.length})
                </button>
                <button
                  type="button"
                  onClick={() => setRefGroup('low')}
                  className={`px-2 py-0.5 rounded-md transition-colors ${
                    refGroup === 'low'
                      ? 'bg-error text-on-error font-semibold'
                      : 'text-on-surface-variant hover:text-on-surface'
                  }`}
                >
                  Poor Quality ({LOW_QUALITY_REFERENCE_ASSETS.length})
                </button>
              </div>
            </div>
            <div className="grid grid-cols-5 gap-1.5 max-h-36 overflow-y-auto pr-0.5">
              {(refGroup === 'high'
                ? HIGH_QUALITY_REFERENCE_ASSETS
                : LOW_QUALITY_REFERENCE_ASSETS
              ).map((ref, idx) => {
                const isSelected = uploadedPreview === ref.previewUrl;
                return (
                  <button
                    key={ref.id}
                    type="button"
                    title={`${ref.label} (${ref.grade})`}
                    onClick={() => {
                      setUploadedPreview(ref.previewUrl);
                      setPreprocessedPreview(null);
                      setCrop(ref.crop);
                      setVariety(VARIETY_OPTIONS[ref.crop][0]);
                      setMoistureSensor(ref.moisturePct.toFixed(1));
                      setPreset(ref.grade.toLowerCase() as SamplePreset);
                      setLotCode(`${ref.crop[0]}-${8901 + idx}`);
                      setScannedResult(null);
                      setCommitted(false);
                    }}
                    className={`group relative rounded-lg overflow-hidden border transition-all ${
                      isSelected
                        ? 'border-primary ring-2 ring-primary/40'
                        : 'border-outline-variant/40 hover:border-primary/60'
                    }`}
                  >
                    <img
                      src={ref.previewUrl}
                      alt={ref.label}
                      className="w-full h-11 object-cover"
                    />
                    <span className="block bg-surface-container-low text-[10px] font-code text-on-surface truncate px-1 py-0.5">
                      {ref.crop} ·{' '}
                      {ref.grade === 'Premium'
                        ? 'Prem'
                        : ref.grade === 'Average'
                        ? 'Avg'
                        : ref.grade}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        {/* Right: OpenCV + YOLO11 Viewport & Random Forest Final Report */}
        <section className="lg:col-span-7 flex flex-col gap-4">
          <div className="bg-surface-container-lowest rounded-xl overflow-hidden shadow-sm">
            <div className="p-3.5 flex flex-wrap items-center justify-between gap-2 border-b border-outline-variant/25">
              <div className="flex items-center gap-2">
                <span className="material-symbols-outlined text-secondary">camera</span>
                <h2 className="font-headline text-[1.0625rem] font-semibold text-on-surface">
                  2. OpenCV &amp; YOLO11 Vision Stage
                </h2>
              </div>

              <div className="flex items-center gap-1.5">
                {(['RAW', 'OPENCV', 'YOLO11'] as const).map((mode) => (
                  <button
                    key={mode}
                    type="button"
                    onClick={() => setViewMode(mode)}
                    className={`px-2.5 py-1 rounded-lg font-code text-xs transition-colors ${
                      viewMode === mode
                        ? 'bg-primary text-on-primary font-semibold'
                        : 'bg-surface-container text-on-surface-variant hover:text-on-surface'
                    }`}
                  >
                    {mode}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="px-2.5 py-1 rounded-lg bg-surface-container-high hover:bg-surface-dim text-primary font-code text-xs font-semibold flex items-center gap-1"
                >
                  <span className="material-symbols-outlined text-sm">upload</span>
                  <span>Upload</span>
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  onChange={handleFileChange}
                  className="hidden"
                />
              </div>
            </div>

            <div className="relative w-full h-60 sm:h-68 bg-surface-container-highest overflow-hidden">
              {!macroError || uploadedPreview ? (
                <img
                  src={activeImgSrc}
                  alt="Grain sample tray"
                  referrerPolicy="no-referrer"
                  onError={() => {
                    if (!uploadedPreview) setMacroError(true);
                  }}
                  className={`w-full h-full object-cover transition-all ${
                    viewMode === 'OPENCV' && !preprocessedPreview ? 'contrast-125 saturate-110' : ''
                  }`}
                />
              ) : (
                <div className="w-full h-full bg-gradient-to-br from-primary-container to-surface-dim flex items-center justify-center text-on-primary font-code text-sm">
                  Optical Tray Ready • {crop}
                </div>
              )}

              {isScanning && (
                <div className="absolute inset-0 bg-primary/40 backdrop-blur-[1px] flex flex-col items-center justify-center p-6">
                  <div className="w-full max-w-sm bg-surface-container-lowest/95 text-on-surface rounded-xl p-4 shadow-lg">
                    <div className="flex items-center justify-between text-xs font-code mb-2">
                      <span className="font-semibold text-primary truncate pr-2">
                        {scanStageLabel}
                      </span>
                      <span className="font-bold">{scanProgress}%</span>
                    </div>
                    <div className="w-full h-2 rounded-full bg-surface-container-high overflow-hidden">
                      <div
                        className="h-full bg-secondary transition-all duration-300"
                        style={{ width: `${scanProgress}%` }}
                      />
                    </div>
                  </div>
                </div>
              )}

              {scannedResult &&
                viewMode === 'YOLO11' &&
                scannedResult.markers.map((marker) => (
                  <div
                    key={marker.id}
                    style={{ left: `${marker.xPercent}%`, top: `${marker.yPercent}%` }}
                    className={`absolute -translate-x-1/2 -translate-y-1/2 px-2 py-1 rounded bg-surface-container-lowest/95 shadow-md text-xs font-code flex items-center gap-1.5 ${
                      marker.category === 'sound'
                        ? 'text-secondary'
                        : marker.category === 'cracked'
                        ? 'text-tertiary'
                        : 'text-error'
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
                    <span>{marker.label}</span>
                  </div>
                ))}

              <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/60 via-transparent to-transparent p-3 flex items-center justify-between text-on-primary font-code text-xs pointer-events-none">
                <span>
                  {crop} · Denoise {activeModel.opencvDenoiseKernel}×{activeModel.opencvDenoiseKernel}
                </span>
                <span>Moisture: {moistureSensor}%</span>
              </div>
            </div>

            <div className="p-3.5 flex flex-wrap items-center justify-between gap-3 bg-surface-container-low/50">
              <span className="font-code text-xs text-on-surface-variant">
                {activeModel.version} ({activeModel.rfAccuracyPct}% acc) · 2,540 kernels/frame
              </span>
              <button
                type="button"
                onClick={runHybridPipelineScan}
                disabled={isScanning}
                className="px-4 py-2.5 rounded-xl bg-primary hover:bg-primary-container text-on-primary font-semibold text-sm flex items-center gap-2 shadow-md active:scale-95 transition-all disabled:opacity-60"
              >
                <span className="material-symbols-outlined text-lg">
                  {isScanning ? 'hourglass_top' : 'play_circle'}
                </span>
                <span>{isScanning ? 'Running Pipeline...' : 'Run Hybrid Scan'}</span>
              </button>
            </div>
          </div>

          {/* Final Grain Quality Report Card */}
          {scannedResult && pipelineMeta && (
            <div className="bg-surface-container-lowest rounded-xl p-4 shadow-sm border border-outline-variant/30 flex flex-col gap-3">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <span className="font-code text-[11px] uppercase tracking-wider text-secondary font-semibold">
                    Final Grain Quality Report ({activeModel.version})
                  </span>
                  <div className="flex items-center gap-2 mt-0.5">
                    <h3 className="font-headline text-lg font-semibold text-on-surface">
                      {scannedResult.title}
                    </h3>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[0.6875rem] font-bold uppercase ${
                        scannedResult.grade === 'Premium'
                          ? 'bg-secondary-container text-on-secondary-container'
                          : scannedResult.grade === 'Good'
                          ? 'bg-primary-fixed text-on-primary-fixed'
                          : scannedResult.grade === 'Average'
                          ? 'bg-tertiary-fixed text-on-tertiary-fixed'
                          : 'bg-error-container text-on-error-container'
                      }`}
                    >
                      {scannedResult.grade}
                    </span>
                  </div>
                </div>
                <div className="text-right">
                  <span className="font-metric text-2xl font-bold text-primary">
                    {scannedResult.score.toFixed(1)}
                  </span>
                  <span className="font-code text-xs text-on-surface-variant block">/ 100</span>
                </div>
              </div>

              {/* OpenCV + YOLO11 + Random Forest Breakdown */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 bg-surface-container-low rounded-xl p-3 font-code text-xs">
                <div>
                  <span className="text-on-surface-variant block">OpenCV Size</span>
                  <span className="font-semibold text-on-surface">
                    {pipelineMeta.opencv.meanLengthMm}mm (AR {pipelineMeta.opencv.aspectRatio})
                  </span>
                </div>
                <div>
                  <span className="text-on-surface-variant block">Uniformity</span>
                  <span className="font-semibold text-on-surface">
                    {pipelineMeta.opencv.shapeUniformityPct}% / {pipelineMeta.opencv.colorUniformityPct}%
                  </span>
                </div>
                <div>
                  <span className="text-on-surface-variant block">YOLO11 Defects</span>
                  <span className="font-semibold text-on-surface">
                    Brk {scannedResult.brokenPct}% · Dis {scannedResult.discolorPct}%
                  </span>
                </div>
                <div>
                  <span className="text-on-surface-variant block">Moisture Sensor</span>
                  <span className="font-semibold text-on-surface">
                    {scannedResult.moisturePct}%
                  </span>
                </div>
              </div>

              {/* Random Forest Tree Votes */}
              <div className="grid grid-cols-4 gap-1.5 font-code text-[11px]">
                {(['Premium', 'Good', 'Average', 'Poor'] as GradeStatus[]).map((g) => (
                  <div
                    key={g}
                    className={`p-2 rounded-lg text-center ${
                      scannedResult.grade === g
                        ? 'bg-primary text-on-primary font-bold'
                        : 'bg-surface-container-low text-on-surface-variant'
                    }`}
                  >
                    <span className="block">{g}</span>
                    <span>
                      {pipelineMeta.votes[g]}/{activeModel.rfTreesCount} trees
                    </span>
                  </div>
                ))}
              </div>

              <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => {
                    if (!committed) {
                      onAddBatch(scannedResult);
                      setCommitted(true);
                    }
                    onInspectNewBatch(scannedResult);
                  }}
                  className="px-3.5 py-2 rounded-xl bg-surface-container hover:bg-surface-container-high text-primary text-xs font-semibold"
                >
                  Open in Defects Lab
                </button>
                <button
                  type="button"
                  onClick={handleCommit}
                  disabled={committed}
                  className={`px-4 py-2 rounded-xl text-xs font-semibold flex items-center gap-1.5 ${
                    committed
                      ? 'bg-secondary-container text-on-secondary-container'
                      : 'bg-primary text-on-primary hover:bg-primary-container'
                  }`}
                >
                  <span className="material-symbols-outlined text-sm">
                    {committed ? 'check_circle' : 'add_task'}
                  </span>
                  <span>{committed ? 'Logged to Queue' : 'Commit to Queue'}</span>
                </button>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
