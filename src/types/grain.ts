export type TabId = 'analyze' | 'dashboard' | 'defects' | 'train' | 'reports';

export type CropType = 'Rice' | 'Wheat' | 'Maize' | 'Millet';

export type GradeStatus = 'Premium' | 'Good' | 'Average' | 'Poor';

export type DefectClass = 'Sound' | 'Broken' | 'Damaged' | 'Discolored' | 'Impurity';

export type CnnBackbone = 'EfficientNetB0' | 'MobileNetV3';

export interface KernelMarker {
  id: string;
  label: string;
  category: 'sound' | 'cracked' | 'discolored' | 'foreign';
  confidence: number;
  sizeMm: number;
  xPercent: number;
  yPercent: number;
  note: string;
}

export interface OpenCvMetrics {
  meanLengthMm: number;
  meanWidthMm: number;
  aspectRatio: number;
  shapeUniformityPct: number;
  colorUniformityPct: number;
}

export interface YoloDefectSummary {
  kernelsDetected: number;
  overlappingSeparated: number;
  brokenPct: number;
  damagedPct: number;
  discoloredPct: number;
  impurityPct: number;
  soundPct: number;
  mAP50: number;
}

export interface GrainBatch {
  id: string;
  title: string;
  crop: CropType;
  variety: string;
  location: string;
  grade: GradeStatus;
  score: number;
  moisturePct: number;
  brokenPct: number;
  chalkyPct: number;
  discolorPct: number;
  foreignMatterPct: number;
  testWeightKgHl: number;
  timestampLabel: string;
  analyzedAtIso: string;
  weightTons: number;
  kernelsSampled: number;
  inspectorNotes: string;
  markers: KernelMarker[];
  opencvMetrics?: OpenCvMetrics;
  rfTreeVotes?: Record<GradeStatus, number>;
}

export interface DailyActivity {
  dayShort: string;
  dayFull: string;
  batches: number;
  heightPct: number;
  isPeak?: boolean;
  avgScore: number;
  throughputRate: number;
}

export interface SensorTelemetry {
  ambientRh: number;
  lensLux: number;
  spectralTempK: number;
  lastCalibrated: string;
  micronOffsetUm: number;
  whiteBalanceGain: number;
}

export interface NotificationItem {
  id: string;
  title: string;
  detail: string;
  timeAgo: string;
  severity: 'error' | 'warning' | 'info';
  batchId?: string;
  read: boolean;
}

export interface TrainingSample {
  id: string;
  label: string;
  crop: CropType;
  grade: GradeStatus;
  source: 'Library' | 'Uploaded' | 'Queue Lot';
  cnnFeatures: number[];
  // 9D Random Forest features: [lengthMm, aspectRatio, shapeUniformity, colorUniformity, brokenPct, damagedPct, discoloredPct, impurityPct, moisturePct]
  rfFeatures: number[];
  moisturePct: number;
  previewUrl?: string;
  addedAt: string;
}

export interface TrainingEpochPoint {
  epoch: number;
  cnnLoss: number;
  defectAccuracy: number;
  cropAccuracy: number;
  rfAccuracy: number;
  yoloMap: number;
}

export interface DecisionTreeNode {
  isLeaf: boolean;
  featureIndex?: number;
  threshold?: number;
  left?: DecisionTreeNode;
  right?: DecisionTreeNode;
  classCounts?: number[];
  predictedClass?: number;
}

export interface CnnWeights {
  w1: number[][];
  b1: number[];
  wCrop: number[][];
  bCrop: number[];
}

export interface DefectCnnWeights {
  // 6 per-kernel morphology+color features -> 16 ReLU -> 5 defect classes
  w1: number[][];
  b1: number[];
  wOut: number[][];
  bOut: number[];
}

export interface HybridModelState {
  version: string;
  cnnBackbone: CnnBackbone;
  yoloVersion: string;
  trainedAt: string;
  epochsTrained: number;
  rfTreesCount: number;
  rfMaxDepth: number;
  yoloConfThreshold: number;
  opencvDenoiseKernel: 3 | 5;
  sampleCount: number;
  cropAccuracyPct: number;
  defectAccuracyPct: number;
  yoloMapPct: number;
  rfAccuracyPct: number;
  finalLoss: number;
  featureImportances: number[];
  confusionMatrix: number[][];
  cnnWeights: CnnWeights;
  defectCnnWeights: DefectCnnWeights;
  rfForest: DecisionTreeNode[];
  history: TrainingEpochPoint[];
}
