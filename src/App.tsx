/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useState } from 'react';
import { AnalyzeView } from './components/AnalyzeView';
import { DashboardView } from './components/DashboardView';
import { DefectsView } from './components/DefectsView';
import { Header } from './components/Header';
import {
  CalibrationModal,
  ProfileModal,
  StandardsModal,
  WeeklySummaryModal,
} from './components/Modals';
import { Navigation } from './components/Navigation';
import { ReportsView } from './components/ReportsView';
import { TrainView } from './components/TrainView';
import { INITIAL_BATCHES, INITIAL_NOTIFICATIONS, INITIAL_TELEMETRY } from './data/grainData';
import {
  GrainBatch,
  GradeStatus,
  HybridModelState,
  NotificationItem,
  SensorTelemetry,
  TabId,
  TrainingSample,
} from './types/grain';
import {
  batchToTrainingFeatures,
  createInitialHybridModelState,
  hydrateAndTrainOnReferenceImages,
  INITIAL_TRAINING_SAMPLES,
} from './utils/grainModelEngine';

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('dashboard');
  const [batches, setBatches] = useState<GrainBatch[]>(INITIAL_BATCHES);
  const [selectedBatchId, setSelectedBatchId] = useState<string>(INITIAL_BATCHES[0].id);
  const [telemetry, setTelemetry] = useState<SensorTelemetry>(INITIAL_TELEMETRY);
  const [notifications, setNotifications] = useState<NotificationItem[]>(INITIAL_NOTIFICATIONS);

  const [trainingSamples, setTrainingSamples] = useState<TrainingSample[]>(
    INITIAL_TRAINING_SAMPLES
  );
  const [activeModel, setActiveModel] = useState<HybridModelState>(() =>
    createInitialHybridModelState()
  );

  useEffect(() => {
    let cancelled = false;
    hydrateAndTrainOnReferenceImages(
      INITIAL_TRAINING_SAMPLES,
      createInitialHybridModelState()
    ).then(({ samples, model }) => {
      if (cancelled) return;
      setTrainingSamples(samples);
      setActiveModel(model);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const [calibrationOpen, setCalibrationOpen] = useState(false);
  const [standardsOpen, setStandardsOpen] = useState(false);
  const [summaryOpen, setSummaryOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);

  const handleInspectBatch = (batchId: string) => {
    setSelectedBatchId(batchId);
    setActiveTab('defects');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleAddBatch = (newBatch: GrainBatch) => {
    setBatches((prev) => [newBatch, ...prev.filter((b) => b.id !== newBatch.id)]);
    if (newBatch.grade === 'Poor') {
      setNotifications((prev) => [
        {
          id: `notif-${Date.now()}`,
          title: `Dockage Flag: ${newBatch.title}`,
          detail: `Discoloration (${newBatch.discolorPct}%) and foreign matter (${newBatch.foreignMatterPct}%) exceed intake tolerance.`,
          timeAgo: 'Just now',
          severity: 'error',
          batchId: newBatch.id,
          read: false,
        },
        ...prev,
      ]);
    }
  };

  const handleUpdateBatchGrade = (batchId: string, grade: GradeStatus, note: string) => {
    setBatches((prev) =>
      prev.map((b) =>
        b.id === batchId
          ? {
              ...b,
              grade,
              inspectorNotes: note,
            }
          : b
      )
    );
  };

  const handlePromoteBatchToTraining = (batch: GrainBatch) => {
    const sampleId = `LOT-${batch.id}`;
    setTrainingSamples((prev) => {
      if (prev.some((s) => s.id === sampleId)) return prev;
      const feats = batchToTrainingFeatures(batch);
      return [
        {
          id: sampleId,
          label: `${batch.title} (${batch.grade})`,
          crop: batch.crop,
          grade: batch.grade,
          source: 'Queue Lot',
          cnnFeatures: feats.cnnFeatures,
          rfFeatures: feats.rfFeatures,
          moisturePct: batch.moisturePct,
          addedAt: batch.timestampLabel,
        },
        ...prev,
      ];
    });
    setActiveTab('train');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleSelectTab = (tab: TabId) => {
    setActiveTab(tab);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const rejectedCount = batches.filter((b) => b.grade === 'Poor').length;

  return (
    <div className="min-h-screen flex flex-col bg-surface text-on-surface">
      <Header
        activeTab={activeTab}
        notifications={notifications}
        onMarkAllRead={() =>
          setNotifications((prev) => prev.map((n) => ({ ...n, read: true })))
        }
        onSelectNotificationBatch={handleInspectBatch}
        onOpenProfile={() => setProfileOpen(true)}
        onNavigateDashboard={() => handleSelectTab('dashboard')}
      />

      <Navigation
        activeTab={activeTab}
        onSelectTab={handleSelectTab}
        telemetry={telemetry}
        rejectedCount={rejectedCount}
      />

      <main className="flex-1 pt-16 pb-24 lg:pb-8 lg:pl-60 bg-surface">
        {activeTab === 'dashboard' && (
          <DashboardView
            batches={batches}
            telemetry={telemetry}
            activeModel={activeModel}
            onQuickScan={() => handleSelectTab('analyze')}
            onOpenTrain={() => handleSelectTab('train')}
            onInspectBatch={handleInspectBatch}
            onOpenReports={() => handleSelectTab('reports')}
            onOpenSummaryModal={() => setSummaryOpen(true)}
            onOpenCalibrationModal={() => setCalibrationOpen(true)}
            onOpenStandardsModal={() => setStandardsOpen(true)}
          />
        )}

        {activeTab === 'analyze' && (
          <AnalyzeView
            telemetry={telemetry}
            activeModel={activeModel}
            onAddBatch={handleAddBatch}
            onInspectNewBatch={(batch) => {
              setSelectedBatchId(batch.id);
              handleSelectTab('defects');
            }}
          />
        )}

        {activeTab === 'defects' && (
          <DefectsView
            batches={batches}
            selectedBatchId={selectedBatchId}
            onSelectBatchId={setSelectedBatchId}
            onUpdateBatchGrade={handleUpdateBatchGrade}
            onPromoteToTraining={handlePromoteBatchToTraining}
          />
        )}

        {activeTab === 'train' && (
          <TrainView
            samples={trainingSamples}
            batches={batches}
            activeModel={activeModel}
            onAddSample={(sample) =>
              setTrainingSamples((prev) => [sample, ...prev.filter((s) => s.id !== sample.id)])
            }
            onRemoveSample={(id) =>
              setTrainingSamples((prev) => prev.filter((s) => s.id !== id))
            }
            onDeployModel={(model) => {
              setActiveModel(model);
              setNotifications((prev) => [
                {
                  id: `notif-train-${Date.now()}`,
                  title: `Hybrid Model Deployed: ${model.version}`,
                  detail: `${model.cnnBackbone} (${model.cropAccuracyPct}%) + YOLO11 (${model.yoloMapPct}% mAP) + ${model.rfTreesCount}-tree Random Forest (${model.rfAccuracyPct}%).`,
                  timeAgo: 'Just now',
                  severity: 'info',
                  read: false,
                },
                ...prev,
              ]);
            }}
            onResetBaseline={() => {
              const baseModel = createInitialHybridModelState();
              setTrainingSamples(INITIAL_TRAINING_SAMPLES);
              setActiveModel(baseModel);
              hydrateAndTrainOnReferenceImages(INITIAL_TRAINING_SAMPLES, baseModel).then(
                ({ samples, model }) => {
                  setTrainingSamples(samples);
                  setActiveModel(model);
                }
              );
            }}
            onGoAnalyze={() => handleSelectTab('analyze')}
          />
        )}

        {activeTab === 'reports' && (
          <ReportsView
            batches={batches}
            onInspectBatch={handleInspectBatch}
            onOpenSummaryModal={() => setSummaryOpen(true)}
          />
        )}
      </main>

      {calibrationOpen && (
        <CalibrationModal
          telemetry={telemetry}
          onSave={setTelemetry}
          onClose={() => setCalibrationOpen(false)}
        />
      )}

      {standardsOpen && <StandardsModal onClose={() => setStandardsOpen(false)} />}

      {summaryOpen && (
        <WeeklySummaryModal batches={batches} onClose={() => setSummaryOpen(false)} />
      )}

      {profileOpen && (
        <ProfileModal telemetry={telemetry} onClose={() => setProfileOpen(false)} />
      )}
    </div>
  );
}
