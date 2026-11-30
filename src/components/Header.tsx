import React, { useState } from 'react';
import { STITCH_ASSETS } from '../data/grainData';
import { NotificationItem, TabId } from '../types/grain';

interface HeaderProps {
  activeTab: TabId;
  notifications: NotificationItem[];
  onMarkAllRead: () => void;
  onSelectNotificationBatch: (batchId: string) => void;
  onOpenProfile: () => void;
  onNavigateDashboard: () => void;
}

const TAB_SUBTITLES: Record<TabId, string> = {
  dashboard: 'Dashboard',
  analyze: 'Optical Scan',
  defects: 'Defects Lab',
  train: 'Model Training',
  reports: 'Audit Reports',
};

export const Header: React.FC<HeaderProps> = ({
  activeTab,
  notifications,
  onMarkAllRead,
  onSelectNotificationBatch,
  onOpenProfile,
  onNavigateDashboard,
}) => {
  const [logoError, setLogoError] = useState(false);
  const [avatarError, setAvatarError] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);

  const unreadCount = notifications.filter((n) => !n.read).length;

  return (
    <header className="fixed top-0 left-0 right-0 z-50 bg-surface/85 backdrop-blur-xl shadow-[0_1px_8px_rgba(0,0,0,0.04)] pt-safe">
      <div className="h-16 px-4 lg:px-6 flex items-center justify-between gap-2 max-w-[1440px] mx-auto">
        {/* Left Brand Zone */}
        <button
          type="button"
          onClick={onNavigateDashboard}
          className="flex items-center gap-2 min-w-0 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary rounded-lg py-1 pr-2"
        >
          {!logoError ? (
            <img
              alt="Smart Grain Analysis Logo"
              className="h-8 w-8 rounded-lg object-contain flex-shrink-0"
              src={STITCH_ASSETS.logo}
              referrerPolicy="no-referrer"
              onError={() => setLogoError(true)}
            />
          ) : (
            <div className="h-8 w-8 rounded-lg bg-primary flex items-center justify-center text-on-primary flex-shrink-0">
              <span className="material-symbols-outlined text-lg">grain</span>
            </div>
          )}

          <div className="flex flex-col min-w-0">
            <div className="flex items-center gap-1 min-w-0">
              <span className="font-headline text-[1.125rem] leading-6 font-semibold text-primary truncate tracking-tight">
                Smart Grain AI
              </span>
              <span
                className="material-symbols-outlined text-secondary text-sm flex-shrink-0"
                title="Verified Calibrated Engine"
              >
                verified
              </span>
            </div>
            <div className="flex items-center gap-1">
              <span className="text-[0.8125rem] leading-4 text-on-surface-variant truncate">
                {TAB_SUBTITLES[activeTab]}
              </span>
            </div>
          </div>
        </button>

        {/* Right Controls */}
        <div className="flex items-center gap-2 flex-shrink-0 relative">
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-secondary-container/40 text-on-secondary-container">
            <span className="w-1.5 h-1.5 rounded-full bg-secondary animate-pulse" />
            <span className="text-[0.6875rem] leading-none font-bold uppercase tracking-wider whitespace-nowrap">
              Demo Mode
            </span>
          </div>

          <button
            type="button"
            aria-label="Notifications"
            aria-expanded={notifOpen}
            onClick={() => setNotifOpen((prev) => !prev)}
            className="w-11 h-11 flex items-center justify-center text-on-surface-variant hover:text-primary transition-colors relative active:scale-95 rounded-xl focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
          >
            <span className="material-symbols-outlined text-xl">notifications</span>
            {unreadCount > 0 && (
              <span className="absolute top-2.5 right-2.5 w-2 h-2 rounded-full bg-error" />
            )}
          </button>

          <button
            type="button"
            aria-label="Inspector Profile"
            onClick={() => {
              setNotifOpen(false);
              onOpenProfile();
            }}
            className="w-11 h-11 flex items-center justify-center active:scale-95 transition-transform rounded-xl focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
          >
            {!avatarError ? (
              <img
                alt="Inspector Profile"
                className="w-8 h-8 rounded-full object-cover shadow-[0_1px_3px_rgba(20,83,45,0.12)]"
                src={STITCH_ASSETS.avatar}
                referrerPolicy="no-referrer"
                onError={() => setAvatarError(true)}
              />
            ) : (
              <div className="w-8 h-8 rounded-full bg-primary-container text-on-primary flex items-center justify-center font-headline text-xs font-bold">
                AG
              </div>
            )}
          </button>

          {/* Notifications Popover */}
          {notifOpen && (
            <>
              <div
                className="fixed inset-0 z-40"
                aria-hidden="true"
                onClick={() => setNotifOpen(false)}
              />
              <div className="absolute right-0 top-13 z-50 w-80 sm:w-96 bg-surface-container-lowest rounded-xl shadow-lg border border-outline-variant/40 p-3">
                <div className="flex items-center justify-between pb-2 border-b border-outline-variant/30">
                  <span className="font-headline text-sm font-semibold text-on-surface">
                    Station Alerts ({unreadCount} unread)
                  </span>
                  {unreadCount > 0 && (
                    <button
                      type="button"
                      onClick={onMarkAllRead}
                      className="text-xs font-medium text-secondary hover:text-primary transition-colors"
                    >
                      Mark all read
                    </button>
                  )}
                </div>
                <div className="mt-2 flex flex-col gap-2 max-h-72 overflow-y-auto">
                  {notifications.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => {
                        setNotifOpen(false);
                        if (item.batchId) {
                          onSelectNotificationBatch(item.batchId);
                        }
                      }}
                      className={`w-full text-left p-2.5 rounded-lg transition-colors flex flex-col gap-1 ${
                        item.read ? 'bg-surface-container-low/50' : 'bg-surface-container-low'
                      } hover:bg-surface-container`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span
                          className={`text-xs font-semibold ${
                            item.severity === 'error'
                              ? 'text-error'
                              : item.severity === 'warning'
                              ? 'text-tertiary'
                              : 'text-secondary'
                          }`}
                        >
                          {item.title}
                        </span>
                        <span className="font-code text-[11px] text-on-surface-variant flex-shrink-0">
                          {item.timeAgo}
                        </span>
                      </div>
                      <p className="text-xs text-on-surface-variant leading-relaxed">
                        {item.detail}
                      </p>
                    </button>
                  ))}
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </header>
  );
};
