//! Unified multi-destination Ratatui shell router (ADR-385 Rule 5 Step 4).
//!
//! Owns all migrated Ratatui destinations (`Home`, `Console`, `Logs`, `ACP`,
//! `Plugins`, `Kanban`, and `Schedules`) over a single authenticated `ShellControlSession`:
//! - Switches active views cleanly via generated `ShellContract` shortcuts
//!   (`Ctrl+1` Home, `Ctrl+2` Console, `F3` Logs, `Ctrl+7` Schedules, `Ctrl+0` ACP,
//!   `F8` Plugins, `F9` Kanban, plus compatibility shortcuts) while preserving each view's
//!   transient client state (scroll, draft, selection, filter).
//! - Keeps background `*.changed` push events coalesced and reconciles Console
//!   discovery in the background so pending approvals immediately surface in
//!   the global nav bar (ADR-385 Rule 3).
//! - Surfaces global attention badges (pending Console approvals take priority
//!   across all views; live Logs error counts surface when no approvals wait).

use std::time::Instant;

use ratatui::{
    crossterm::event::{KeyCode, KeyEvent, KeyModifiers},
    Frame,
};
use serde_json::{json, Value};

use crate::acp_protocol::{
    AcpChangedEvent, AcpCommandRequest, AcpCommandResponse, AcpConsoleFollowIntentPayload,
    AcpSnapshotResponse,
};
use crate::acp_view::{render_acp_view_with_attention, AcpUiIntent, AcpViewState};
use crate::calendar_protocol::{
    CalendarChangedEvent, CalendarCommandRequest, CalendarCommandResponse,
    CalendarNavigationTargetPayload, CalendarSnapshotResponse,
};
use crate::calendar_view::{
    render_calendar_view_with_attention, CalendarUiIntent, CalendarViewState,
};
use crate::console_protocol::{
    ConsoleChangedEvent, ConsoleReceipt, ConsoleReplyTail, ConsoleReplyTailRequest,
    ConsoleSnapshot, ConsoleSnapshotRequest,
};
use crate::console_view::{render_console_view_with_attention, ConsoleUiIntent, ConsoleViewState};
use crate::contract::{ResolvedPalette, ShellContract};
use crate::home_protocol::{
    HomeChangedEvent, HomeCommandRequest, HomeCommandResponse, HomeNavigationPayload,
    HomeSnapshotResponse,
};
use crate::home_view::{render_home_view_with_attention, HomeUiIntent, HomeViewState};
use crate::kanban_protocol::{
    KanbanChangedEvent, KanbanCommandRequest, KanbanCommandResponse, KanbanSnapshotResponse,
};
use crate::kanban_view::{render_kanban_view_with_attention, KanbanUiIntent, KanbanViewState};
use crate::logs_view::{
    render_logs_view_with_attention, sanitize_display_line, LogsUiIntent, LogsViewState,
    TransientNotice,
};
use crate::plugins_protocol::{
    PluginsChangedEvent, PluginsCommandRequest, PluginsCommandResponse, PluginsSnapshotResponse,
};
use crate::plugins_view::{render_plugins_view_with_attention, PluginsUiIntent, PluginsViewState};
use crate::protocol::{
    validate_handoff_destination, LogsChangedEvent, LogsCommandRequest, LogsCommandResponse,
    LogsSnapshotResponse, ShellHandoffReturnedEvent,
};
use crate::schedules_protocol::{
    SchedulesChangedEvent, SchedulesCommandRequest, SchedulesCommandResponse,
    SchedulesSnapshotResponse,
};
use crate::schedules_view::{
    render_schedules_view_with_attention, SchedulesUiIntent, SchedulesViewState,
};
use crate::watchlists_protocol::{
    WatchlistsChangedEvent, WatchlistsCommandRequest, WatchlistsCommandResponse,
    WatchlistsSnapshotResponse, WATCHLISTS_BACKENDS, WATCHLISTS_SECTIONS,
};
use crate::watchlists_view::{
    render_watchlists_view_with_attention, WatchlistsUiIntent, WatchlistsViewState,
};
use crate::workflows_protocol::{
    WorkflowsChangedEvent, WorkflowsCommandRequest, WorkflowsCommandResponse,
    WorkflowsSnapshotResponse,
};
use crate::workflows_view::{
    render_workflows_view_with_attention, WorkflowsUiIntent, WorkflowsViewState,
};
use crate::writing_protocol::{
    WritingChangedEvent, WritingCommandRequest, WritingCommandResponse, WritingSnapshotResponse,
    WRITING_BACKENDS, WRITING_MODES, WRITING_SECTIONS,
};
use crate::writing_view::{render_writing_view_with_attention, WritingUiIntent, WritingViewState};

/// Destinations currently native to the Ratatui shell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeDestination {
    Home,
    Console,
    Logs,
    Acp,
    Plugins,
    Kanban,
    Schedules,
    Workflows,
    Calendar,
    Watchlists,
    Writing,
}

impl NativeDestination {
    pub fn destination_id(self) -> &'static str {
        match self {
            Self::Home => "home",
            Self::Console => "console",
            Self::Logs => "logs",
            Self::Acp => "acp",
            Self::Plugins => "plugins",
            Self::Kanban => "kanban",
            Self::Schedules => "schedules",
            Self::Workflows => "workflows",
            Self::Calendar => "calendar",
            Self::Watchlists => "watchlists_collections",
            Self::Writing => "writing",
        }
    }

    pub fn from_destination_id(id: &str) -> Option<Self> {
        match id.trim().to_ascii_lowercase().as_str() {
            "home" => Some(Self::Home),
            "console" | "chat" | "coding" => Some(Self::Console),
            "logs" => Some(Self::Logs),
            "acp" => Some(Self::Acp),
            "plugins" => Some(Self::Plugins),
            "kanban" => Some(Self::Kanban),
            "schedules" => Some(Self::Schedules),
            "workflows" => Some(Self::Workflows),
            "calendar" => Some(Self::Calendar),
            "watchlists_collections" | "watchlists" | "subscriptions" | "subscription" => {
                Some(Self::Watchlists)
            }
            "writing" => Some(Self::Writing),
            _ => None,
        }
    }
}

/// Unified action emitted by `ShellAppState::handle_key_event`.
#[derive(Debug, Clone, PartialEq)]
pub enum ShellUiIntent {
    None,
    HomeSnapshot {
        refresh: bool,
    },
    HomeCommand(HomeCommandRequest),
    ConsoleSnapshot(ConsoleSnapshotRequest),
    ConsoleReplyTail(ConsoleReplyTailRequest),
    ConsoleCommand {
        action: String,
        target: Value,
        payload: Value,
    },
    LogsSnapshot {
        reseed: bool,
    },
    LogsCommand(LogsCommandRequest),
    AcpSnapshot {
        refresh: bool,
    },
    AcpCommand(AcpCommandRequest),
    PluginsSnapshot {
        refresh: bool,
    },
    PluginsCommand(PluginsCommandRequest),
    KanbanSnapshot {
        refresh: bool,
    },
    KanbanCommand(Box<KanbanCommandRequest>),
    SchedulesSnapshot {
        refresh: bool,
    },
    SchedulesCommand(Box<SchedulesCommandRequest>),
    WorkflowsSnapshot {
        refresh: bool,
    },
    WorkflowsCommand(Box<WorkflowsCommandRequest>),
    CalendarSnapshot {
        refresh: bool,
    },
    CalendarCommand(Box<CalendarCommandRequest>),
    WatchlistsSnapshot {
        refresh: bool,
    },
    WatchlistsCommand(Box<WatchlistsCommandRequest>),
    WritingSnapshot {
        refresh: bool,
    },
    WritingCommand(Box<WritingCommandRequest>),
    /// User requested a destination not yet migrated to Ratatui (Textual handoff boundary).
    UnmigratedDestination(String),
    Quit,
}

/// Multi-destination Ratatui shell state spanning Home, Console, Logs, ACP, Plugins, Kanban, and Schedules over one host session.
#[derive(Debug, Clone)]
pub struct ShellAppState {
    pub active: NativeDestination,
    pub home: HomeViewState,
    pub console: ConsoleViewState,
    pub logs: LogsViewState,
    pub acp: AcpViewState,
    pub plugins: PluginsViewState,
    pub kanban: KanbanViewState,
    pub schedules: SchedulesViewState,
    pub workflows: WorkflowsViewState,
    pub calendar: CalendarViewState,
    pub watchlists: WatchlistsViewState,
    pub writing: WritingViewState,
    /// Whether the connected host serves `home.*` natively. When `false` (for example
    /// a Textual host without a registered `HomeViewService`), `Ctrl+1` routes `"home"`
    /// through `UnmigratedDestination("home")` for terminal handoff instead of an error screen.
    pub home_available: bool,
    /// Whether the connected host serves `acp.*` natively. When `false`, `Ctrl+0` routes
    /// `"acp"` through `UnmigratedDestination("acp")` for terminal handoff.
    pub acp_available: bool,
    /// Whether the connected host serves `plugins.*` natively. When `false`, `F8` routes
    /// `"plugins"` through `UnmigratedDestination("plugins")` for terminal handoff.
    pub plugins_available: bool,
    /// Whether the connected host serves `kanban.*` natively. When `false`, `F9` routes
    /// `"kanban"` through `UnmigratedDestination("kanban")` for terminal handoff.
    pub kanban_available: bool,
    /// Whether the connected host serves `schedules.*` natively. When `false`, `Ctrl+7` routes
    /// `"schedules"` through `UnmigratedDestination("schedules")` for terminal handoff.
    pub schedules_available: bool,
    /// Whether the connected host serves `workflows.*` natively. When `false`, `Ctrl+8` routes
    /// `"workflows"` through `UnmigratedDestination("workflows")` for terminal handoff.
    pub workflows_available: bool,
    /// Whether the connected host serves `calendar.*` natively. When `false`, `F11` routes
    /// `"calendar"` through `UnmigratedDestination("calendar")` for terminal handoff.
    pub calendar_available: bool,
    /// Whether the connected host serves `watchlists.*` natively. When `false`, `Ctrl+5` routes
    /// `"watchlists_collections"` through `UnmigratedDestination("watchlists_collections")` for terminal handoff.
    pub watchlists_available: bool,
    /// Whether the connected host serves `writing.*` natively. When `false`, `F10` routes
    /// `"writing"` through `UnmigratedDestination("writing")` for terminal handoff.
    pub writing_available: bool,
    /// Most recent `HomeNavigationPayload` routed by `apply_home_command_response`
    /// (preserves deep-link `screen_context` for callers/handoff inspection).
    pub last_navigation_context: Option<HomeNavigationPayload>,
    /// Most recent `CalendarNavigationTargetPayload` emitted by `open_linked`.
    pub last_calendar_navigation: Option<CalendarNavigationTargetPayload>,
    /// Most recent `AcpConsoleFollowIntentPayload` routed by `apply_acp_command_response`.
    pub last_acp_follow_intent: Option<AcpConsoleFollowIntentPayload>,
    /// Optional conversation id requested by Home `resume_local_conversation_id` when
    /// Console has not hydrated its catalog yet.
    pub pending_console_resume_conversation_id: Option<String>,
    /// Set when a background discovery refresh updated Console while viewing another
    /// destination so returning to Console immediately re-hydrates the selected chat.
    pub console_needs_hydration: bool,
}

impl Default for ShellAppState {
    fn default() -> Self {
        Self::new(NativeDestination::Console)
    }
}

impl ShellAppState {
    pub fn new(start: NativeDestination) -> Self {
        Self {
            active: start,
            home: HomeViewState::new(),
            console: ConsoleViewState::new(),
            logs: LogsViewState::new(),
            acp: AcpViewState::new(),
            plugins: PluginsViewState::new(),
            kanban: KanbanViewState::new(),
            schedules: SchedulesViewState::new(),
            workflows: WorkflowsViewState::new(),
            calendar: CalendarViewState::new(),
            watchlists: WatchlistsViewState::new(),
            writing: WritingViewState::new(),
            home_available: true,
            acp_available: true,
            plugins_available: true,
            kanban_available: true,
            schedules_available: true,
            workflows_available: true,
            calendar_available: true,
            watchlists_available: true,
            writing_available: true,
            last_navigation_context: None,
            last_calendar_navigation: None,
            last_acp_follow_intent: None,
            pending_console_resume_conversation_id: None,
            console_needs_hydration: false,
        }
    }

    /// Global attention badge visible in the shared top nav bar across all views.
    ///
    /// Pending Console approvals (ADR-385 Rule 3 / ADR-236) take precedence over
    /// Home approval counts and Logs error counts so an approval raised while
    /// viewing any destination is never hidden.
    pub fn global_attention_badge(&self) -> Option<String> {
        if let Some(badge) = &self.console.attention_badge {
            return Some(badge.clone());
        }
        if self.home.latest_pending_approvals > 0 {
            return Some(format!("{} attn", self.home.latest_pending_approvals));
        }
        if self.logs.latest_error_count > 0 {
            return Some(format!("{} err", self.logs.latest_error_count));
        }
        None
    }

    /// Expire transient notices on all views and return `true` if any cleared.
    pub fn expire_notices_if_needed(&mut self, now: Instant) -> bool {
        let had_home = self.home.notice.is_some();
        let had_console = self.console.notice.is_some();
        let had_logs = self.logs.notice.is_some();
        let had_acp = self.acp.notice.is_some();
        let had_plugins = self.plugins.notice.is_some();
        let had_kanban = self.kanban.notice.is_some();
        let had_schedules = self.schedules.notice.is_some();
        let had_workflows = self.workflows.notice.is_some();
        let had_calendar = self.calendar.notice.is_some();
        let had_watchlists = self.watchlists.notice.is_some();
        let had_writing = self.writing.notice.is_some();
        self.home.expire_notice_if_needed(now);
        self.console.expire_notice_if_needed(now);
        self.logs.expire_notice_if_needed(now);
        self.acp.expire_notice_if_needed(now);
        self.plugins.expire_notice_if_needed(now);
        self.kanban.expire_notice_if_needed(now);
        self.schedules.expire_notice_if_needed(now);
        self.workflows.expire_notice_if_needed(now);
        self.calendar.expire_notice_if_needed(now);
        self.watchlists.expire_notice_if_needed(now);
        self.writing.expire_notice_if_needed(now);
        (had_home && self.home.notice.is_none())
            || (had_console && self.console.notice.is_none())
            || (had_logs && self.logs.notice.is_none())
            || (had_acp && self.acp.notice.is_none())
            || (had_plugins && self.plugins.notice.is_none())
            || (had_kanban && self.kanban.notice.is_none())
            || (had_schedules && self.schedules.notice.is_none())
            || (had_workflows && self.workflows.notice.is_none())
            || (had_calendar && self.calendar.notice.is_none())
            || (had_watchlists && self.watchlists.notice.is_none())
            || (had_writing && self.writing.notice.is_none())
    }

    /// Take pending OSC 52 clipboard text from whichever destination produced it.
    pub fn take_pending_clipboard(&mut self) -> Option<String> {
        self.logs.take_pending_clipboard()
    }

    /// Record a `console.changed` push event even when Logs is active.
    ///
    /// When viewing Logs, any advancing `console.changed` (including mid-stream
    /// `reset_required: None` events) schedules a background discovery snapshot
    /// so pending approvals on *any* live chat immediately surface in the nav bar
    /// (ADR-385 Rule 3).
    pub fn note_console_changed(&mut self, event: &ConsoleChangedEvent) -> bool {
        let changed = self.console.note_changed_event(event);
        if changed && self.active != NativeDestination::Console {
            self.console.pending_snapshot_refresh = true;
            self.console.pending_discovery_refresh = true;
        }
        changed
    }

    /// Record a `logs.changed` push event even when another destination is active.
    pub fn note_logs_changed(&mut self, event: &LogsChangedEvent) -> bool {
        self.logs.note_changed_event(event)
    }

    /// Record a `home.changed` push event even when another destination is active.
    pub fn note_home_changed(&mut self, event: &HomeChangedEvent) -> bool {
        self.home.note_changed_event(event)
    }

    /// Record an `acp.changed` push event even when another destination is active.
    pub fn note_acp_changed(&mut self, event: &AcpChangedEvent) -> bool {
        self.acp.note_changed_event(event)
    }

    /// Record a `plugins.changed` push event even when another destination is active.
    pub fn note_plugins_changed(&mut self, event: &PluginsChangedEvent) -> bool {
        self.plugins.note_changed_event(event)
    }

    pub fn apply_plugins_snapshot(&mut self, snapshot: PluginsSnapshotResponse) {
        self.plugins.apply_snapshot(snapshot);
    }

    pub fn apply_plugins_snapshot_with_refresh(
        &mut self,
        snapshot: PluginsSnapshotResponse,
        was_refresh: bool,
    ) {
        self.plugins
            .apply_snapshot_with_refresh(snapshot, was_refresh);
    }

    pub fn apply_plugins_command_response(&mut self, response: PluginsCommandResponse) {
        self.plugins.apply_command_response(response);
    }

    /// Record a `kanban.changed` push event even when another destination is active.
    pub fn note_kanban_changed(&mut self, event: &KanbanChangedEvent) -> bool {
        self.kanban.note_changed_event(event)
    }

    pub fn apply_kanban_snapshot(&mut self, snapshot: KanbanSnapshotResponse) {
        self.kanban.apply_snapshot(snapshot);
    }

    pub fn apply_kanban_snapshot_with_refresh(
        &mut self,
        snapshot: KanbanSnapshotResponse,
        was_refresh: bool,
    ) {
        self.kanban
            .apply_snapshot_with_refresh(snapshot, was_refresh);
    }

    pub fn apply_kanban_command_response(&mut self, response: KanbanCommandResponse) {
        self.kanban.apply_command_response(response);
    }

    /// Record a `schedules.changed` push event even when another destination is active.
    pub fn note_schedules_changed(&mut self, event: &SchedulesChangedEvent) -> bool {
        self.schedules.note_changed_event(event)
    }

    pub fn apply_schedules_snapshot(&mut self, snapshot: SchedulesSnapshotResponse) {
        self.schedules.apply_snapshot(snapshot);
    }

    pub fn apply_schedules_snapshot_with_refresh(
        &mut self,
        snapshot: SchedulesSnapshotResponse,
        was_refresh: bool,
    ) {
        self.schedules
            .apply_snapshot_with_refresh(snapshot, was_refresh);
    }

    pub fn apply_schedules_command_response(&mut self, response: SchedulesCommandResponse) {
        self.schedules.apply_command_response(response);
    }

    /// Record a `workflows.changed` push event even when another destination is active.
    pub fn note_workflows_changed(&mut self, event: &WorkflowsChangedEvent) -> bool {
        self.workflows.note_changed_event(event)
    }

    pub fn apply_workflows_snapshot(&mut self, snapshot: WorkflowsSnapshotResponse) {
        self.workflows.apply_snapshot(snapshot);
    }

    pub fn apply_workflows_snapshot_with_refresh(
        &mut self,
        snapshot: WorkflowsSnapshotResponse,
        was_refresh: bool,
    ) {
        self.workflows
            .apply_snapshot_with_refresh(snapshot, was_refresh);
    }

    pub fn apply_workflows_command_response(&mut self, response: WorkflowsCommandResponse) {
        self.workflows.apply_command_response(response);
    }

    /// Record a `calendar.changed` push event even when another destination is active.
    pub fn note_calendar_changed(&mut self, event: &CalendarChangedEvent) -> bool {
        self.calendar.note_changed_event(event.clone())
    }

    pub fn apply_calendar_snapshot(&mut self, snapshot: CalendarSnapshotResponse) {
        self.calendar.apply_snapshot(snapshot);
    }

    pub fn apply_calendar_snapshot_with_refresh(
        &mut self,
        snapshot: CalendarSnapshotResponse,
        was_refresh: bool,
    ) {
        self.calendar
            .apply_snapshot_with_refresh(snapshot, was_refresh);
    }

    /// Apply a `calendar.command.response` and route any safe internal link handoff
    /// (`schedules` natively in `ShellRouter`, `library` via validated Textual handoff).
    pub fn apply_calendar_command_response(
        &mut self,
        response: CalendarCommandResponse,
        contract: &ShellContract,
    ) -> ShellUiIntent {
        self.calendar
            .apply_command_response(response, Instant::now());
        if let Some(nav) = self.calendar.take_navigation() {
            let target_route = nav.target_route.clone();
            let task_id = nav
                .screen_context
                .get("task_id")
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            self.last_calendar_navigation = Some(nav);
            if matches!(
                NativeDestination::from_destination_id(&target_route),
                Some(NativeDestination::Schedules)
            ) && self.schedules_available
            {
                self.active = NativeDestination::Schedules;
                if let Some(tid) = task_id {
                    let cmd = SchedulesCommandRequest::apply_nav_context(Some(tid), None);
                    if cmd.validate().is_ok() {
                        return ShellUiIntent::SchedulesCommand(Box::new(cmd));
                    }
                }
                return ShellUiIntent::SchedulesSnapshot { refresh: true };
            }
            return self.route_destination_id(&target_route, contract);
        }
        ShellUiIntent::None
    }

    /// Record a `watchlists.changed` push event even when another destination is active.
    pub fn note_watchlists_changed(&mut self, event: &WatchlistsChangedEvent) -> bool {
        self.watchlists.note_changed(event)
    }

    pub fn apply_watchlists_snapshot(&mut self, snapshot: WatchlistsSnapshotResponse) {
        self.watchlists.apply_snapshot(snapshot);
    }

    pub fn apply_watchlists_snapshot_with_refresh(
        &mut self,
        snapshot: WatchlistsSnapshotResponse,
        was_refresh: bool,
    ) {
        self.watchlists
            .apply_snapshot_with_refresh(snapshot, was_refresh);
    }

    pub fn apply_watchlists_command_response(&mut self, response: WatchlistsCommandResponse) {
        self.watchlists.apply_command_response(response);
    }

    /// Record a `writing.changed` push event even when another destination is active.
    pub fn note_writing_changed(&mut self, event: &WritingChangedEvent) -> bool {
        self.writing.note_changed(event)
    }

    pub fn apply_writing_snapshot(&mut self, snapshot: WritingSnapshotResponse) {
        self.writing.apply_snapshot(snapshot);
    }

    pub fn apply_writing_snapshot_with_refresh(
        &mut self,
        snapshot: WritingSnapshotResponse,
        was_refresh: bool,
    ) {
        self.writing
            .apply_snapshot_with_refresh(snapshot, was_refresh);
    }

    pub fn apply_writing_command_response(&mut self, response: WritingCommandResponse) {
        self.writing.apply_command_response(response);
    }

    pub fn apply_acp_snapshot(&mut self, snapshot: AcpSnapshotResponse) {
        self.acp.apply_snapshot(snapshot);
    }

    pub fn apply_acp_snapshot_with_refresh(
        &mut self,
        snapshot: AcpSnapshotResponse,
        was_refresh: bool,
    ) {
        self.acp.apply_snapshot_with_refresh(snapshot, was_refresh);
    }

    /// Apply an `acp.command.response` and route any accepted `follow_intent`
    /// natively to Console (preserving `last_acp_follow_intent`, forcing a fresh
    /// Console discovery refresh, and surfacing a follow notice on Console).
    pub fn apply_acp_command_response(
        &mut self,
        response: AcpCommandResponse,
        contract: &ShellContract,
    ) -> ShellUiIntent {
        let _ = self.acp.apply_command_response(response);
        if let Some(intent) = self.acp.take_pending_follow_intent() {
            let dest = intent.destination.clone();
            let title = sanitize_display_line(&intent.title);
            self.last_acp_follow_intent = Some(intent);
            if matches!(
                NativeDestination::from_destination_id(&dest),
                Some(NativeDestination::Console)
            ) {
                self.active = NativeDestination::Console;
                self.console.active_reply_tail = None;
                self.console.pending_reply_tail = false;
                self.console.pending_snapshot_refresh = true;
                self.console.pending_discovery_refresh = true;
                self.console_needs_hydration = true;
                self.acp.notice = None;
                let notice_text = if title.is_empty() {
                    "Following ACP session in Console".to_string()
                } else {
                    format!("Following ACP session: {title}")
                };
                self.console.notice = Some(TransientNotice::info(notice_text));
                return ShellUiIntent::ConsoleSnapshot(ConsoleSnapshotRequest {
                    target: None,
                    cursor: None,
                    limit: Some(50),
                    receipt_cursor: None,
                });
            }
            return self.route_destination_id(&dest, contract);
        }
        ShellUiIntent::None
    }

    pub fn apply_home_snapshot(&mut self, snapshot: HomeSnapshotResponse) {
        self.home.apply_snapshot(snapshot);
    }

    pub fn apply_home_snapshot_with_refresh(
        &mut self,
        snapshot: HomeSnapshotResponse,
        was_refresh: bool,
    ) {
        self.home.apply_snapshot_with_refresh(snapshot, was_refresh);
    }

    /// Apply a `home.command.response` and route any returned `HomeNavigationPayload`
    /// natively (for migrated destinations, honoring `resume_local_conversation_id` on
    /// Console) or via validated `UnmigratedDestination` handoff.
    pub fn apply_home_command_response(
        &mut self,
        response: HomeCommandResponse,
        contract: &ShellContract,
    ) -> ShellUiIntent {
        let _ = self.home.apply_command_response(response);
        if let Some(nav) = self.home.take_pending_navigation() {
            let target_route = nav.target_route.clone();
            let resume_conv_id = nav
                .screen_context
                .get("resume_local_conversation_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let kanban_board_key = nav
                .screen_context
                .get("kanban_board_key")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let kanban_column = nav
                .screen_context
                .get("kanban_column")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let kanban_card_id = nav
                .screen_context
                .get("kanban_card_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let schedules_task_id = nav
                .screen_context
                .get("task_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let context_view = nav
                .screen_context
                .get("view")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let workflow_id = nav
                .screen_context
                .get("workflow_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let calendar_view_mode = nav
                .screen_context
                .get("view_mode")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let calendar_anchor_date = nav
                .screen_context
                .get("anchor_date")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let calendar_source_mode = nav
                .screen_context
                .get("source_mode")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let calendar_item_key = nav
                .screen_context
                .get("item_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let calendar_item_id = nav
                .screen_context
                .get("calendar_item_id")
                .and_then(Value::as_i64)
                .filter(|&v| v > 0);
            let watchlists_section = nav
                .screen_context
                .get("section")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .map(|s| {
                    if s == "briefings" {
                        "artifacts".to_string()
                    } else {
                        s
                    }
                })
                .filter(|s| WATCHLISTS_SECTIONS.contains(&s.as_str()));
            let watchlists_backend = nav
                .screen_context
                .get("backend")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| WATCHLISTS_BACKENDS.contains(&s.as_str()));
            let watchlists_wl_id = nav
                .screen_context
                .get("watchlist_id")
                .and_then(Value::as_i64)
                .filter(|&v| v > 0);
            let watchlists_run_id = nav
                .screen_context
                .get("run_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let watchlists_briefing_id = nav
                .screen_context
                .get("briefing_id")
                .and_then(Value::as_i64)
                .filter(|&v| v > 0);
            let writing_section = nav
                .screen_context
                .get("section")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| WRITING_SECTIONS.contains(&s.as_str()));
            let writing_mode = nav
                .screen_context
                .get("mode")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| WRITING_MODES.contains(&s.as_str()));
            let writing_backend = nav
                .screen_context
                .get("backend")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| WRITING_BACKENDS.contains(&s.as_str()));
            let writing_project_id = nav
                .screen_context
                .get("project_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let writing_scene_id = nav
                .screen_context
                .get("scene_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            self.last_navigation_context = Some(nav);

            if matches!(
                NativeDestination::from_destination_id(&target_route),
                Some(NativeDestination::Console)
            ) {
                if let Some(conv_id) = resume_conv_id {
                    return self.route_console_with_resume_conversation(conv_id);
                }
            }
            if matches!(
                NativeDestination::from_destination_id(&target_route),
                Some(NativeDestination::Kanban)
            ) && self.kanban_available
                && (kanban_board_key.is_some()
                    || kanban_column.is_some()
                    || kanban_card_id.is_some())
            {
                self.active = NativeDestination::Kanban;
                let cmd = KanbanCommandRequest::apply_nav_context(
                    kanban_board_key,
                    kanban_column,
                    kanban_card_id,
                );
                if cmd.validate().is_ok() {
                    return ShellUiIntent::KanbanCommand(Box::new(cmd));
                }
                return ShellUiIntent::KanbanSnapshot { refresh: true };
            }
            if matches!(
                NativeDestination::from_destination_id(&target_route),
                Some(NativeDestination::Schedules)
            ) && self.schedules_available
                && (schedules_task_id.is_some() || context_view.is_some())
            {
                self.active = NativeDestination::Schedules;
                let cmd =
                    SchedulesCommandRequest::apply_nav_context(schedules_task_id, context_view);
                if cmd.validate().is_ok() {
                    return ShellUiIntent::SchedulesCommand(Box::new(cmd));
                }
                return ShellUiIntent::SchedulesSnapshot { refresh: true };
            }
            if matches!(
                NativeDestination::from_destination_id(&target_route),
                Some(NativeDestination::Workflows)
            ) && self.workflows_available
                && (workflow_id.is_some() || context_view.is_some())
            {
                self.active = NativeDestination::Workflows;
                let cmd = WorkflowsCommandRequest::apply_nav_context(workflow_id, context_view);
                if cmd.validate().is_ok() {
                    return ShellUiIntent::WorkflowsCommand(Box::new(cmd));
                }
                return ShellUiIntent::WorkflowsSnapshot { refresh: true };
            }
            if matches!(
                NativeDestination::from_destination_id(&target_route),
                Some(NativeDestination::Calendar)
            ) && self.calendar_available
                && (calendar_view_mode.is_some()
                    || calendar_anchor_date.is_some()
                    || calendar_source_mode.is_some()
                    || calendar_item_key.is_some()
                    || calendar_item_id.is_some())
            {
                self.active = NativeDestination::Calendar;
                let cmd = CalendarCommandRequest {
                    action: "apply_nav_context".to_string(),
                    view_mode: calendar_view_mode,
                    anchor_date: calendar_anchor_date,
                    source_mode: calendar_source_mode,
                    item_id: calendar_item_key,
                    calendar_item_id,
                    ..CalendarCommandRequest::default()
                };
                if cmd.validate().is_ok() {
                    return ShellUiIntent::CalendarCommand(Box::new(cmd));
                }
                return ShellUiIntent::CalendarSnapshot { refresh: true };
            }
            if matches!(
                NativeDestination::from_destination_id(&target_route),
                Some(NativeDestination::Watchlists)
            ) && self.watchlists_available
                && (watchlists_section.is_some()
                    || watchlists_backend.is_some()
                    || watchlists_wl_id.is_some()
                    || watchlists_run_id.is_some()
                    || watchlists_briefing_id.is_some())
            {
                self.watchlists.reset_transient_modals();
                self.active = NativeDestination::Watchlists;
                let cmd = WatchlistsCommandRequest {
                    action: "apply_nav_context".to_string(),
                    section: watchlists_section,
                    backend: watchlists_backend,
                    watchlist_id: watchlists_wl_id,
                    run_id: watchlists_run_id,
                    briefing_id: watchlists_briefing_id,
                    ..WatchlistsCommandRequest::default()
                };
                if cmd.validate().is_ok() {
                    return ShellUiIntent::WatchlistsCommand(Box::new(cmd));
                }
                return ShellUiIntent::WatchlistsSnapshot { refresh: true };
            }
            if matches!(
                NativeDestination::from_destination_id(&target_route),
                Some(NativeDestination::Writing)
            ) && self.writing_available
                && (writing_section.is_some()
                    || writing_mode.is_some()
                    || writing_backend.is_some()
                    || writing_project_id.is_some()
                    || writing_scene_id.is_some())
            {
                self.writing.reset_transient_modals();
                self.active = NativeDestination::Writing;
                let cmd = WritingCommandRequest {
                    action: "apply_nav_context".to_string(),
                    section: writing_section,
                    mode: writing_mode,
                    backend: writing_backend,
                    project_id: writing_project_id,
                    scene_id: writing_scene_id,
                    ..WritingCommandRequest::default()
                };
                if cmd.validate().is_ok() {
                    return ShellUiIntent::WritingCommand(Box::new(cmd));
                }
                return ShellUiIntent::WritingSnapshot { refresh: true };
            }
            return self.route_destination_id(&target_route, contract);
        }
        ShellUiIntent::None
    }

    fn route_console_with_resume_conversation(&mut self, conv_id: String) -> ShellUiIntent {
        self.active = NativeDestination::Console;
        self.console.pending_discovery_refresh = false;
        self.console.active_reply_tail = None;
        self.console.pending_reply_tail = false;
        if let Some(idx) = self
            .console
            .discovered_chats
            .iter()
            .position(|c| c.conversation_id.as_deref() == Some(conv_id.as_str()))
        {
            self.console.selected_chat_index = idx;
            let is_live = self.console.discovered_chats[idx].live;
            if is_live {
                self.console.selected_target = self.console.selected_live_target();
                self.pending_console_resume_conversation_id = None;
                self.console.pending_snapshot_refresh = true;
                return ShellUiIntent::ConsoleSnapshot(self.console.build_snapshot_request(50));
            }
        }
        if let Some(snap) = &self.console.snapshot {
            self.console.selected_target = None;
            self.pending_console_resume_conversation_id = None;
            return ShellUiIntent::ConsoleCommand {
                action: "open".to_string(),
                target: json!({
                    "server_epoch": snap.server_epoch,
                    "console_id": snap.console_id,
                }),
                payload: json!({ "conversation_id": conv_id }),
            };
        }
        self.console.selected_target = None;
        self.pending_console_resume_conversation_id = Some(conv_id);
        ShellUiIntent::ConsoleSnapshot(self.console.build_snapshot_request(50))
    }

    pub fn apply_console_snapshot(&mut self, snapshot: ConsoleSnapshot) {
        let was_background = self.active != NativeDestination::Console;
        let was_discovery_request = self.console.pending_discovery_refresh;
        let is_discovery = snapshot.messages.is_empty()
            && snapshot.latest_message.is_none()
            && snapshot.chats.iter().any(|c| c.live);
        self.console.apply_snapshot(snapshot);
        let applied_target = self.console.selected_target.clone();
        if let Some(conv_id) = self.pending_console_resume_conversation_id.take() {
            self.console.active_reply_tail = None;
            self.console.pending_reply_tail = false;
            if let Some(idx) = self
                .console
                .discovered_chats
                .iter()
                .position(|c| c.conversation_id.as_deref() == Some(conv_id.as_str()))
            {
                self.console.selected_chat_index = idx;
                if self.console.discovered_chats[idx].live {
                    let target = self.console.selected_live_target();
                    self.console.selected_target = target.clone();
                    if is_discovery || applied_target != target {
                        self.console.pending_snapshot_refresh = true;
                    }
                } else {
                    self.console.selected_target = None;
                }
            }
        }
        if !was_background && was_discovery_request && self.console.selected_live_target().is_some()
        {
            self.console.pending_snapshot_refresh = true;
        }
        self.console_needs_hydration = was_background || is_discovery;
    }

    pub fn apply_console_reply_tail(&mut self, tail: ConsoleReplyTail) {
        self.console.apply_reply_tail(tail);
    }

    pub fn apply_console_receipt(&mut self, receipt: ConsoleReceipt) {
        self.console.apply_receipt(receipt);
    }

    pub fn apply_logs_snapshot(&mut self, snapshot: LogsSnapshotResponse) {
        self.logs.apply_snapshot(snapshot);
    }

    pub fn apply_logs_command_response(&mut self, response: LogsCommandResponse) {
        self.logs.apply_command_response(response);
    }

    /// Switch active native destination and return any immediate catch-up intent
    /// needed if the target destination has no snapshot yet or has pending updates.
    pub fn switch_to(&mut self, dest: NativeDestination) -> ShellUiIntent {
        if self.active == dest {
            return ShellUiIntent::None;
        }
        if self.active == NativeDestination::Watchlists {
            self.watchlists.reset_transient_modals();
        }
        if self.active == NativeDestination::Writing {
            self.writing.reset_transient_modals();
        }
        self.active = dest;
        match dest {
            NativeDestination::Home => {
                if self.home.snapshot.is_none() || self.home.needs_host_refresh {
                    ShellUiIntent::HomeSnapshot { refresh: true }
                } else if self.home.pending_reconcile {
                    ShellUiIntent::HomeSnapshot { refresh: false }
                } else {
                    ShellUiIntent::None
                }
            }
            NativeDestination::Console => {
                // When returning from Logs, hydrate the selected live chat (not discovery-only)
                // unless no live chat is selected yet.
                self.console.pending_discovery_refresh = false;
                if self.console.snapshot.is_none()
                    || self.console.pending_snapshot_refresh
                    || self.console_needs_hydration
                {
                    ShellUiIntent::ConsoleSnapshot(self.console.build_snapshot_request(50))
                } else if let Some(tail_req) = self.console.next_reply_tail_request() {
                    ShellUiIntent::ConsoleReplyTail(tail_req)
                } else {
                    ShellUiIntent::None
                }
            }
            NativeDestination::Logs => {
                if self.logs.snapshot.is_none() {
                    ShellUiIntent::LogsSnapshot { reseed: true }
                } else if self.logs.pending_reconcile {
                    ShellUiIntent::LogsSnapshot { reseed: false }
                } else {
                    ShellUiIntent::None
                }
            }
            NativeDestination::Acp => {
                if self.acp.snapshot.is_none() || self.acp.needs_host_refresh {
                    ShellUiIntent::AcpSnapshot { refresh: true }
                } else if self.acp.pending_reconcile {
                    ShellUiIntent::AcpSnapshot { refresh: false }
                } else {
                    ShellUiIntent::None
                }
            }
            NativeDestination::Plugins => {
                if self.plugins.snapshot.is_none() || self.plugins.needs_host_refresh {
                    ShellUiIntent::PluginsSnapshot { refresh: true }
                } else if self.plugins.pending_reconcile {
                    ShellUiIntent::PluginsSnapshot { refresh: false }
                } else {
                    ShellUiIntent::None
                }
            }
            NativeDestination::Kanban => {
                if self.kanban.snapshot.is_none() || self.kanban.needs_host_refresh {
                    ShellUiIntent::KanbanSnapshot { refresh: true }
                } else if self.kanban.pending_reconcile {
                    ShellUiIntent::KanbanSnapshot { refresh: false }
                } else {
                    ShellUiIntent::None
                }
            }
            NativeDestination::Schedules => {
                if self.schedules.snapshot.is_none() || self.schedules.needs_host_refresh {
                    ShellUiIntent::SchedulesSnapshot { refresh: true }
                } else if self.schedules.pending_reconcile {
                    ShellUiIntent::SchedulesSnapshot { refresh: false }
                } else {
                    ShellUiIntent::None
                }
            }
            NativeDestination::Workflows => {
                if self.workflows.snapshot.is_none() || self.workflows.needs_host_refresh {
                    ShellUiIntent::WorkflowsSnapshot { refresh: true }
                } else if self.workflows.pending_reconcile {
                    ShellUiIntent::WorkflowsSnapshot { refresh: false }
                } else {
                    ShellUiIntent::None
                }
            }
            NativeDestination::Calendar => {
                if self.calendar.snapshot.is_none() || self.calendar.needs_host_refresh {
                    ShellUiIntent::CalendarSnapshot { refresh: true }
                } else if self.calendar.pending_reconcile {
                    ShellUiIntent::CalendarSnapshot { refresh: false }
                } else {
                    ShellUiIntent::None
                }
            }
            NativeDestination::Watchlists => {
                if self.watchlists.snapshot.is_none() || self.watchlists.needs_host_refresh {
                    ShellUiIntent::WatchlistsSnapshot { refresh: true }
                } else if self.watchlists.pending_reconcile {
                    ShellUiIntent::WatchlistsSnapshot { refresh: false }
                } else {
                    ShellUiIntent::None
                }
            }
            NativeDestination::Writing => {
                if self.writing.snapshot.is_none() || self.writing.needs_host_refresh {
                    ShellUiIntent::WritingSnapshot { refresh: true }
                } else if self.writing.pending_reconcile {
                    ShellUiIntent::WritingSnapshot { refresh: false }
                } else {
                    ShellUiIntent::None
                }
            }
        }
    }

    /// Build the appropriate `ConsoleSnapshotRequest` for the current reconcile cycle:
    /// discovery (`target: None`) when reconciling in the background while viewing Logs
    /// (to capture pending decisions across *all* live chats), or targeted otherwise.
    pub fn build_console_reconcile_request(&self, limit: u32) -> ConsoleSnapshotRequest {
        if self.active != NativeDestination::Console {
            ConsoleSnapshotRequest {
                target: None,
                cursor: None,
                limit: Some(limit.clamp(1, 100)),
                receipt_cursor: None,
            }
        } else {
            self.console.build_snapshot_request(limit)
        }
    }

    /// Whether Console has immediate reconcile or Q6 reply-tail work runnable now.
    pub fn has_runnable_console_work(&self) -> bool {
        self.console.pending_snapshot_refresh
            || (self.active == NativeDestination::Console
                && self.console.next_reply_tail_request().is_some())
    }

    /// Whether Logs has immediate reconcile work runnable now.
    pub fn has_runnable_logs_work(&self) -> bool {
        self.active == NativeDestination::Logs && self.logs.pending_reconcile
    }

    /// Whether Home has immediate reconcile work runnable now.
    pub fn has_runnable_home_work(&self) -> bool {
        self.active == NativeDestination::Home && self.home.pending_reconcile
    }

    /// Whether ACP has immediate reconcile work runnable now.
    pub fn has_runnable_acp_work(&self) -> bool {
        self.active == NativeDestination::Acp && self.acp.pending_reconcile
    }

    /// Whether Plugins has immediate reconcile work runnable now.
    pub fn has_runnable_plugins_work(&self) -> bool {
        self.active == NativeDestination::Plugins && self.plugins.pending_reconcile
    }

    /// Whether Kanban has immediate reconcile work runnable now.
    pub fn has_runnable_kanban_work(&self) -> bool {
        self.active == NativeDestination::Kanban && self.kanban.pending_reconcile
    }

    /// Whether Schedules has immediate reconcile work runnable now.
    pub fn has_runnable_schedules_work(&self) -> bool {
        self.active == NativeDestination::Schedules && self.schedules.pending_reconcile
    }

    /// Whether Workflows has immediate reconcile work runnable now.
    pub fn has_runnable_workflows_work(&self) -> bool {
        self.active == NativeDestination::Workflows && self.workflows.pending_reconcile
    }

    /// Whether Calendar has immediate reconcile work runnable now.
    pub fn has_runnable_calendar_work(&self) -> bool {
        self.active == NativeDestination::Calendar && self.calendar.pending_reconcile
    }

    /// Whether Watchlists has immediate reconcile work runnable now.
    pub fn has_runnable_watchlists_work(&self) -> bool {
        self.active == NativeDestination::Watchlists && self.watchlists.pending_reconcile
    }

    /// Whether Writing has immediate reconcile work runnable now.
    pub fn has_runnable_writing_work(&self) -> bool {
        self.active == NativeDestination::Writing && self.writing.pending_reconcile
    }

    /// Whether any destination has immediate reconcile work runnable right now.
    pub fn has_immediate_work(&self) -> bool {
        self.has_runnable_home_work()
            || self.has_runnable_console_work()
            || self.has_runnable_logs_work()
            || self.has_runnable_acp_work()
            || self.has_runnable_plugins_work()
            || self.has_runnable_kanban_work()
            || self.has_runnable_schedules_work()
            || self.has_runnable_workflows_work()
            || self.has_runnable_calendar_work()
            || self.has_runnable_watchlists_work()
            || self.has_runnable_writing_work()
    }

    /// Set a transient error notice on the currently active destination.
    pub fn set_active_error(&mut self, msg: impl Into<String>) {
        let notice = TransientNotice::error(msg);
        match self.active {
            NativeDestination::Home => self.home.notice = Some(notice),
            NativeDestination::Console => self.console.notice = Some(notice),
            NativeDestination::Logs => self.logs.notice = Some(notice),
            NativeDestination::Acp => self.acp.notice = Some(notice),
            NativeDestination::Plugins => self.plugins.notice = Some(notice),
            NativeDestination::Kanban => self.kanban.notice = Some(notice),
            NativeDestination::Schedules => self.schedules.notice = Some(notice),
            NativeDestination::Workflows => self.workflows.notice = Some(notice),
            NativeDestination::Calendar => self.calendar.notice = Some(notice),
            NativeDestination::Watchlists => self.watchlists.notice = Some(notice),
            NativeDestination::Writing => self.writing.notice = Some(notice),
        }
    }

    /// Set a transient info notice on the currently active destination.
    pub fn set_active_info(&mut self, msg: impl Into<String>) {
        let notice = TransientNotice::info(msg);
        match self.active {
            NativeDestination::Home => self.home.notice = Some(notice),
            NativeDestination::Console => self.console.notice = Some(notice),
            NativeDestination::Logs => self.logs.notice = Some(notice),
            NativeDestination::Acp => self.acp.notice = Some(notice),
            NativeDestination::Plugins => self.plugins.notice = Some(notice),
            NativeDestination::Kanban => self.kanban.notice = Some(notice),
            NativeDestination::Schedules => self.schedules.notice = Some(notice),
            NativeDestination::Workflows => self.workflows.notice = Some(notice),
            NativeDestination::Calendar => self.calendar.notice = Some(notice),
            NativeDestination::Watchlists => self.watchlists.notice = Some(notice),
            NativeDestination::Writing => self.writing.notice = Some(notice),
        }
    }

    /// Dispatch a keyboard event to the active destination and handle native switching.
    pub fn handle_key_event(&mut self, key: KeyEvent, contract: &ShellContract) -> ShellUiIntent {
        match self.active {
            NativeDestination::Home => match self.home.handle_key_event(key, contract) {
                HomeUiIntent::None => ShellUiIntent::None,
                HomeUiIntent::Quit => ShellUiIntent::Quit,
                HomeUiIntent::RequestSnapshot { refresh } => {
                    ShellUiIntent::HomeSnapshot { refresh }
                }
                HomeUiIntent::SendCommand(cmd) => ShellUiIntent::HomeCommand(cmd),
                HomeUiIntent::SwitchDestination(dest_id) => {
                    self.route_destination_id(&dest_id, contract)
                }
            },
            NativeDestination::Console => match self.console.handle_key_event(key, contract) {
                ConsoleUiIntent::None => ShellUiIntent::None,
                ConsoleUiIntent::Quit => ShellUiIntent::Quit,
                ConsoleUiIntent::RequestSnapshot(req) => ShellUiIntent::ConsoleSnapshot(req),
                ConsoleUiIntent::RequestReplyTail(req) => ShellUiIntent::ConsoleReplyTail(req),
                ConsoleUiIntent::SubmitCommand {
                    action,
                    target,
                    payload,
                } => ShellUiIntent::ConsoleCommand {
                    action,
                    target,
                    payload,
                },
                ConsoleUiIntent::SwitchDestination(dest_id) => {
                    self.route_destination_id(&dest_id, contract)
                }
            },
            NativeDestination::Logs => match self.logs.handle_key_event(key, contract) {
                LogsUiIntent::None => ShellUiIntent::None,
                LogsUiIntent::Quit => ShellUiIntent::Quit,
                LogsUiIntent::RequestSnapshot { reseed } => ShellUiIntent::LogsSnapshot { reseed },
                LogsUiIntent::SendCommand(cmd) => ShellUiIntent::LogsCommand(cmd),
                LogsUiIntent::SwitchDestination(dest_id) => {
                    self.route_destination_id(&dest_id, contract)
                }
            },
            NativeDestination::Acp => match self.acp.handle_key_event(key, contract) {
                AcpUiIntent::None => ShellUiIntent::None,
                AcpUiIntent::Quit => ShellUiIntent::Quit,
                AcpUiIntent::RequestSnapshot { refresh } => ShellUiIntent::AcpSnapshot { refresh },
                AcpUiIntent::SendCommand(cmd) => ShellUiIntent::AcpCommand(cmd),
                AcpUiIntent::SwitchDestination(dest_id) => {
                    self.route_destination_id(&dest_id, contract)
                }
            },
            NativeDestination::Plugins => match self.plugins.handle_key_event(key, contract) {
                PluginsUiIntent::None => ShellUiIntent::None,
                PluginsUiIntent::Quit => ShellUiIntent::Quit,
                PluginsUiIntent::RequestSnapshot { refresh } => {
                    ShellUiIntent::PluginsSnapshot { refresh }
                }
                PluginsUiIntent::SendCommand(cmd) => ShellUiIntent::PluginsCommand(cmd),
                PluginsUiIntent::SwitchDestination(dest_id) => {
                    self.route_destination_id(&dest_id, contract)
                }
            },
            NativeDestination::Kanban => match self.kanban.handle_key_event(key, contract) {
                KanbanUiIntent::None => ShellUiIntent::None,
                KanbanUiIntent::Quit => ShellUiIntent::Quit,
                KanbanUiIntent::RequestSnapshot { refresh } => {
                    ShellUiIntent::KanbanSnapshot { refresh }
                }
                KanbanUiIntent::SendCommand(cmd) => ShellUiIntent::KanbanCommand(cmd),
                KanbanUiIntent::SwitchDestination(dest_id) => {
                    self.route_destination_id(&dest_id, contract)
                }
            },
            NativeDestination::Schedules => match self.schedules.handle_key_event(key, contract) {
                SchedulesUiIntent::None => ShellUiIntent::None,
                SchedulesUiIntent::Quit => ShellUiIntent::Quit,
                SchedulesUiIntent::RequestSnapshot { refresh } => {
                    ShellUiIntent::SchedulesSnapshot { refresh }
                }
                SchedulesUiIntent::SendCommand(cmd) => ShellUiIntent::SchedulesCommand(cmd),
                SchedulesUiIntent::SwitchDestination(dest_id) => {
                    self.route_destination_id(&dest_id, contract)
                }
            },
            NativeDestination::Workflows => match self.workflows.handle_key_event(key, contract) {
                WorkflowsUiIntent::None => ShellUiIntent::None,
                WorkflowsUiIntent::Quit => ShellUiIntent::Quit,
                WorkflowsUiIntent::RequestSnapshot { refresh } => {
                    ShellUiIntent::WorkflowsSnapshot { refresh }
                }
                WorkflowsUiIntent::SendCommand(cmd) => ShellUiIntent::WorkflowsCommand(cmd),
                WorkflowsUiIntent::SwitchDestination(dest_id) => {
                    self.route_destination_id(&dest_id, contract)
                }
            },
            NativeDestination::Calendar => {
                match self
                    .calendar
                    .handle_key_event(key, contract, Instant::now())
                {
                    CalendarUiIntent::None => ShellUiIntent::None,
                    CalendarUiIntent::Quit => ShellUiIntent::Quit,
                    CalendarUiIntent::RequestSnapshot { refresh } => {
                        ShellUiIntent::CalendarSnapshot { refresh }
                    }
                    CalendarUiIntent::SendCommand(cmd) => ShellUiIntent::CalendarCommand(cmd),
                    CalendarUiIntent::SwitchDestination(dest_id) => {
                        self.route_destination_id(&dest_id, contract)
                    }
                }
            }
            NativeDestination::Watchlists => {
                match self
                    .watchlists
                    .handle_key_event(key, contract, Instant::now())
                {
                    WatchlistsUiIntent::None => ShellUiIntent::None,
                    WatchlistsUiIntent::Quit => ShellUiIntent::Quit,
                    WatchlistsUiIntent::RequestSnapshot { refresh } => {
                        ShellUiIntent::WatchlistsSnapshot { refresh }
                    }
                    WatchlistsUiIntent::SendCommand(cmd) => ShellUiIntent::WatchlistsCommand(cmd),
                    WatchlistsUiIntent::SwitchDestination(dest_id) => {
                        self.route_destination_id(&dest_id, contract)
                    }
                }
            }
            NativeDestination::Writing => {
                match self.writing.handle_key_event(key, contract, Instant::now()) {
                    WritingUiIntent::None => ShellUiIntent::None,
                    WritingUiIntent::Quit => ShellUiIntent::Quit,
                    WritingUiIntent::RequestSnapshot { refresh } => {
                        ShellUiIntent::WritingSnapshot { refresh }
                    }
                    WritingUiIntent::SendCommand(cmd) => ShellUiIntent::WritingCommand(cmd),
                    WritingUiIntent::SwitchDestination(dest_id) => {
                        self.route_destination_id(&dest_id, contract)
                    }
                }
            }
        }
    }

    fn route_destination_id(&mut self, dest_id: &str, contract: &ShellContract) -> ShellUiIntent {
        let normalized = dest_id.trim().to_ascii_lowercase();
        if let Some(native) = NativeDestination::from_destination_id(&normalized) {
            let available = match native {
                NativeDestination::Home => self.home_available,
                NativeDestination::Acp => self.acp_available,
                NativeDestination::Plugins => self.plugins_available,
                NativeDestination::Kanban => self.kanban_available,
                NativeDestination::Schedules => self.schedules_available,
                NativeDestination::Workflows => self.workflows_available,
                NativeDestination::Calendar => self.calendar_available,
                NativeDestination::Watchlists => self.watchlists_available,
                NativeDestination::Writing => self.writing_available,
                NativeDestination::Console | NativeDestination::Logs => true,
            };
            if available {
                return self.switch_to(native);
            }
        }
        if validate_handoff_destination(&normalized).is_err() {
            self.set_active_error(format!(
                "Invalid navigation destination '{}'",
                crate::logs_view::sanitize_display_line(dest_id)
            ));
            return ShellUiIntent::None;
        }
        if self.active == NativeDestination::Watchlists {
            self.watchlists.reset_transient_modals();
        }
        if self.active == NativeDestination::Writing {
            self.writing.reset_transient_modals();
        }
        let resolved_dest = contract
            .routes
            .route_aliases
            .get(&normalized)
            .map_or(normalized.as_str(), |alias| alias.destination_id.as_str());
        let label = contract
            .destination(resolved_dest)
            .map_or(normalized.as_str(), |d| d.label.as_str());
        self.set_active_info(format!(
            "'{label}' stays on Textual host (terminal handoff required)"
        ));
        ShellUiIntent::UnmigratedDestination(normalized)
    }
}

/// Result of applying a `shell.handoff.returned` event (ADR-385 Rule 3 / Q3).
#[derive(Debug, Clone, PartialEq)]
pub struct HandoffReturnOutcome {
    pub intents: Vec<ShellUiIntent>,
    /// Remaining late keys after a late key requested another Textual destination.
    pub forwarded_late_keys: Vec<String>,
}

impl ShellAppState {
    /// Apply a `shell.handoff.returned` event after Textual releases the terminal
    /// back to `tldw-shell` (ADR-385 Rule 3 / Q3):
    /// - Switches to `return_destination` if native (or forces refresh on active view).
    /// - Replays any `late_keys` in arrival order, stopping immediately on `Quit` or
    ///   another `UnmigratedDestination` handoff request (forwarding remaining keys).
    pub fn apply_handoff_return(
        &mut self,
        event: &ShellHandoffReturnedEvent,
        contract: &ShellContract,
    ) -> HandoffReturnOutcome {
        let mut intents = Vec::new();
        let mut forwarded_late_keys = Vec::new();
        // Returning from Textual may have modified config, logs, chats, or work items;
        // mark all native views stale so the active view refreshes cleanly.
        self.home.pending_reconcile = true;
        self.home.needs_host_refresh = true;
        self.console.pending_snapshot_refresh = true;
        self.logs.pending_reconcile = true;
        self.acp.pending_reconcile = true;
        self.acp.needs_host_refresh = true;
        self.plugins.pending_reconcile = true;
        self.plugins.needs_host_refresh = true;
        self.kanban.pending_reconcile = true;
        self.kanban.needs_host_refresh = true;
        self.schedules.pending_reconcile = true;
        self.schedules.needs_host_refresh = true;
        self.workflows.pending_reconcile = true;
        self.workflows.needs_host_refresh = true;
        self.calendar.pending_reconcile = true;
        self.calendar.needs_host_refresh = true;
        self.watchlists.pending_reconcile = true;
        self.watchlists.needs_host_refresh = true;
        self.watchlists.reset_transient_modals();
        self.writing.pending_reconcile = true;
        self.writing.needs_host_refresh = true;
        self.writing.reset_transient_modals();

        let mut allow_late_keys = true;
        if let Some(dest_id) = &event.return_destination {
            if let Some(native) = NativeDestination::from_destination_id(dest_id) {
                let native_available = match native {
                    NativeDestination::Home => self.home_available,
                    NativeDestination::Acp => self.acp_available,
                    NativeDestination::Plugins => self.plugins_available,
                    NativeDestination::Kanban => self.kanban_available,
                    NativeDestination::Schedules => self.schedules_available,
                    NativeDestination::Workflows => self.workflows_available,
                    NativeDestination::Calendar => self.calendar_available,
                    NativeDestination::Watchlists => self.watchlists_available,
                    NativeDestination::Writing => self.writing_available,
                    NativeDestination::Console | NativeDestination::Logs => true,
                };
                if !native_available {
                    allow_late_keys = false;
                } else if self.active != native {
                    let switch_intent = self.switch_to(native);
                    if switch_intent != ShellUiIntent::None {
                        intents.push(switch_intent);
                    }
                }
            } else {
                // Unknown or non-native return_destination: do not feed late keys to the wrong view.
                allow_late_keys = false;
            }
        }
        if intents.is_empty() {
            match self.active {
                NativeDestination::Home => {
                    intents.push(ShellUiIntent::HomeSnapshot { refresh: true });
                }
                NativeDestination::Console => {
                    self.console.pending_discovery_refresh = false;
                    intents.push(ShellUiIntent::ConsoleSnapshot(
                        self.console.build_snapshot_request(50),
                    ));
                }
                NativeDestination::Logs => {
                    intents.push(ShellUiIntent::LogsSnapshot {
                        reseed: self.logs.snapshot.is_none(),
                    });
                }
                NativeDestination::Acp => {
                    intents.push(ShellUiIntent::AcpSnapshot { refresh: true });
                }
                NativeDestination::Plugins => {
                    intents.push(ShellUiIntent::PluginsSnapshot { refresh: true });
                }
                NativeDestination::Kanban => {
                    intents.push(ShellUiIntent::KanbanSnapshot { refresh: true });
                }
                NativeDestination::Schedules => {
                    intents.push(ShellUiIntent::SchedulesSnapshot { refresh: true });
                }
                NativeDestination::Workflows => {
                    intents.push(ShellUiIntent::WorkflowsSnapshot { refresh: true });
                }
                NativeDestination::Calendar => {
                    intents.push(ShellUiIntent::CalendarSnapshot { refresh: true });
                }
                NativeDestination::Watchlists => {
                    intents.push(ShellUiIntent::WatchlistsSnapshot { refresh: true });
                }
                NativeDestination::Writing => {
                    intents.push(ShellUiIntent::WritingSnapshot { refresh: true });
                }
            }
        }

        if allow_late_keys {
            if let Some(keys) = &event.late_keys {
                for (idx, token) in keys.iter().enumerate() {
                    let Some(key_event) = parse_late_key(token) else {
                        continue;
                    };
                    let intent = self.handle_key_event(key_event, contract);
                    let is_handoff = matches!(intent, ShellUiIntent::UnmigratedDestination(_));
                    let is_quit = matches!(intent, ShellUiIntent::Quit);
                    if intent != ShellUiIntent::None {
                        intents.push(intent);
                    }
                    if is_handoff {
                        forwarded_late_keys.extend(keys[idx + 1..].iter().cloned());
                        break;
                    }
                    if is_quit {
                        break;
                    }
                }
            }
        }
        HandoffReturnOutcome {
            intents,
            forwarded_late_keys,
        }
    }
}

/// Parse one ADR-385 Rule 3 Q3 forwarded late-key descriptor (e.g. `"4"`, `"ctrl+2"`,
/// `"f3"`, `"down"`, `"enter"`, `"escape"`) into a crossterm `KeyEvent`.
pub fn parse_late_key(token: &str) -> Option<KeyEvent> {
    if token == " " {
        return Some(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE));
    }
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return None;
    }

    let mut modifiers = KeyModifiers::NONE;
    let base = if let Some(prefix) = trimmed.strip_suffix("++") {
        for part in prefix.split('+') {
            match part.trim().to_ascii_lowercase().as_str() {
                "ctrl" | "control" => modifiers |= KeyModifiers::CONTROL,
                "alt" | "meta" => modifiers |= KeyModifiers::ALT,
                "shift" => modifiers |= KeyModifiers::SHIFT,
                _ => return None,
            }
        }
        "+"
    } else if trimmed.contains('+') && trimmed != "+" {
        let mut parts = trimmed.split('+').peekable();
        let mut last = "";
        while let Some(part) = parts.next() {
            if parts.peek().is_some() {
                match part.trim().to_ascii_lowercase().as_str() {
                    "ctrl" | "control" => modifiers |= KeyModifiers::CONTROL,
                    "alt" | "meta" => modifiers |= KeyModifiers::ALT,
                    "shift" => modifiers |= KeyModifiers::SHIFT,
                    _ => return None,
                }
            } else {
                last = part;
            }
        }
        last
    } else {
        trimmed
    };

    let lower = base.to_ascii_lowercase();
    let code = match lower.as_str() {
        "enter" | "return" => KeyCode::Enter,
        "esc" | "escape" => KeyCode::Esc,
        "tab" => KeyCode::Tab,
        "backtab" => KeyCode::BackTab,
        "backspace" => KeyCode::Backspace,
        "delete" | "del" => KeyCode::Delete,
        "up" => KeyCode::Up,
        "down" => KeyCode::Down,
        "left" => KeyCode::Left,
        "right" => KeyCode::Right,
        "home" => KeyCode::Home,
        "end" => KeyCode::End,
        "pageup" | "pgup" => KeyCode::PageUp,
        "pagedown" | "pgdn" => KeyCode::PageDown,
        "space" => KeyCode::Char(' '),
        _ if lower.starts_with('f') && lower.len() <= 3 => {
            let n: u8 = lower[1..].parse().ok()?;
            if (1..=12).contains(&n) {
                KeyCode::F(n)
            } else {
                return None;
            }
        }
        _ => {
            let mut chars = base.chars();
            let ch = chars.next()?;
            if chars.next().is_some() || !ch.is_ascii() || ch.is_ascii_control() {
                return None;
            }
            if ch.is_ascii_uppercase() {
                modifiers |= KeyModifiers::SHIFT;
            }
            KeyCode::Char(ch)
        }
    };
    Some(KeyEvent::new(code, modifiers))
}

/// Render the active destination of `ShellAppState` using shared `ShellContract` tokens
/// and unified global attention badge (without mutating stored view badges).
pub fn render_shell_app(
    state: &mut ShellAppState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    let global_badge = state.global_attention_badge();
    match state.active {
        NativeDestination::Home => {
            render_home_view_with_attention(
                &mut state.home,
                global_badge.as_deref(),
                contract,
                palette,
                frame,
            );
        }
        NativeDestination::Console => {
            render_console_view_with_attention(
                &mut state.console,
                global_badge.as_deref(),
                contract,
                palette,
                frame,
            );
        }
        NativeDestination::Logs => {
            render_logs_view_with_attention(
                &mut state.logs,
                global_badge.as_deref(),
                contract,
                palette,
                frame,
            );
        }
        NativeDestination::Acp => {
            render_acp_view_with_attention(
                &mut state.acp,
                global_badge.as_deref(),
                contract,
                palette,
                frame,
            );
        }
        NativeDestination::Plugins => {
            render_plugins_view_with_attention(
                &mut state.plugins,
                global_badge.as_deref(),
                contract,
                palette,
                frame,
            );
        }
        NativeDestination::Kanban => {
            render_kanban_view_with_attention(
                &mut state.kanban,
                global_badge.as_deref(),
                contract,
                palette,
                frame,
            );
        }
        NativeDestination::Schedules => {
            render_schedules_view_with_attention(
                &mut state.schedules,
                global_badge.as_deref(),
                contract,
                palette,
                frame,
            );
        }
        NativeDestination::Workflows => {
            render_workflows_view_with_attention(
                &mut state.workflows,
                global_badge.as_deref(),
                contract,
                palette,
                frame,
            );
        }
        NativeDestination::Calendar => {
            render_calendar_view_with_attention(
                &mut state.calendar,
                global_badge.as_deref(),
                contract,
                palette,
                frame,
            );
        }
        NativeDestination::Watchlists => {
            render_watchlists_view_with_attention(
                &mut state.watchlists,
                global_badge.as_deref(),
                contract,
                palette,
                frame,
            );
        }
        NativeDestination::Writing => {
            render_writing_view_with_attention(
                &mut state.writing,
                global_badge.as_deref(),
                contract,
                palette,
                frame,
            );
        }
    }
}
