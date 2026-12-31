//! Parent-side authenticated loopback control broker (ADR-385 Rules 2 and 4).
//!
//! Speaks the exact `tldw_chatbook/Canvas/control_protocol.py` wire protocol:
//! - Listens on `127.0.0.1:0` (loopback only).
//! - Issues one-use launch environment variables (`CHATBOOK_CANVAS_CONTROL_*`),
//!   redacting the secret from `Debug` output.
//! - Loops accepting connections with a bounded 2 s per-connection handshake
//!   timeout (matching `control_protocol.py:780`), rejecting unauthenticated
//!   or malformed probes without killing the launch, and wiping the one-use
//!   secret only after successful authentication (or broker drop).
//! - Enforces the exact Python bounds on `child_id` (1..=200 visible ASCII),
//!   `secret` (32..=128 ASCII), and `runtime_snapshot_id` (64 lowercase hex).
//! - Sends `logs.snapshot.request` / `logs.command.request` frames with a
//!   positive `deadline_ms`, sends `control.cancel` on timeout, fails fast
//!   once the channel closes, and coalesces `logs.changed` in a single
//!   latest-wins slot (ADR-385 Rule 4: overflow is never a fault).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Serialize, Serializer};
use serde_json::json;

use crate::acp_protocol::{
    AcpChangedEvent, AcpCommandRequest, AcpCommandResponse, AcpSnapshotRequest, AcpSnapshotResponse,
};
use crate::calendar_protocol::{
    CalendarChangedEvent, CalendarCommandRequest, CalendarCommandResponse, CalendarSnapshotRequest,
    CalendarSnapshotResponse,
};
use crate::console_protocol::{
    ConsoleChangedEvent, ConsoleCommandRequest, ConsoleEventBatch, ConsoleEventsRequest,
    ConsoleReceipt, ConsoleReceiptRequest, ConsoleReplyTail, ConsoleReplyTailRequest,
    ConsoleSnapshot, ConsoleSnapshotRequest, ConsoleTicket, ConsoleTicketRequest,
};
use crate::home_protocol::{
    HomeChangedEvent, HomeCommandRequest, HomeCommandResponse, HomeSnapshotRequest,
    HomeSnapshotResponse,
};
use crate::kanban_protocol::{
    KanbanChangedEvent, KanbanCommandRequest, KanbanCommandResponse, KanbanSnapshotRequest,
    KanbanSnapshotResponse,
};
use crate::plugins_protocol::{
    PluginsChangedEvent, PluginsCommandRequest, PluginsCommandResponse, PluginsSnapshotRequest,
    PluginsSnapshotResponse,
};
use crate::protocol::{
    read_control_frame, read_control_frame_with_deadline, validate_identifier,
    validate_runtime_snapshot_id, validate_secret, write_control_frame, AuthRequestPayload,
    AuthResponsePayload, ControlErrorPayload, ControlMessage, HealthResponsePayload, HostIdentity,
    LogsChangedEvent, LogsCommandRequest, LogsCommandResponse, LogsSnapshotRequest,
    LogsSnapshotResponse, ProtocolError, ShellHandoffRequest, ShellHandoffResponse,
    ShellHandoffReturnedEvent, ShutdownResponsePayload, CONTROL_PROTOCOL_VERSION,
};
use crate::schedules_protocol::{
    SchedulesChangedEvent, SchedulesCommandRequest, SchedulesCommandResponse,
    SchedulesSnapshotRequest, SchedulesSnapshotResponse,
};
use crate::watchlists_protocol::{
    WatchlistsChangedEvent, WatchlistsCommandRequest, WatchlistsCommandResponse,
    WatchlistsSnapshotRequest, WatchlistsSnapshotResponse,
};
use crate::workflows_protocol::{
    WorkflowsChangedEvent, WorkflowsCommandRequest, WorkflowsCommandResponse,
    WorkflowsSnapshotRequest, WorkflowsSnapshotResponse,
};
use crate::writing_protocol::{
    WritingChangedEvent, WritingCommandRequest, WritingCommandResponse, WritingSnapshotRequest,
    WritingSnapshotResponse,
};

pub const ENV_HOST: &str = "CHATBOOK_CANVAS_CONTROL_HOST";
pub const ENV_PORT: &str = "CHATBOOK_CANVAS_CONTROL_PORT";
pub const ENV_CHILD_ID: &str = "CHATBOOK_CANVAS_CONTROL_CHILD_ID";
pub const ENV_SECRET: &str = "CHATBOOK_CANVAS_CONTROL_SECRET";
pub const ENV_VERSION: &str = "CHATBOOK_CANVAS_CONTROL_VERSION";

const PER_CONNECTION_AUTH_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_PRE_AUTH_FRAME_BYTES: usize = 4_096;
const MAX_REQUEST_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_CANCELLED_IDS: usize = 256;

static NEXT_INCARNATION_SEQ: AtomicU64 = AtomicU64::new(1);

/// Secret UTF-8 string whose backing heap bytes are explicitly zeroized on `Drop`
/// (with an optimizer barrier) and redacted from `Debug`.
#[derive(Clone)]
pub struct SecretString(Vec<u8>);

impl SecretString {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into().into_bytes())
    }

    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.0).unwrap_or("")
    }

    pub fn wipe(&mut self) {
        self.0.fill(0);
        std::hint::black_box(self.0.as_mut_slice());
        self.0.clear();
    }
}

impl Drop for SecretString {
    fn drop(&mut self) {
        self.wipe();
    }
}

impl Deref for SecretString {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

impl AsRef<str> for SecretString {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Debug for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("\"<redacted>\"")
    }
}

impl Serialize for SecretString {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

/// Launch environment variables passed to the spawned Python host child.
///
/// Redacts `secret` in `Debug` output to match `Canvas/control_protocol.py` and
/// zeroizes its secret buffer on drop.
#[derive(Clone)]
pub struct ChildLaunchEnv {
    pub host: String,
    pub port: u16,
    pub child_id: String,
    pub secret: SecretString,
    pub version: u32,
}

impl fmt::Debug for ChildLaunchEnv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChildLaunchEnv")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("child_id", &self.child_id)
            .field("secret", &"<redacted>")
            .field("version", &self.version)
            .finish()
    }
}

impl ChildLaunchEnv {
    pub fn as_env_map(&self) -> BTreeMap<String, String> {
        let mut map = BTreeMap::new();
        map.insert(ENV_HOST.to_string(), self.host.clone());
        map.insert(ENV_PORT.to_string(), self.port.to_string());
        map.insert(ENV_CHILD_ID.to_string(), self.child_id.clone());
        map.insert(ENV_SECRET.to_string(), self.secret.as_str().to_string());
        map.insert(ENV_VERSION.to_string(), self.version.to_string());
        map
    }
}

/// Parent-side loopback broker waiting for one authenticated host connection.
pub struct ShellControlBroker {
    listener: TcpListener,
    launch_env: ChildLaunchEnv,
    expected_runtime_snapshot_id: Option<String>,
    server_epoch: String,
    console_id: String,
    last_auth_error: Option<ProtocolError>,
}

impl Drop for ShellControlBroker {
    fn drop(&mut self) {
        self.launch_env.secret.wipe();
    }
}

fn mint_incarnation_token(prefix: &str) -> String {
    let seq = NEXT_INCARNATION_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    format!("{prefix}-{}-{seq:x}-{:x}", std::process::id(), nanos)
}

impl ShellControlBroker {
    /// Bind an ephemeral loopback socket (`127.0.0.1:0`) after validating
    /// `child_id`, `secret`, and optional `expected_runtime_snapshot_id`.
    pub fn bind(
        child_id: impl Into<String>,
        secret: impl Into<String>,
        expected_runtime_snapshot_id: Option<String>,
    ) -> Result<Self, ProtocolError> {
        let child_id = child_id.into();
        let secret = secret.into();
        validate_identifier(&child_id, "invalid_child_id")?;
        validate_secret(&secret)?;
        if let Some(ref snap_id) = expected_runtime_snapshot_id {
            validate_runtime_snapshot_id(snap_id)?;
        }

        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
        let listener = TcpListener::bind(addr)
            .map_err(|err| ProtocolError::new("transport_bind_failed", err.to_string()))?;
        listener
            .set_nonblocking(true)
            .map_err(|err| ProtocolError::new("transport_bind_failed", err.to_string()))?;
        let port = listener
            .local_addr()
            .map_err(|err| ProtocolError::new("transport_bind_failed", err.to_string()))?
            .port();
        let server_epoch = mint_incarnation_token("shell-epoch");
        let console_id = mint_incarnation_token("shell-console");
        Ok(Self {
            listener,
            launch_env: ChildLaunchEnv {
                host: "127.0.0.1".to_string(),
                port,
                child_id,
                secret: SecretString::new(secret),
                version: CONTROL_PROTOCOL_VERSION,
            },
            expected_runtime_snapshot_id,
            server_epoch,
            console_id,
            last_auth_error: None,
        })
    }

    pub fn launch_env(&self) -> &ChildLaunchEnv {
        &self.launch_env
    }

    pub fn last_auth_error(&self) -> Option<&ProtocolError> {
        self.last_auth_error.as_ref()
    }

    /// Perform one non-blocking accept attempt against the loopback listener.
    ///
    /// Returns `Ok(None)` when no peer is ready or when an unauthenticated probe was
    /// rejected (leaving the one-use secret intact for the legitimate host child).
    pub fn try_accept_once(
        &mut self,
        handshake_budget: Duration,
    ) -> Result<Option<ShellControlSession>, ProtocolError> {
        if self.launch_env.secret.is_empty() {
            return Err(ProtocolError::new(
                "broker_already_consumed",
                "launch secret already consumed",
            ));
        }

        match self.listener.accept() {
            Ok((mut stream, peer)) => {
                let budget = handshake_budget.min(PER_CONNECTION_AUTH_TIMEOUT);
                match self.try_authenticate(&mut stream, peer, budget) {
                    Ok(runtime_snapshot_id) => {
                        // Wipe the one-use secret immediately upon acceptance.
                        self.launch_env.secret.wipe();
                        stream.set_read_timeout(None).map_err(|err| {
                            ProtocolError::new("transport_io_error", err.to_string())
                        })?;
                        stream.set_write_timeout(None).map_err(|err| {
                            ProtocolError::new("transport_io_error", err.to_string())
                        })?;
                        Ok(Some(ShellControlSession::spawn(
                            stream,
                            runtime_snapshot_id,
                            HostIdentity {
                                server_epoch: self.server_epoch.clone(),
                                console_id: self.console_id.clone(),
                            },
                        )?))
                    }
                    Err(err) => {
                        if !matches!(
                            err.code,
                            "non_loopback_peer" | "transport_eof" | "authentication_timeout"
                        ) {
                            if let Ok(err_msg) = ControlMessage::new(
                                "control.error",
                                "request-auth",
                                None,
                                json!({"code": err.code}),
                            ) {
                                let _ = write_control_frame(&mut stream, &err_msg);
                            }
                        }
                        self.last_auth_error = Some(err);
                        drop(stream);
                        Ok(None)
                    }
                }
            }
            Err(err)
                if err.kind() == std::io::ErrorKind::WouldBlock
                    || err.kind() == std::io::ErrorKind::Interrupted =>
            {
                Ok(None)
            }
            Err(err) => Err(ProtocolError::new("transport_io_error", err.to_string())),
        }
    }

    /// Keep accepting loopback connections until one authenticates or `timeout` elapses.
    ///
    /// Failed probes (wrong secret, stalled connection, invalid frame, bad snapshot ID)
    /// receive a best-effort `control.error` and are closed immediately without consuming
    /// the one-use secret or killing the broker, mirroring `Canvas/control_protocol.py`.
    pub fn accept_authenticated(
        mut self,
        timeout: Duration,
    ) -> Result<ShellControlSession, ProtocolError> {
        if timeout.is_zero() || timeout > MAX_REQUEST_TIMEOUT {
            return Err(ProtocolError::new(
                "invalid_timeout",
                "accept timeout must be > 0 and <= 300s",
            ));
        }
        let deadline = Instant::now().checked_add(timeout).ok_or_else(|| {
            ProtocolError::new("invalid_timeout", "accept timeout overflowed Instant")
        })?;

        loop {
            let now = Instant::now();
            if now >= deadline {
                return Err(self.last_auth_error.take().unwrap_or_else(|| {
                    ProtocolError::new(
                        "connection_deadline_exceeded",
                        "timed out waiting for authenticated host child",
                    )
                }));
            }

            let remaining = deadline.saturating_duration_since(now);
            if let Some(session) = self.try_accept_once(remaining)? {
                return Ok(session);
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn try_authenticate(
        &self,
        stream: &mut TcpStream,
        peer: SocketAddr,
        handshake_timeout: Duration,
    ) -> Result<String, ProtocolError> {
        if !peer.ip().is_loopback() {
            return Err(ProtocolError::new(
                "non_loopback_peer",
                format!("refused non-loopback peer {peer}"),
            ));
        }
        stream
            .set_nonblocking(false)
            .map_err(|err| ProtocolError::new("transport_io_error", err.to_string()))?;
        let budget = handshake_timeout.max(Duration::from_millis(1));
        let handshake_deadline = Instant::now()
            .checked_add(budget)
            .ok_or_else(|| ProtocolError::new("invalid_timeout", "handshake timeout overflow"))?;
        stream
            .set_write_timeout(Some(budget))
            .map_err(|err| ProtocolError::new("transport_io_error", err.to_string()))?;

        let auth_msg =
            read_control_frame_with_deadline(stream, MAX_PRE_AUTH_FRAME_BYTES, handshake_deadline)?;
        if auth_msg.message_type != "auth.request" {
            return Err(ProtocolError::new(
                "authentication_required",
                format!("expected auth.request, got {}", auth_msg.message_type),
            ));
        }
        let auth: AuthRequestPayload = serde_json::from_value(auth_msg.payload)
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;

        validate_identifier(&auth.child_id, "invalid_child_id")?;
        if validate_secret(&auth.secret).is_err() {
            return Err(ProtocolError::new(
                "authentication_failed",
                "malformed secret",
            ));
        }
        validate_runtime_snapshot_id(&auth.runtime_snapshot_id)?;

        let secret_ok = constant_time_eq(auth.secret.as_bytes(), self.launch_env.secret.as_bytes());
        if auth.child_id != self.launch_env.child_id || !secret_ok {
            return Err(ProtocolError::new(
                "authentication_failed",
                "child_id or secret mismatch",
            ));
        }
        if let Some(expected_snap) = &self.expected_runtime_snapshot_id {
            if &auth.runtime_snapshot_id != expected_snap {
                return Err(ProtocolError::new(
                    "runtime_snapshot_mismatch",
                    "runtime_snapshot_id mismatch",
                ));
            }
        }

        let host_identity = HostIdentity {
            server_epoch: self.server_epoch.clone(),
            console_id: self.console_id.clone(),
        };
        host_identity.validate()?;
        let auth_reply = ControlMessage::new(
            "auth.response",
            auth_msg.request_id,
            None,
            serde_json::to_value(AuthResponsePayload {
                status: "accepted".to_string(),
                host_identity,
            })
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?,
        )?;
        write_control_frame(stream, &auth_reply)?;
        Ok(auth.runtime_snapshot_id)
    }
}

type PendingReplies = Arc<Mutex<HashMap<String, Sender<Result<ControlMessage, ProtocolError>>>>>;
type CancelledIds = Arc<Mutex<VecDeque<String>>>;

/// Live authenticated session between the Rust parent shell and Python host child.
pub struct ShellControlSession {
    runtime_snapshot_id: String,
    host_identity: HostIdentity,
    writer: Arc<Mutex<TcpStream>>,
    pending: PendingReplies,
    cancelled_ids: CancelledIds,
    coalesced_logs_changed: Arc<Mutex<Option<LogsChangedEvent>>>,
    coalesced_console_changed: Arc<Mutex<Option<ConsoleChangedEvent>>>,
    coalesced_home_changed: Arc<Mutex<Option<HomeChangedEvent>>>,
    coalesced_acp_changed: Arc<Mutex<Option<AcpChangedEvent>>>,
    coalesced_plugins_changed: Arc<Mutex<Option<PluginsChangedEvent>>>,
    coalesced_kanban_changed: Arc<Mutex<Option<KanbanChangedEvent>>>,
    coalesced_schedules_changed: Arc<Mutex<Option<SchedulesChangedEvent>>>,
    coalesced_workflows_changed: Arc<Mutex<Option<WorkflowsChangedEvent>>>,
    coalesced_calendar_changed: Arc<Mutex<Option<CalendarChangedEvent>>>,
    coalesced_watchlists_changed: Arc<Mutex<Option<WatchlistsChangedEvent>>>,
    coalesced_writing_changed: Arc<Mutex<Option<WritingChangedEvent>>>,
    latest_handoff_returned: Arc<Mutex<Option<ShellHandoffReturnedEvent>>>,
    closed: Arc<AtomicBool>,
    logs_notify_rx: Receiver<()>,
    console_notify_rx: Receiver<()>,
    home_notify_rx: Receiver<()>,
    acp_notify_rx: Receiver<()>,
    plugins_notify_rx: Receiver<()>,
    kanban_notify_rx: Receiver<()>,
    schedules_notify_rx: Receiver<()>,
    workflows_notify_rx: Receiver<()>,
    calendar_notify_rx: Receiver<()>,
    watchlists_notify_rx: Receiver<()>,
    writing_notify_rx: Receiver<()>,
    handoff_notify_rx: Receiver<()>,
    next_request_seq: AtomicU64,
}

impl Drop for ShellControlSession {
    fn drop(&mut self) {
        self.close();
    }
}

impl ShellControlSession {
    fn spawn(
        stream: TcpStream,
        runtime_snapshot_id: String,
        host_identity: HostIdentity,
    ) -> Result<Self, ProtocolError> {
        let mut reader_stream = stream
            .try_clone()
            .map_err(|err| ProtocolError::new("transport_io_error", err.to_string()))?;
        let writer = Arc::new(Mutex::new(stream));
        let pending: PendingReplies = Arc::new(Mutex::new(HashMap::new()));
        let cancelled_ids: CancelledIds = Arc::new(Mutex::new(VecDeque::new()));
        let coalesced_logs_changed: Arc<Mutex<Option<LogsChangedEvent>>> =
            Arc::new(Mutex::new(None));
        let coalesced_console_changed: Arc<Mutex<Option<ConsoleChangedEvent>>> =
            Arc::new(Mutex::new(None));
        let coalesced_home_changed: Arc<Mutex<Option<HomeChangedEvent>>> =
            Arc::new(Mutex::new(None));
        let coalesced_acp_changed: Arc<Mutex<Option<AcpChangedEvent>>> = Arc::new(Mutex::new(None));
        let coalesced_plugins_changed: Arc<Mutex<Option<PluginsChangedEvent>>> =
            Arc::new(Mutex::new(None));
        let coalesced_kanban_changed: Arc<Mutex<Option<KanbanChangedEvent>>> =
            Arc::new(Mutex::new(None));
        let coalesced_schedules_changed: Arc<Mutex<Option<SchedulesChangedEvent>>> =
            Arc::new(Mutex::new(None));
        let coalesced_workflows_changed: Arc<Mutex<Option<WorkflowsChangedEvent>>> =
            Arc::new(Mutex::new(None));
        let coalesced_calendar_changed: Arc<Mutex<Option<CalendarChangedEvent>>> =
            Arc::new(Mutex::new(None));
        let coalesced_watchlists_changed: Arc<Mutex<Option<WatchlistsChangedEvent>>> =
            Arc::new(Mutex::new(None));
        let coalesced_writing_changed: Arc<Mutex<Option<WritingChangedEvent>>> =
            Arc::new(Mutex::new(None));
        let latest_handoff_returned: Arc<Mutex<Option<ShellHandoffReturnedEvent>>> =
            Arc::new(Mutex::new(None));
        let closed = Arc::new(AtomicBool::new(false));
        let (logs_notify_tx, logs_notify_rx) = mpsc::channel::<()>();
        let (console_notify_tx, console_notify_rx) = mpsc::channel::<()>();
        let (home_notify_tx, home_notify_rx) = mpsc::channel::<()>();
        let (acp_notify_tx, acp_notify_rx) = mpsc::channel::<()>();
        let (plugins_notify_tx, plugins_notify_rx) = mpsc::channel::<()>();
        let (kanban_notify_tx, kanban_notify_rx) = mpsc::channel::<()>();
        let (schedules_notify_tx, schedules_notify_rx) = mpsc::channel::<()>();
        let (workflows_notify_tx, workflows_notify_rx) = mpsc::channel::<()>();
        let (calendar_notify_tx, calendar_notify_rx) = mpsc::channel::<()>();
        let (watchlists_notify_tx, watchlists_notify_rx) = mpsc::channel::<()>();
        let (writing_notify_tx, writing_notify_rx) = mpsc::channel::<()>();
        let (handoff_notify_tx, handoff_notify_rx) = mpsc::channel::<()>();

        let pending_bg = Arc::clone(&pending);
        let cancelled_bg = Arc::clone(&cancelled_ids);
        let coalesced_bg = Arc::clone(&coalesced_logs_changed);
        let coalesced_console_bg = Arc::clone(&coalesced_console_changed);
        let coalesced_home_bg = Arc::clone(&coalesced_home_changed);
        let coalesced_acp_bg = Arc::clone(&coalesced_acp_changed);
        let coalesced_plugins_bg = Arc::clone(&coalesced_plugins_changed);
        let coalesced_kanban_bg = Arc::clone(&coalesced_kanban_changed);
        let coalesced_schedules_bg = Arc::clone(&coalesced_schedules_changed);
        let coalesced_workflows_bg = Arc::clone(&coalesced_workflows_changed);
        let coalesced_calendar_bg = Arc::clone(&coalesced_calendar_changed);
        let coalesced_watchlists_bg = Arc::clone(&coalesced_watchlists_changed);
        let coalesced_writing_bg = Arc::clone(&coalesced_writing_changed);
        let handoff_bg = Arc::clone(&latest_handoff_returned);
        let closed_bg = Arc::clone(&closed);

        thread::spawn(move || {
            let close_err = loop {
                match read_control_frame(&mut reader_stream) {
                    Ok(msg) => {
                        if msg.message_type == "logs.changed" {
                            match LogsChangedEvent::from_control_message(&msg) {
                                Ok(evt) => {
                                    if let Ok(mut slot) = coalesced_bg.lock() {
                                        // Latest-wins coalescing: overflow is never a fault (ADR-385 Rule 4).
                                        *slot = Some(evt);
                                    }
                                    let _ = logs_notify_tx.send(());
                                }
                                Err(err) => break err,
                            }
                            continue;
                        }
                        if msg.message_type == "console.changed" {
                            match ConsoleChangedEvent::from_control_message(&msg) {
                                Ok(evt) => {
                                    if let Ok(mut slot) = coalesced_console_bg.lock() {
                                        // Latest-wins coalescing preserving `reset_required: Some(true)`
                                        // across bursts until the UI drains the slot (ADR-385 Rule 4/Q6).
                                        let merged = match slot.take() {
                                            Some(prev) => ConsoleChangedEvent {
                                                sequence: prev.sequence.max(evt.sequence),
                                                reset_required: if prev.reset_required == Some(true)
                                                    || evt.reset_required == Some(true)
                                                {
                                                    Some(true)
                                                } else {
                                                    evt.reset_required.or(prev.reset_required)
                                                },
                                            },
                                            None => evt,
                                        };
                                        *slot = Some(merged);
                                    }
                                    let _ = console_notify_tx.send(());
                                }
                                Err(err) => break err,
                            }
                            continue;
                        }
                        if msg.message_type == "home.changed" {
                            match HomeChangedEvent::from_control_message(&msg) {
                                Ok(evt) => {
                                    if let Ok(mut slot) = coalesced_home_bg.lock() {
                                        // Latest-wins coalescing preserving highest revision (ADR-385 Rule 4).
                                        let merged = match slot.take() {
                                            Some(prev) if prev.revision > evt.revision => prev,
                                            _ => evt,
                                        };
                                        *slot = Some(merged);
                                    }
                                    let _ = home_notify_tx.send(());
                                }
                                Err(err) => break err,
                            }
                            continue;
                        }
                        if msg.message_type == "acp.changed" {
                            match AcpChangedEvent::from_control_message(&msg) {
                                Ok(evt) => {
                                    if let Ok(mut slot) = coalesced_acp_bg.lock() {
                                        // Latest-wins coalescing preserving highest revision (ADR-385 Rule 4).
                                        let merged = match slot.take() {
                                            Some(prev) if prev.revision > evt.revision => prev,
                                            _ => evt,
                                        };
                                        *slot = Some(merged);
                                    }
                                    let _ = acp_notify_tx.send(());
                                }
                                Err(err) => break err,
                            }
                            continue;
                        }
                        if msg.message_type == "plugins.changed" {
                            match PluginsChangedEvent::from_control_message(&msg) {
                                Ok(evt) => {
                                    if let Ok(mut slot) = coalesced_plugins_bg.lock() {
                                        // Latest-wins coalescing preserving highest revision (ADR-385 Rule 4).
                                        let merged = match slot.take() {
                                            Some(prev) if prev.revision > evt.revision => prev,
                                            _ => evt,
                                        };
                                        *slot = Some(merged);
                                    }
                                    let _ = plugins_notify_tx.send(());
                                }
                                Err(err) => break err,
                            }
                            continue;
                        }
                        if msg.message_type == "kanban.changed" {
                            match KanbanChangedEvent::from_control_message(&msg) {
                                Ok(evt) => {
                                    if let Ok(mut slot) = coalesced_kanban_bg.lock() {
                                        // Latest-wins coalescing preserving highest revision (ADR-385 Rule 4).
                                        let merged = match slot.take() {
                                            Some(prev) if prev.revision > evt.revision => prev,
                                            _ => evt,
                                        };
                                        *slot = Some(merged);
                                    }
                                    let _ = kanban_notify_tx.send(());
                                }
                                Err(err) => break err,
                            }
                            continue;
                        }
                        if msg.message_type == "schedules.changed" {
                            match SchedulesChangedEvent::from_control_message(&msg) {
                                Ok(evt) => {
                                    if let Ok(mut slot) = coalesced_schedules_bg.lock() {
                                        // Latest-wins coalescing preserving highest revision (ADR-385 Rule 4).
                                        let merged = match slot.take() {
                                            Some(prev) if prev.revision > evt.revision => prev,
                                            _ => evt,
                                        };
                                        *slot = Some(merged);
                                    }
                                    let _ = schedules_notify_tx.send(());
                                }
                                Err(err) => break err,
                            }
                            continue;
                        }
                        if msg.message_type == "workflows.changed" {
                            match WorkflowsChangedEvent::from_control_message(&msg) {
                                Ok(evt) => {
                                    if let Ok(mut slot) = coalesced_workflows_bg.lock() {
                                        // Latest-wins coalescing preserving highest revision (ADR-385 Rule 4).
                                        let merged = match slot.take() {
                                            Some(prev) if prev.revision > evt.revision => prev,
                                            _ => evt,
                                        };
                                        *slot = Some(merged);
                                    }
                                    let _ = workflows_notify_tx.send(());
                                }
                                Err(err) => break err,
                            }
                            continue;
                        }
                        if msg.message_type == "calendar.changed" {
                            match CalendarChangedEvent::from_control_message(&msg) {
                                Ok(evt) => {
                                    if let Ok(mut slot) = coalesced_calendar_bg.lock() {
                                        // Latest-wins coalescing preserving highest revision (ADR-385 Rule 4).
                                        let merged = match slot.take() {
                                            Some(prev) if prev.revision > evt.revision => prev,
                                            _ => evt,
                                        };
                                        *slot = Some(merged);
                                    }
                                    let _ = calendar_notify_tx.send(());
                                }
                                Err(err) => break err,
                            }
                            continue;
                        }
                        if msg.message_type == "watchlists.changed" {
                            match WatchlistsChangedEvent::from_control_message(&msg) {
                                Ok(evt) => {
                                    if let Ok(mut slot) = coalesced_watchlists_bg.lock() {
                                        // Latest-wins coalescing preserving highest revision (ADR-385 Rule 4).
                                        let merged = match slot.take() {
                                            Some(prev) if prev.revision > evt.revision => prev,
                                            _ => evt,
                                        };
                                        *slot = Some(merged);
                                    }
                                    let _ = watchlists_notify_tx.send(());
                                }
                                Err(err) => break err,
                            }
                            continue;
                        }
                        if msg.message_type == "writing.changed" {
                            match WritingChangedEvent::from_control_message(&msg) {
                                Ok(evt) => {
                                    if let Ok(mut slot) = coalesced_writing_bg.lock() {
                                        // Latest-wins coalescing preserving highest revision (ADR-385 Rule 4).
                                        let merged = match slot.take() {
                                            Some(prev) if prev.revision > evt.revision => prev,
                                            _ => evt,
                                        };
                                        *slot = Some(merged);
                                    }
                                    let _ = writing_notify_tx.send(());
                                }
                                Err(err) => break err,
                            }
                            continue;
                        }
                        if msg.message_type == "shell.handoff.returned" {
                            match ShellHandoffReturnedEvent::from_control_message(&msg) {
                                Ok(evt) => {
                                    // Bounded latest-wins slot (prevents unbounded growth if a
                                    // host emits unsolicited/duplicate returns; handoff_id
                                    // correlation filters stale events at the caller).
                                    if let Ok(mut slot) = handoff_bg.lock() {
                                        *slot = Some(evt);
                                    }
                                    let _ = handoff_notify_tx.send(());
                                }
                                Err(err) => break err,
                            }
                            continue;
                        }
                        if matches!(
                            msg.message_type.as_str(),
                            "canvas.events"
                                | "relay.approval.raised"
                                | "relay.approval.cleared"
                                | "relay.run.status"
                        ) {
                            // Valid host child push events from other destinations must not
                            // tear down the shell control channel.
                            continue;
                        }
                        if msg.message_type == "control.error"
                            || msg.message_type.ends_with(".response")
                        {
                            // Lock `pending` then `cancelled_ids` in the same order as `send_request`
                            // timeout handling so a late reply to a timed-out request is ignored
                            // atomically instead of closing the session as out_of_order_reply.
                            let mut was_cancelled = false;
                            let delivered = if let Ok(mut map) = pending_bg.lock() {
                                if let Some(tx) = map.remove(&msg.request_id) {
                                    Some(tx)
                                } else {
                                    if let Ok(mut cancelled) = cancelled_bg.lock() {
                                        if let Some(pos) =
                                            cancelled.iter().position(|id| id == &msg.request_id)
                                        {
                                            cancelled.remove(pos);
                                            was_cancelled = true;
                                        }
                                    }
                                    None
                                }
                            } else {
                                None
                            };
                            if let Some(tx) = delivered {
                                let _ = tx.send(Ok(msg));
                            } else if was_cancelled {
                                continue;
                            } else {
                                let was_cancelled =
                                    cancelled_bg.lock().ok().is_some_and(|mut q| {
                                        if let Some(pos) =
                                            q.iter().position(|id| id == &msg.request_id)
                                        {
                                            q.remove(pos);
                                            true
                                        } else {
                                            false
                                        }
                                    });
                                if was_cancelled {
                                    continue;
                                }
                                break ProtocolError::new(
                                    "out_of_order_reply",
                                    format!("unknown request_id {}", msg.request_id),
                                );
                            }
                        } else {
                            break ProtocolError::new("unexpected_child_message", msg.message_type);
                        }
                    }
                    Err(err) => break err,
                }
            };

            let _ = reader_stream.shutdown(Shutdown::Both);
            closed_bg.store(true, Ordering::Release);
            if let Ok(mut map) = pending_bg.lock() {
                for (_id, tx) in map.drain() {
                    let _ = tx.send(Err(close_err.clone()));
                }
            }
            let _ = logs_notify_tx.send(());
            let _ = console_notify_tx.send(());
            let _ = home_notify_tx.send(());
            let _ = acp_notify_tx.send(());
            let _ = plugins_notify_tx.send(());
            let _ = kanban_notify_tx.send(());
            let _ = schedules_notify_tx.send(());
            let _ = workflows_notify_tx.send(());
            let _ = calendar_notify_tx.send(());
            let _ = watchlists_notify_tx.send(());
            let _ = writing_notify_tx.send(());
            let _ = handoff_notify_tx.send(());
        });

        Ok(Self {
            runtime_snapshot_id,
            host_identity,
            writer,
            pending,
            cancelled_ids,
            coalesced_logs_changed,
            coalesced_console_changed,
            coalesced_home_changed,
            coalesced_acp_changed,
            coalesced_plugins_changed,
            coalesced_kanban_changed,
            coalesced_schedules_changed,
            coalesced_workflows_changed,
            coalesced_calendar_changed,
            coalesced_watchlists_changed,
            coalesced_writing_changed,
            latest_handoff_returned,
            closed,
            logs_notify_rx,
            console_notify_rx,
            home_notify_rx,
            acp_notify_rx,
            plugins_notify_rx,
            kanban_notify_rx,
            schedules_notify_rx,
            workflows_notify_rx,
            calendar_notify_rx,
            watchlists_notify_rx,
            writing_notify_rx,
            handoff_notify_rx,
            next_request_seq: AtomicU64::new(1),
        })
    }

    /// Return the broker-minted `HostIdentity` sent in `auth.response`.
    pub fn host_identity(&self) -> &HostIdentity {
        &self.host_identity
    }

    /// Close the control socket immediately, delivering TCP FIN to the host and
    /// waking the background reader thread.
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        if let Ok(writer) = self.writer.lock() {
            let _ = writer.shutdown(Shutdown::Both);
        }
    }

    pub fn runtime_snapshot_id(&self) -> &str {
        &self.runtime_snapshot_id
    }

    /// Return `true` once the reader thread observes EOF or a fatal protocol error.
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Take the latest coalesced `logs.changed` event, if any arrived since last check.
    pub fn take_logs_changed(&self) -> Option<LogsChangedEvent> {
        while self.logs_notify_rx.try_recv().is_ok() {}
        self.coalesced_logs_changed
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    /// Wait up to `timeout` for a coalesced `logs.changed` event.
    pub fn wait_logs_changed(&self, timeout: Duration) -> Option<LogsChangedEvent> {
        if let Some(evt) = self.take_logs_changed() {
            return Some(evt);
        }
        let deadline = Instant::now().checked_add(timeout)?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || self.is_closed() {
                return self.take_logs_changed();
            }
            if self.logs_notify_rx.recv_timeout(remaining).is_err() {
                return self.take_logs_changed();
            }
            if let Some(evt) = self.take_logs_changed() {
                return Some(evt);
            }
        }
    }

    /// Take the latest coalesced `console.changed` event, if any arrived since last check.
    pub fn take_console_changed(&self) -> Option<ConsoleChangedEvent> {
        while self.console_notify_rx.try_recv().is_ok() {}
        self.coalesced_console_changed
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    /// Wait up to `timeout` for a coalesced `console.changed` event.
    pub fn wait_console_changed(&self, timeout: Duration) -> Option<ConsoleChangedEvent> {
        if let Some(evt) = self.take_console_changed() {
            return Some(evt);
        }
        let deadline = Instant::now().checked_add(timeout)?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || self.is_closed() {
                return self.take_console_changed();
            }
            if self.console_notify_rx.recv_timeout(remaining).is_err() {
                return self.take_console_changed();
            }
            if let Some(evt) = self.take_console_changed() {
                return Some(evt);
            }
        }
    }

    /// Send one `console.snapshot.request` and return the validated `ConsoleSnapshot`.
    pub fn request_console_snapshot(
        &self,
        request: &ConsoleSnapshotRequest,
        timeout: Duration,
    ) -> Result<ConsoleSnapshot, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("console-snap");
        let msg = request.to_control_message(req_id, deadline_ms)?;
        let reply = self.send_request(msg, timeout)?;
        ConsoleSnapshot::from_control_message(&reply)
    }

    /// Send one `console.reply_tail.request` (ADR-385 Q6) and return the validated `ConsoleReplyTail`.
    pub fn request_console_reply_tail(
        &self,
        request: &ConsoleReplyTailRequest,
        timeout: Duration,
    ) -> Result<ConsoleReplyTail, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("console-tail");
        let msg = request.to_control_message(req_id, deadline_ms)?;
        let reply = self.send_request(msg, timeout)?;
        ConsoleReplyTail::from_control_message(&reply)
    }

    /// Send one `console.events.request` and return the validated `ConsoleEventBatch`.
    pub fn request_console_events(
        &self,
        request: &ConsoleEventsRequest,
        timeout: Duration,
    ) -> Result<ConsoleEventBatch, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("console-ev");
        let msg = request.to_control_message(req_id, deadline_ms)?;
        let reply = self.send_request(msg, timeout)?;
        ConsoleEventBatch::from_control_message(&reply)
    }

    /// Issue a one-use host-authenticated command ticket (`console.ticket.request`).
    pub fn request_console_ticket(
        &self,
        request: &ConsoleTicketRequest,
        timeout: Duration,
    ) -> Result<ConsoleTicket, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("console-tkt");
        let msg = request.to_control_message(req_id, deadline_ms)?;
        let reply = self.send_request(msg, timeout)?;
        ConsoleTicket::from_control_message(&reply)
    }

    /// Submit a ticketed Console command (`console.command.request`) and return its receipt.
    pub fn send_console_command(
        &self,
        request: &ConsoleCommandRequest,
        timeout: Duration,
    ) -> Result<ConsoleReceipt, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("console-cmd");
        let msg = request.to_control_message(req_id, deadline_ms)?;
        let reply = self.send_request(msg, timeout)?;
        if reply.message_type != "console.command.response" {
            return Err(ProtocolError::new(
                "out_of_order_reply",
                format!(
                    "expected console.command.response, got {}",
                    reply.message_type
                ),
            ));
        }
        ConsoleReceipt::from_control_message(&reply)?.ok_or_else(|| {
            ProtocolError::new(
                "invalid_payload_field",
                "console.command.response receipt was null",
            )
        })
    }

    /// Query a durable command receipt by `command_id` (`console.receipt.request`).
    pub fn request_console_receipt(
        &self,
        command_id: impl Into<String>,
        timeout: Duration,
    ) -> Result<Option<ConsoleReceipt>, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("console-rcpt");
        let req = ConsoleReceiptRequest {
            command_id: command_id.into(),
        };
        let msg = req.to_control_message(req_id, deadline_ms)?;
        let reply = self.send_request(msg, timeout)?;
        if reply.message_type != "console.receipt.response" {
            return Err(ProtocolError::new(
                "out_of_order_reply",
                format!(
                    "expected console.receipt.response, got {}",
                    reply.message_type
                ),
            ));
        }
        ConsoleReceipt::from_control_message(&reply)
    }

    /// Send one `logs.snapshot.request` and return the validated `LogsSnapshotResponse`.
    pub fn request_logs_snapshot(
        &self,
        reseed: bool,
        timeout: Duration,
    ) -> Result<LogsSnapshotResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req = LogsSnapshotRequest {
            reseed: if reseed { Some(true) } else { None },
        };
        let req_id = self.next_request_id("logs-snap");
        let msg = req.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        LogsSnapshotResponse::from_control_message(&reply)
    }

    /// Send one `logs.command.request` and return the validated `LogsCommandResponse`.
    pub fn send_logs_command(
        &self,
        command: &LogsCommandRequest,
        timeout: Duration,
    ) -> Result<LogsCommandResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("logs-cmd");
        let msg = command.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        LogsCommandResponse::from_control_message(&reply)
    }

    /// Take the latest coalesced `home.changed` event, if any arrived since last check.
    pub fn take_home_changed(&self) -> Option<HomeChangedEvent> {
        while self.home_notify_rx.try_recv().is_ok() {}
        self.coalesced_home_changed
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    /// Wait up to `timeout` for a coalesced `home.changed` event.
    pub fn wait_home_changed(&self, timeout: Duration) -> Option<HomeChangedEvent> {
        if let Some(evt) = self.take_home_changed() {
            return Some(evt);
        }
        let deadline = Instant::now().checked_add(timeout)?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || self.is_closed() {
                return self.take_home_changed();
            }
            if self.home_notify_rx.recv_timeout(remaining).is_err() {
                return self.take_home_changed();
            }
            if let Some(evt) = self.take_home_changed() {
                return Some(evt);
            }
        }
    }

    /// Send one `home.snapshot.request` and return the validated `HomeSnapshotResponse`.
    pub fn request_home_snapshot(
        &self,
        refresh: bool,
        timeout: Duration,
    ) -> Result<HomeSnapshotResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req = HomeSnapshotRequest {
            refresh: if refresh { Some(true) } else { None },
        };
        let req_id = self.next_request_id("home-snap");
        let msg = req.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        HomeSnapshotResponse::from_control_message(&reply)
    }

    /// Send one `home.command.request` and return the validated `HomeCommandResponse`.
    pub fn send_home_command(
        &self,
        command: &HomeCommandRequest,
        timeout: Duration,
    ) -> Result<HomeCommandResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("home-cmd");
        let msg = command.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        HomeCommandResponse::from_control_message(&reply)
    }

    /// Take the latest coalesced `acp.changed` event, if any arrived since last check.
    pub fn take_acp_changed(&self) -> Option<AcpChangedEvent> {
        while self.acp_notify_rx.try_recv().is_ok() {}
        self.coalesced_acp_changed
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    /// Wait up to `timeout` for a coalesced `acp.changed` event.
    pub fn wait_acp_changed(&self, timeout: Duration) -> Option<AcpChangedEvent> {
        if let Some(evt) = self.take_acp_changed() {
            return Some(evt);
        }
        let deadline = Instant::now().checked_add(timeout)?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || self.is_closed() {
                return self.take_acp_changed();
            }
            if self.acp_notify_rx.recv_timeout(remaining).is_err() {
                return self.take_acp_changed();
            }
            if let Some(evt) = self.take_acp_changed() {
                return Some(evt);
            }
        }
    }

    /// Send one `acp.snapshot.request` and return the validated `AcpSnapshotResponse`.
    pub fn request_acp_snapshot(
        &self,
        refresh: bool,
        timeout: Duration,
    ) -> Result<AcpSnapshotResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req = AcpSnapshotRequest {
            refresh: if refresh { Some(true) } else { None },
        };
        let req_id = self.next_request_id("acp-snap");
        let msg = req.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        AcpSnapshotResponse::from_control_message(&reply)
    }

    /// Send one `acp.command.request` and return the validated `AcpCommandResponse`.
    pub fn send_acp_command(
        &self,
        command: &AcpCommandRequest,
        timeout: Duration,
    ) -> Result<AcpCommandResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("acp-cmd");
        let msg = command.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        AcpCommandResponse::from_control_message(&reply)
    }

    /// Take the latest coalesced `plugins.changed` event, if any arrived since last check.
    pub fn take_plugins_changed(&self) -> Option<PluginsChangedEvent> {
        while self.plugins_notify_rx.try_recv().is_ok() {}
        self.coalesced_plugins_changed
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    /// Wait up to `timeout` for a coalesced `plugins.changed` event.
    pub fn wait_plugins_changed(&self, timeout: Duration) -> Option<PluginsChangedEvent> {
        if let Some(evt) = self.take_plugins_changed() {
            return Some(evt);
        }
        let deadline = Instant::now().checked_add(timeout)?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || self.is_closed() {
                return self.take_plugins_changed();
            }
            if self.plugins_notify_rx.recv_timeout(remaining).is_err() {
                return self.take_plugins_changed();
            }
            if let Some(evt) = self.take_plugins_changed() {
                return Some(evt);
            }
        }
    }

    /// Send one `plugins.snapshot.request` and return the validated `PluginsSnapshotResponse`.
    pub fn request_plugins_snapshot(
        &self,
        refresh: bool,
        timeout: Duration,
    ) -> Result<PluginsSnapshotResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req = PluginsSnapshotRequest {
            refresh: if refresh { Some(true) } else { None },
        };
        let req_id = self.next_request_id("plugins-snap");
        let msg = req.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        PluginsSnapshotResponse::from_control_message(&reply)
    }

    /// Send one `plugins.command.request` and return the validated `PluginsCommandResponse`.
    pub fn send_plugins_command(
        &self,
        command: &PluginsCommandRequest,
        timeout: Duration,
    ) -> Result<PluginsCommandResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("plugins-cmd");
        let msg = command.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        PluginsCommandResponse::from_control_message(&reply)
    }

    /// Take the latest coalesced `kanban.changed` event, if any arrived since last check.
    pub fn take_kanban_changed(&self) -> Option<KanbanChangedEvent> {
        while self.kanban_notify_rx.try_recv().is_ok() {}
        self.coalesced_kanban_changed
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    /// Wait up to `timeout` for a coalesced `kanban.changed` event.
    pub fn wait_kanban_changed(&self, timeout: Duration) -> Option<KanbanChangedEvent> {
        if let Some(evt) = self.take_kanban_changed() {
            return Some(evt);
        }
        let deadline = Instant::now().checked_add(timeout)?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || self.is_closed() {
                return self.take_kanban_changed();
            }
            if self.kanban_notify_rx.recv_timeout(remaining).is_err() {
                return self.take_kanban_changed();
            }
            if let Some(evt) = self.take_kanban_changed() {
                return Some(evt);
            }
        }
    }

    /// Send one `kanban.snapshot.request` and return the validated `KanbanSnapshotResponse`.
    pub fn request_kanban_snapshot(
        &self,
        refresh: bool,
        timeout: Duration,
    ) -> Result<KanbanSnapshotResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req = KanbanSnapshotRequest {
            refresh: if refresh { Some(true) } else { None },
        };
        let req_id = self.next_request_id("kanban-snap");
        let msg = req.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        KanbanSnapshotResponse::from_control_message(&reply)
    }

    /// Send one `kanban.command.request` and return the validated `KanbanCommandResponse`.
    pub fn send_kanban_command(
        &self,
        command: &KanbanCommandRequest,
        timeout: Duration,
    ) -> Result<KanbanCommandResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("kanban-cmd");
        let msg = command.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        KanbanCommandResponse::from_control_message(&reply)
    }

    /// Take the latest coalesced `schedules.changed` event, if any arrived since last check.
    pub fn take_schedules_changed(&self) -> Option<SchedulesChangedEvent> {
        while self.schedules_notify_rx.try_recv().is_ok() {}
        self.coalesced_schedules_changed
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    /// Wait up to `timeout` for a coalesced `schedules.changed` event.
    pub fn wait_schedules_changed(&self, timeout: Duration) -> Option<SchedulesChangedEvent> {
        if let Some(evt) = self.take_schedules_changed() {
            return Some(evt);
        }
        let deadline = Instant::now().checked_add(timeout)?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || self.is_closed() {
                return self.take_schedules_changed();
            }
            if self.schedules_notify_rx.recv_timeout(remaining).is_err() {
                return self.take_schedules_changed();
            }
            if let Some(evt) = self.take_schedules_changed() {
                return Some(evt);
            }
        }
    }

    /// Send one `schedules.snapshot.request` and return the validated `SchedulesSnapshotResponse`.
    pub fn request_schedules_snapshot(
        &self,
        refresh: bool,
        timeout: Duration,
    ) -> Result<SchedulesSnapshotResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req = SchedulesSnapshotRequest {
            refresh: if refresh { Some(true) } else { None },
        };
        let req_id = self.next_request_id("schedules-snap");
        let msg = req.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        SchedulesSnapshotResponse::from_control_message(&reply)
    }

    /// Send one `schedules.command.request` and return the validated `SchedulesCommandResponse`.
    pub fn send_schedules_command(
        &self,
        command: &SchedulesCommandRequest,
        timeout: Duration,
    ) -> Result<SchedulesCommandResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("schedules-cmd");
        let msg = command.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        SchedulesCommandResponse::from_control_message(&reply)
    }

    /// Take the latest coalesced `workflows.changed` event, if any arrived since last check.
    pub fn take_workflows_changed(&self) -> Option<WorkflowsChangedEvent> {
        while self.workflows_notify_rx.try_recv().is_ok() {}
        self.coalesced_workflows_changed
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    /// Wait up to `timeout` for a coalesced `workflows.changed` event.
    pub fn wait_workflows_changed(&self, timeout: Duration) -> Option<WorkflowsChangedEvent> {
        if let Some(evt) = self.take_workflows_changed() {
            return Some(evt);
        }
        let deadline = Instant::now().checked_add(timeout)?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || self.is_closed() {
                return self.take_workflows_changed();
            }
            if self.workflows_notify_rx.recv_timeout(remaining).is_err() {
                return self.take_workflows_changed();
            }
            if let Some(evt) = self.take_workflows_changed() {
                return Some(evt);
            }
        }
    }

    /// Send one `workflows.snapshot.request` and return the validated `WorkflowsSnapshotResponse`.
    pub fn request_workflows_snapshot(
        &self,
        refresh: bool,
        timeout: Duration,
    ) -> Result<WorkflowsSnapshotResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req = WorkflowsSnapshotRequest {
            refresh: if refresh { Some(true) } else { None },
        };
        let req_id = self.next_request_id("workflows-snap");
        let msg = req.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        WorkflowsSnapshotResponse::from_control_message(&reply)
    }

    /// Send one `workflows.command.request` and return the validated `WorkflowsCommandResponse`.
    pub fn send_workflows_command(
        &self,
        command: &WorkflowsCommandRequest,
        timeout: Duration,
    ) -> Result<WorkflowsCommandResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("workflows-cmd");
        let msg = command.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        WorkflowsCommandResponse::from_control_message(&reply)
    }

    /// Take the latest coalesced `calendar.changed` event, if any arrived since last check.
    pub fn take_calendar_changed(&self) -> Option<CalendarChangedEvent> {
        while self.calendar_notify_rx.try_recv().is_ok() {}
        self.coalesced_calendar_changed
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    /// Wait up to `timeout` for a coalesced `calendar.changed` event.
    pub fn wait_calendar_changed(&self, timeout: Duration) -> Option<CalendarChangedEvent> {
        if let Some(evt) = self.take_calendar_changed() {
            return Some(evt);
        }
        let deadline = Instant::now().checked_add(timeout)?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || self.is_closed() {
                return self.take_calendar_changed();
            }
            if self.calendar_notify_rx.recv_timeout(remaining).is_err() {
                return self.take_calendar_changed();
            }
            if let Some(evt) = self.take_calendar_changed() {
                return Some(evt);
            }
        }
    }

    /// Send one `calendar.snapshot.request` and return the validated `CalendarSnapshotResponse`.
    pub fn request_calendar_snapshot(
        &self,
        refresh: bool,
        timeout: Duration,
    ) -> Result<CalendarSnapshotResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req = CalendarSnapshotRequest {
            refresh: if refresh { Some(true) } else { None },
        };
        let req_id = self.next_request_id("calendar-snap");
        let msg = req.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        CalendarSnapshotResponse::from_control_message(&reply)
    }

    /// Send one `calendar.command.request` and return the validated `CalendarCommandResponse`.
    pub fn send_calendar_command(
        &self,
        command: &CalendarCommandRequest,
        timeout: Duration,
    ) -> Result<CalendarCommandResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("calendar-cmd");
        let msg = command.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        CalendarCommandResponse::from_control_message(&reply)
    }

    /// Take the latest coalesced `watchlists.changed` event, if any arrived since last check.
    pub fn take_watchlists_changed(&self) -> Option<WatchlistsChangedEvent> {
        while self.watchlists_notify_rx.try_recv().is_ok() {}
        self.coalesced_watchlists_changed
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    /// Wait up to `timeout` for a coalesced `watchlists.changed` event.
    pub fn wait_watchlists_changed(&self, timeout: Duration) -> Option<WatchlistsChangedEvent> {
        if let Some(evt) = self.take_watchlists_changed() {
            return Some(evt);
        }
        let deadline = Instant::now().checked_add(timeout)?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || self.is_closed() {
                return self.take_watchlists_changed();
            }
            if self.watchlists_notify_rx.recv_timeout(remaining).is_err() {
                return self.take_watchlists_changed();
            }
            if let Some(evt) = self.take_watchlists_changed() {
                return Some(evt);
            }
        }
    }

    /// Send one `watchlists.snapshot.request` and return the validated `WatchlistsSnapshotResponse`.
    pub fn request_watchlists_snapshot(
        &self,
        refresh: bool,
        timeout: Duration,
    ) -> Result<WatchlistsSnapshotResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req = WatchlistsSnapshotRequest {
            refresh: if refresh { Some(true) } else { None },
        };
        let req_id = self.next_request_id("watchlists-snap");
        let msg = req.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        WatchlistsSnapshotResponse::from_control_message(&reply)
    }

    /// Send one `watchlists.command.request` and return the validated `WatchlistsCommandResponse`.
    pub fn send_watchlists_command(
        &self,
        command: &WatchlistsCommandRequest,
        timeout: Duration,
    ) -> Result<WatchlistsCommandResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("watchlists-cmd");
        let msg = command.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        WatchlistsCommandResponse::from_control_message(&reply)
    }

    /// Take the latest coalesced `writing.changed` event, if any arrived since last check.
    pub fn take_writing_changed(&self) -> Option<WritingChangedEvent> {
        while self.writing_notify_rx.try_recv().is_ok() {}
        self.coalesced_writing_changed
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    /// Wait up to `timeout` for a coalesced `writing.changed` event.
    pub fn wait_writing_changed(&self, timeout: Duration) -> Option<WritingChangedEvent> {
        if let Some(evt) = self.take_writing_changed() {
            return Some(evt);
        }
        let deadline = Instant::now().checked_add(timeout)?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || self.is_closed() {
                return self.take_writing_changed();
            }
            if self.writing_notify_rx.recv_timeout(remaining).is_err() {
                return self.take_writing_changed();
            }
            if let Some(evt) = self.take_writing_changed() {
                return Some(evt);
            }
        }
    }

    /// Send one `writing.snapshot.request` and return the validated `WritingSnapshotResponse`.
    pub fn request_writing_snapshot(
        &self,
        refresh: bool,
        timeout: Duration,
    ) -> Result<WritingSnapshotResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req = WritingSnapshotRequest {
            refresh: if refresh { Some(true) } else { None },
        };
        let req_id = self.next_request_id("writing-snap");
        let msg = req.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        WritingSnapshotResponse::from_control_message(&reply)
    }

    /// Send one `writing.command.request` and return the validated `WritingCommandResponse`.
    pub fn send_writing_command(
        &self,
        command: &WritingCommandRequest,
        timeout: Duration,
    ) -> Result<WritingCommandResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("writing-cmd");
        let msg = command.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        WritingCommandResponse::from_control_message(&reply)
    }

    /// Drain any queued `shell.handoff.returned` event without blocking.
    pub fn take_shell_handoff_returned(&self) -> Option<ShellHandoffReturnedEvent> {
        while self.handoff_notify_rx.try_recv().is_ok() {}
        self.latest_handoff_returned
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }

    /// Wait up to `timeout` for a `shell.handoff.returned` event from the Textual host.
    pub fn wait_shell_handoff_returned(
        &self,
        timeout: Duration,
    ) -> Option<ShellHandoffReturnedEvent> {
        if let Some(evt) = self.take_shell_handoff_returned() {
            return Some(evt);
        }
        let deadline = Instant::now().checked_add(timeout)?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || self.is_closed() {
                return self.take_shell_handoff_returned();
            }
            if self.handoff_notify_rx.recv_timeout(remaining).is_err() {
                return self.take_shell_handoff_returned();
            }
            if let Some(evt) = self.take_shell_handoff_returned() {
                return Some(evt);
            }
        }
    }

    /// Send one `shell.handoff.request` (ADR-385 Rule 3) asking the Python host
    /// to take the terminal and display an unmigrated destination.
    pub fn request_shell_handoff(
        &self,
        request: &ShellHandoffRequest,
        timeout: Duration,
    ) -> Result<ShellHandoffResponse, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("handoff");
        let msg = request.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        let parsed = ShellHandoffResponse::from_control_message(&reply)?;
        if parsed.handoff_id != request.handoff_id {
            return Err(ProtocolError::new(
                "out_of_order_reply",
                format!(
                    "handoff_id mismatch: expected '{}', got '{}'",
                    request.handoff_id, parsed.handoff_id
                ),
            ));
        }
        Ok(parsed)
    }

    /// Send one `health.request` and return the validated `HealthResponsePayload`.
    pub fn send_health_check_detail(
        &self,
        timeout: Duration,
    ) -> Result<HealthResponsePayload, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("health");
        let msg = ControlMessage::new("health.request", req_id, Some(deadline_ms), json!({}))?;
        let reply = self.send_request(msg, timeout)?;
        HealthResponsePayload::from_control_message(&reply)
    }

    /// Send one `health.request` and verify the host returns `health.response` with `status == "ok"`.
    pub fn send_health_check(&self, timeout: Duration) -> Result<(), ProtocolError> {
        let _ = self.send_health_check_detail(timeout)?;
        Ok(())
    }

    /// Send one `shutdown.request` and verify the host acknowledges `shutdown.response`.
    pub fn send_shutdown(&self, timeout: Duration) -> Result<String, ProtocolError> {
        let deadline_ms = checked_request_deadline_ms(timeout)?;
        let req_id = self.next_request_id("shutdown");
        let msg = ControlMessage::new("shutdown.request", req_id, Some(deadline_ms), json!({}))?;
        let reply = self.send_request(msg, timeout)?;
        if reply.message_type != "shutdown.response" {
            return Err(ProtocolError::new(
                "out_of_order_reply",
                format!("expected shutdown.response, got {}", reply.message_type),
            ));
        }
        let payload: ShutdownResponsePayload = serde_json::from_value(reply.payload)
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        if payload.status.is_empty() {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "empty shutdown status",
            ));
        }
        Ok(payload.status)
    }

    fn next_request_id(&self, prefix: &str) -> String {
        let seq = self.next_request_seq.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}-{seq}")
    }

    fn send_cancel(&self, cancelled_request_id: &str) {
        let cancel_id = self.next_request_id("cancel");
        if let Ok(msg) = ControlMessage::new(
            "control.cancel",
            cancel_id,
            None,
            json!({"request_id": cancelled_request_id}),
        ) {
            if let Ok(mut writer) = self.writer.lock() {
                let _ = write_control_frame(&mut *writer, &msg);
            }
        }
    }

    fn send_request(
        &self,
        message: ControlMessage,
        timeout: Duration,
    ) -> Result<ControlMessage, ProtocolError> {
        if self.is_closed() {
            return Err(ProtocolError::new(
                "transport_closed",
                "host control channel is closed",
            ));
        }

        let req_id = message.request_id.clone();
        let (tx, rx) = mpsc::channel();
        {
            let mut map = self
                .pending
                .lock()
                .map_err(|_| ProtocolError::new("transport_lock_poisoned", "pending lock"))?;
            if self.is_closed() {
                return Err(ProtocolError::new(
                    "transport_closed",
                    "host control channel is closed",
                ));
            }
            map.insert(req_id.clone(), tx);
        }

        let write_result = {
            let mut writer = self
                .writer
                .lock()
                .map_err(|_| ProtocolError::new("transport_lock_poisoned", "writer lock"))?;
            write_control_frame(&mut *writer, &message)
        };
        if let Err(err) = write_result {
            if let Ok(mut map) = self.pending.lock() {
                map.remove(&req_id);
            }
            return Err(err);
        }

        let reply = match rx.recv_timeout(timeout) {
            Ok(Ok(msg)) => msg,
            Ok(Err(err)) => return Err(err),
            Err(_) => {
                if let Ok(mut map) = self.pending.lock() {
                    if map.remove(&req_id).is_some() {
                        if let Ok(mut cancelled) = self.cancelled_ids.lock() {
                            if cancelled.len() >= MAX_CANCELLED_IDS {
                                cancelled.pop_front();
                            }
                            cancelled.push_back(req_id.clone());
                        }
                    }
                }
                self.send_cancel(&req_id);
                return Err(ProtocolError::new(
                    "request_timeout",
                    format!("timed out waiting for reply to {req_id}"),
                ));
            }
        };

        if reply.message_type == "control.error" {
            let err_payload = ControlErrorPayload::from_value(&reply.payload)?;
            return Err(ProtocolError::new("host_control_error", err_payload.code));
        }
        Ok(reply)
    }
}

fn checked_request_deadline_ms(timeout: Duration) -> Result<i64, ProtocolError> {
    if timeout.is_zero() || timeout > MAX_REQUEST_TIMEOUT {
        return Err(ProtocolError::new(
            "invalid_timeout",
            "request timeout must be > 0 and <= 300s",
        ));
    }
    let delta_ms = i64::try_from(timeout.as_millis())
        .map_err(|_| ProtocolError::new("invalid_timeout", "timeout ms overflow"))?;
    now_epoch_ms()
        .checked_add(delta_ms)
        .ok_or_else(|| ProtocolError::new("invalid_timeout", "deadline_ms overflow"))
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(1_700_000_000_000)
}

fn constant_time_eq(supplied: &[u8], expected: &[u8]) -> bool {
    let mut diff: u8 = if supplied.len() == expected.len() {
        0
    } else {
        1
    };
    for (idx, &exp) in expected.iter().enumerate() {
        let sup = supplied.get(idx).copied().unwrap_or(0);
        diff |= std::hint::black_box(sup ^ exp);
    }
    std::hint::black_box(diff) == 0
}
