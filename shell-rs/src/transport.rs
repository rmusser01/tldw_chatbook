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

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::json;

use crate::protocol::{
    read_control_frame, validate_identifier, validate_runtime_snapshot_id, validate_secret,
    write_control_frame, AuthRequestPayload, AuthResponsePayload, ControlErrorPayload,
    ControlMessage, HostIdentity, LogsChangedEvent, LogsCommandRequest, LogsCommandResponse,
    LogsSnapshotRequest, LogsSnapshotResponse, ProtocolError, CONTROL_PROTOCOL_VERSION,
};

pub const ENV_HOST: &str = "CHATBOOK_CANVAS_CONTROL_HOST";
pub const ENV_PORT: &str = "CHATBOOK_CANVAS_CONTROL_PORT";
pub const ENV_CHILD_ID: &str = "CHATBOOK_CANVAS_CONTROL_CHILD_ID";
pub const ENV_SECRET: &str = "CHATBOOK_CANVAS_CONTROL_SECRET";
pub const ENV_VERSION: &str = "CHATBOOK_CANVAS_CONTROL_VERSION";

const PER_CONNECTION_AUTH_TIMEOUT: Duration = Duration::from_secs(2);

/// Launch environment variables passed to the spawned Python host child.
///
/// Redacts `secret` in `Debug` output to match `Canvas/control_protocol.py`.
#[derive(Clone)]
pub struct ChildLaunchEnv {
    pub host: String,
    pub port: u16,
    pub child_id: String,
    pub secret: String,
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
        map.insert(ENV_SECRET.to_string(), self.secret.clone());
        map.insert(ENV_VERSION.to_string(), self.version.to_string());
        map
    }
}

/// Parent-side loopback broker waiting for one authenticated host connection.
pub struct ShellControlBroker {
    listener: TcpListener,
    launch_env: ChildLaunchEnv,
    expected_runtime_snapshot_id: Option<String>,
}

impl Drop for ShellControlBroker {
    fn drop(&mut self) {
        self.launch_env.secret.clear();
    }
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
        let port = listener
            .local_addr()
            .map_err(|err| ProtocolError::new("transport_bind_failed", err.to_string()))?
            .port();
        Ok(Self {
            listener,
            launch_env: ChildLaunchEnv {
                host: "127.0.0.1".to_string(),
                port,
                child_id,
                secret,
                version: CONTROL_PROTOCOL_VERSION,
            },
            expected_runtime_snapshot_id,
        })
    }

    pub fn launch_env(&self) -> &ChildLaunchEnv {
        &self.launch_env
    }

    /// Keep accepting loopback connections until one authenticates or `timeout` elapses.
    ///
    /// Failed probes (wrong secret, stalled connection, invalid frame, bad snapshot ID)
    /// are closed immediately without consuming the one-use secret or killing the broker,
    /// mirroring `Canvas/control_protocol.py`.
    pub fn accept_authenticated(
        mut self,
        timeout: Duration,
    ) -> Result<ShellControlSession, ProtocolError> {
        self.listener
            .set_nonblocking(true)
            .map_err(|err| ProtocolError::new("transport_io_error", err.to_string()))?;
        let deadline = Instant::now() + timeout;
        let mut last_auth_error: Option<ProtocolError> = None;

        loop {
            let now = Instant::now();
            if now >= deadline {
                return Err(last_auth_error.unwrap_or_else(|| {
                    ProtocolError::new(
                        "connection_deadline_exceeded",
                        "timed out waiting for authenticated host child",
                    )
                }));
            }

            match self.listener.accept() {
                Ok((mut stream, peer)) => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    let handshake_budget = remaining.min(PER_CONNECTION_AUTH_TIMEOUT);
                    match self.try_authenticate(&mut stream, peer, handshake_budget) {
                        Ok(runtime_snapshot_id) => {
                            // Wipe the one-use secret immediately upon acceptance.
                            self.launch_env.secret.clear();
                            stream.set_read_timeout(None).map_err(|err| {
                                ProtocolError::new("transport_io_error", err.to_string())
                            })?;
                            return ShellControlSession::spawn(stream, runtime_snapshot_id);
                        }
                        Err(err) => {
                            last_auth_error = Some(err);
                            drop(stream);
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(err) => {
                    return Err(ProtocolError::new("transport_io_error", err.to_string()));
                }
            }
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
        stream
            .set_read_timeout(Some(budget))
            .map_err(|err| ProtocolError::new("transport_io_error", err.to_string()))?;
        stream
            .set_write_timeout(Some(budget))
            .map_err(|err| ProtocolError::new("transport_io_error", err.to_string()))?;

        let auth_msg = read_control_frame(stream)?;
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
            server_epoch: format!("shell-{}", std::process::id()),
            console_id: self.launch_env.child_id.clone(),
        };
        let auth_reply = ControlMessage::new(
            "auth.response",
            auth_msg.request_id,
            None,
            serde_json::to_value(AuthResponsePayload {
                status: "accepted".to_string(),
                host_identity,
            })
            .unwrap_or_else(|_| {
                json!({
                    "status": "accepted",
                    "host_identity": {
                        "server_epoch": format!("shell-{}", std::process::id()),
                        "console_id": self.launch_env.child_id,
                    }
                })
            }),
        )?;
        write_control_frame(stream, &auth_reply)?;
        Ok(auth.runtime_snapshot_id)
    }
}

type PendingReplies = Arc<Mutex<HashMap<String, Sender<Result<ControlMessage, ProtocolError>>>>>;

/// Live authenticated session between the Rust parent shell and Python host child.
pub struct ShellControlSession {
    runtime_snapshot_id: String,
    writer: Arc<Mutex<TcpStream>>,
    pending: PendingReplies,
    coalesced_logs_changed: Arc<Mutex<Option<LogsChangedEvent>>>,
    closed: Arc<AtomicBool>,
    notify_rx: Receiver<()>,
    next_request_seq: AtomicU64,
}

impl ShellControlSession {
    fn spawn(stream: TcpStream, runtime_snapshot_id: String) -> Result<Self, ProtocolError> {
        let mut reader_stream = stream
            .try_clone()
            .map_err(|err| ProtocolError::new("transport_io_error", err.to_string()))?;
        let writer = Arc::new(Mutex::new(stream));
        let pending: PendingReplies = Arc::new(Mutex::new(HashMap::new()));
        let coalesced_logs_changed: Arc<Mutex<Option<LogsChangedEvent>>> =
            Arc::new(Mutex::new(None));
        let closed = Arc::new(AtomicBool::new(false));
        let (notify_tx, notify_rx) = mpsc::channel::<()>();

        let pending_bg = Arc::clone(&pending);
        let coalesced_bg = Arc::clone(&coalesced_logs_changed);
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
                                    let _ = notify_tx.send(());
                                }
                                Err(err) => break err,
                            }
                            continue;
                        }
                        if msg.message_type == "control.error"
                            || msg.message_type.ends_with(".response")
                        {
                            let delivered = pending_bg
                                .lock()
                                .ok()
                                .and_then(|mut map| map.remove(&msg.request_id));
                            if let Some(tx) = delivered {
                                let _ = tx.send(Ok(msg));
                            } else {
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

            closed_bg.store(true, Ordering::Release);
            if let Ok(mut map) = pending_bg.lock() {
                for (_id, tx) in map.drain() {
                    let _ = tx.send(Err(close_err.clone()));
                }
            }
            let _ = notify_tx.send(());
        });

        Ok(Self {
            runtime_snapshot_id,
            writer,
            pending,
            coalesced_logs_changed,
            closed,
            notify_rx,
            next_request_seq: AtomicU64::new(1),
        })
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
        while self.notify_rx.try_recv().is_ok() {}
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
        let _ = self.notify_rx.recv_timeout(timeout);
        self.take_logs_changed()
    }

    /// Send one `logs.snapshot.request` and return the validated `LogsSnapshotResponse`.
    pub fn request_logs_snapshot(
        &self,
        reseed: bool,
        timeout: Duration,
    ) -> Result<LogsSnapshotResponse, ProtocolError> {
        let req = LogsSnapshotRequest {
            reseed: if reseed { Some(true) } else { None },
        };
        let req_id = self.next_request_id("logs-snap");
        let deadline_ms = now_epoch_ms().saturating_add(timeout.as_millis() as i64);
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
        let req_id = self.next_request_id("logs-cmd");
        let deadline_ms = now_epoch_ms().saturating_add(timeout.as_millis() as i64);
        let msg = command.to_control_message(req_id, Some(deadline_ms))?;
        let reply = self.send_request(msg, timeout)?;
        LogsCommandResponse::from_control_message(&reply)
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
                    map.remove(&req_id);
                }
                self.send_cancel(&req_id);
                return Err(ProtocolError::new(
                    "request_timeout",
                    format!("timed out waiting for reply to {req_id}"),
                ));
            }
        };

        if reply.message_type == "control.error" {
            let err_payload: ControlErrorPayload = serde_json::from_value(reply.payload)
                .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
            return Err(ProtocolError::new("host_control_error", err_payload.code));
        }
        Ok(reply)
    }
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1_700_000_000_000, |d| d.as_millis() as i64)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}
