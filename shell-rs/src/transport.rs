//! Parent-side authenticated loopback control broker (ADR-385 Rules 2 and 4).
//!
//! Speaks the exact `tldw_chatbook/Canvas/control_protocol.py` wire protocol:
//! - Listens on `127.0.0.1:0` (loopback only).
//! - Issues one-use launch environment variables (`CHATBOOK_CANVAS_CONTROL_*`).
//! - Verifies `auth.request` (`child_id`, constant-time `secret`, optional
//!   `runtime_snapshot_id`, and `CONTROL_PROTOCOL_VERSION`) and wipes the
//!   secret immediately after acceptance.
//! - Sends `logs.snapshot.request` / `logs.command.request` frames with a
//!   positive `deadline_ms` and parses typed replies or `control.error`.
//! - Stores incoming `logs.changed` events in a single coalesced latest-wins
//!   slot (ADR-385 Rule 4: overflow is never a fault).

use std::collections::{BTreeMap, HashMap};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::json;

use crate::protocol::{
    read_control_frame, write_control_frame, AuthRequestPayload, AuthResponsePayload,
    ControlErrorPayload, ControlMessage, LogsChangedEvent, LogsCommandRequest, LogsCommandResponse,
    LogsSnapshotRequest, LogsSnapshotResponse, ProtocolError, CONTROL_PROTOCOL_VERSION,
};

pub const ENV_HOST: &str = "CHATBOOK_CANVAS_CONTROL_HOST";
pub const ENV_PORT: &str = "CHATBOOK_CANVAS_CONTROL_PORT";
pub const ENV_CHILD_ID: &str = "CHATBOOK_CANVAS_CONTROL_CHILD_ID";
pub const ENV_SECRET: &str = "CHATBOOK_CANVAS_CONTROL_SECRET";
pub const ENV_VERSION: &str = "CHATBOOK_CANVAS_CONTROL_VERSION";

/// Launch environment variables passed to the spawned Python host child.
#[derive(Debug, Clone)]
pub struct ChildLaunchEnv {
    pub host: String,
    pub port: u16,
    pub child_id: String,
    pub secret: String,
    pub version: u32,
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

impl ShellControlBroker {
    /// Bind an ephemeral loopback socket (`127.0.0.1:0`) and mint a one-use secret.
    pub fn bind(
        child_id: impl Into<String>,
        secret: impl Into<String>,
        expected_runtime_snapshot_id: Option<String>,
    ) -> Result<Self, ProtocolError> {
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
                child_id: child_id.into(),
                secret: secret.into(),
                version: CONTROL_PROTOCOL_VERSION,
            },
            expected_runtime_snapshot_id,
        })
    }

    pub fn launch_env(&self) -> &ChildLaunchEnv {
        &self.launch_env
    }

    /// Accept one loopback connection, authenticate `auth.request`, and return a live session.
    pub fn accept_authenticated(
        mut self,
        timeout: Duration,
    ) -> Result<ShellControlSession, ProtocolError> {
        self.listener
            .set_nonblocking(true)
            .map_err(|err| ProtocolError::new("transport_io_error", err.to_string()))?;
        let deadline = std::time::Instant::now() + timeout;
        let (mut stream, peer) = loop {
            match self.listener.accept() {
                Ok(pair) => break pair,
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    if std::time::Instant::now() >= deadline {
                        return Err(ProtocolError::new(
                            "connection_deadline_exceeded",
                            "timed out waiting for host child to connect",
                        ));
                    }
                    thread::sleep(Duration::from_millis(5));
                }
                Err(err) => {
                    return Err(ProtocolError::new("transport_io_error", err.to_string()));
                }
            }
        };

        if !peer.ip().is_loopback() {
            return Err(ProtocolError::new(
                "non_loopback_peer",
                format!("refused non-loopback peer {peer}"),
            ));
        }
        stream
            .set_nonblocking(false)
            .map_err(|err| ProtocolError::new("transport_io_error", err.to_string()))?;
        stream
            .set_read_timeout(Some(timeout))
            .map_err(|err| ProtocolError::new("transport_io_error", err.to_string()))?;
        stream
            .set_write_timeout(Some(timeout))
            .map_err(|err| ProtocolError::new("transport_io_error", err.to_string()))?;

        let auth_msg = read_control_frame(&mut stream)?;
        if auth_msg.message_type != "auth.request" {
            return Err(ProtocolError::new(
                "authentication_required",
                format!("expected auth.request, got {}", auth_msg.message_type),
            ));
        }
        let auth: AuthRequestPayload = serde_json::from_value(auth_msg.payload)
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;

        let secret_ok = constant_time_eq(auth.secret.as_bytes(), self.launch_env.secret.as_bytes());
        // Wipe the one-use secret immediately after evaluation.
        self.launch_env.secret.clear();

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

        let auth_reply = ControlMessage::new(
            "auth.response",
            auth_msg.request_id,
            None,
            serde_json::to_value(AuthResponsePayload {
                status: "accepted".to_string(),
            })
            .unwrap_or_else(|_| json!({"status": "accepted"})),
        )?;
        write_control_frame(&mut stream, &auth_reply)?;

        // Clear handshake read timeout so the background reader thread blocks cleanly on EOF/data.
        stream
            .set_read_timeout(None)
            .map_err(|err| ProtocolError::new("transport_io_error", err.to_string()))?;

        ShellControlSession::spawn(stream, auth.runtime_snapshot_id)
    }
}

type PendingReplies = Arc<Mutex<HashMap<String, Sender<Result<ControlMessage, ProtocolError>>>>>;

/// Live authenticated session between the Rust parent shell and Python host child.
pub struct ShellControlSession {
    runtime_snapshot_id: String,
    writer: Arc<Mutex<TcpStream>>,
    pending: PendingReplies,
    coalesced_logs_changed: Arc<Mutex<Option<LogsChangedEvent>>>,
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
        let (notify_tx, notify_rx) = mpsc::channel::<()>();

        let pending_bg = Arc::clone(&pending);
        let coalesced_bg = Arc::clone(&coalesced_logs_changed);

        thread::spawn(move || {
            loop {
                match read_control_frame(&mut reader_stream) {
                    Ok(msg) => {
                        if msg.message_type == "logs.changed" {
                            if let Ok(evt) = LogsChangedEvent::from_control_message(&msg) {
                                if let Ok(mut slot) = coalesced_bg.lock() {
                                    // Latest-wins coalescing: overflow is never a fault (ADR-385 Rule 4).
                                    *slot = Some(evt);
                                }
                                let _ = notify_tx.send(());
                            }
                            continue;
                        }
                        if let Ok(mut map) = pending_bg.lock() {
                            if let Some(tx) = map.remove(&msg.request_id) {
                                let _ = tx.send(Ok(msg));
                            }
                        }
                    }
                    Err(err) => {
                        if let Ok(mut map) = pending_bg.lock() {
                            for (_id, tx) in map.drain() {
                                let _ = tx.send(Err(err.clone()));
                            }
                        }
                        let _ = notify_tx.send(());
                        break;
                    }
                }
            }
        });

        Ok(Self {
            runtime_snapshot_id,
            writer,
            pending,
            coalesced_logs_changed,
            notify_rx,
            next_request_seq: AtomicU64::new(1),
        })
    }

    pub fn runtime_snapshot_id(&self) -> &str {
        &self.runtime_snapshot_id
    }

    /// Take the latest coalesced `logs.changed` event, if any arrived since last check.
    pub fn take_logs_changed(&self) -> Option<LogsChangedEvent> {
        // Drain any wakeups so the channel stays bounded.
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

    fn send_request(
        &self,
        message: ControlMessage,
        timeout: Duration,
    ) -> Result<ControlMessage, ProtocolError> {
        let req_id = message.request_id.clone();
        let (tx, rx) = mpsc::channel();
        {
            let mut map = self
                .pending
                .lock()
                .map_err(|_| ProtocolError::new("transport_lock_poisoned", "pending lock"))?;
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
