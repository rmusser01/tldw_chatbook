//! ratatui shell for the terminal-handoff spike (Windows).
//!
//! Same control protocol and log format as `shell_stub.py`, so
//! `harness_conpty.py` can drive either one. It spawns the legacy Textual
//! child on the SAME console and trades the terminal with it.
//!
//! Usage: shell-rs <shell_log> -- <child command...>
//!
//! Keys while the shell owns the terminal:
//!     l  hand the terminal to the legacy UI
//!     q  quit (asks the child to exit first)
//!     anything else is counted
//!
//! Late keys: the legacy UI reports, with "hidden", the keys it read after
//! the user asked for the shell. They are handled here, in order, before
//! anything is read from the console. If one of them is `l`, the rest go
//! back to the legacy UI with "show".
//!
//! HANDOFF_KEYLOG=1 logs every key handled and where it came from.
//!
//! Lifetimes (ADR-385 rule 2). Whenever the host ends, whoever held the
//! terminal, this shell puts the terminal back as it found it and exits with
//! the host's exit code. It gives the host its own process id
//! (HANDOFF_SHELL_PID) so the host can end when this shell is gone.
//!
//! Ctrl+C. From its first frame to its exit the shell keeps "processed input"
//! off in the console's input mode, also between the two programs, so Ctrl+C
//! stays a key and is never a signal. HANDOFF_PROCESSED_BETWEEN=1 puts the
//! console's start mode back between the programs, as before (control run).
//! A Ctrl+C signal that still arrives is counted and left to the host, whose
//! own rule answers it with a bounded exit; this shell ends when the host
//! does. Before the host's first report it ends the session: the shell waits
//! for the host's own exit (HANDOFF_BOOT_EXIT_WAIT_S, 5 s here) before it
//! ends the host itself.

use std::{
    collections::{hash_map::RandomState, BTreeMap, VecDeque},
    env,
    ffi::c_void,
    fs::OpenOptions,
    hash::{BuildHasher, Hasher},
    io::{self, BufRead, BufReader, Write},
    net::{TcpListener, TcpStream},
    process::{Child, Command},
    sync::{
        atomic::{AtomicU32, AtomicU64, Ordering},
        mpsc::{self, Receiver},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use ratatui::{
    backend::CrosstermBackend,
    crossterm::{
        event::{
            self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEventKind,
            KeyModifiers,
        },
        execute,
        terminal::{
            self, disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
        },
    },
    text::Line,
    widgets::Paragraph,
    Terminal,
};
use serde_json::{json, Value};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetStdHandle(n_std_handle: u32) -> *mut c_void;
    fn GetConsoleMode(handle: *mut c_void, mode: *mut u32) -> i32;
    fn SetConsoleMode(handle: *mut c_void, mode: u32) -> i32;
    fn SetConsoleCtrlHandler(handler: Option<extern "system" fn(u32) -> i32>, add: i32) -> i32;
}

const ENABLE_PROCESSED_INPUT: u32 = 0x0001;
const ENABLE_PROCESSED_OUTPUT: u32 = 0x0001;
const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
const CTRL_C_EVENT: u32 = 0;
/// The shell's exit code when a Ctrl+C signal ended the session before the
/// host's first report.
const EXIT_CTRL_C_AT_BOOT: i32 = 130;

/// Console modes found at start, for the repair on any way out.
static ORIG_IN: AtomicU32 = AtomicU32::new(u32::MAX);
static ORIG_OUT: AtomicU32 = AtomicU32::new(u32::MAX);
/// Ctrl+C signals received (see the module comment).
static CTRL_C_SIGNALS: AtomicU64 = AtomicU64::new(0);

/// Runs on a thread Windows starts. Ctrl+C: counted, and the process lives.
/// Everything else (Ctrl+Break, a closed window) is left to Windows.
extern "system" fn on_console_ctrl(ctrl_type: u32) -> i32 {
    if ctrl_type == CTRL_C_EVENT {
        CTRL_C_SIGNALS.fetch_add(1, Ordering::Relaxed);
        return 1;
    }
    0
}

/// Undoes what either program can have left in the terminal, without knowing
/// which one held it: Textual's reports (mouse, paste, focus, the Kitty key
/// protocol), colours, and with `leave_screen` the alternate screen and a
/// hidden cursor. Then the console modes go back to what this shell found.
fn restore_start_state(leave_screen: bool) {
    let (orig_in, orig_out) = (
        ORIG_IN.load(Ordering::Relaxed),
        ORIG_OUT.load(Ordering::Relaxed),
    );
    if orig_in == u32::MAX {
        return; // nothing was changed yet
    }
    unsafe {
        let (hin, hout) = (GetStdHandle(-10i32 as u32), GetStdHandle(-11i32 as u32));
        // The sequences below are read only with this output mode on.
        SetConsoleMode(
            hout,
            orig_out | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING,
        );
        let mut out = io::stdout();
        let _ = out.write_all(
            b"\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1015l\x1b[?1006l\x1b[?2004l\x1b[?1004l\x1b[<u\x1b[0m",
        );
        if leave_screen {
            let _ = out.write_all(b"\x1b[?1049l\x1b[?25h");
        }
        let _ = out.flush();
        SetConsoleMode(hin, orig_in);
        SetConsoleMode(hout, orig_out);
    }
}

type Term = Terminal<CrosstermBackend<io::Stdout>>;

/// Console input and output modes, read straight from Windows (evidence only).
fn console_modes() -> (u32, u32) {
    let (mut mode_in, mut mode_out) = (0u32, 0u32);
    unsafe {
        GetConsoleMode(GetStdHandle(-10i32 as u32), &mut mode_in);
        GetConsoleMode(GetStdHandle(-11i32 as u32), &mut mode_out);
    }
    (mode_in, mode_out)
}

fn now_ns() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

fn ms(from_ns: i64, to_ns: i64) -> f64 {
    (to_ns - from_ns) as f64 / 1e6
}

fn token() -> String {
    let a = RandomState::new().build_hasher().finish();
    let b = RandomState::new().build_hasher().finish();
    format!("{a:016x}{b:016x}")
}

struct Log {
    path: String,
}

impl Log {
    fn write(&self, mut record: Value) {
        record["t"] = json!(now_ns());
        if let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
        {
            let _ = writeln!(file, "{record}");
        }
    }
}

enum Msg {
    Line(Value),
    Closed,
}

fn spawn_reader(stream: TcpStream) -> Receiver<Msg> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        for line in BufReader::new(stream).lines() {
            let Ok(line) = line else { break };
            if let Ok(value) = serde_json::from_str::<Value>(&line) {
                if tx.send(Msg::Line(value)).is_err() {
                    return;
                }
            }
        }
        let _ = tx.send(Msg::Closed);
    });
    rx
}

/// What `ratatui::init()` does, minus the panic hook, so it can repeat.
fn take_terminal(term: &mut Term) -> io::Result<()> {
    enable_raw_mode()?;
    execute!(io::stdout(), EnterAlternateScreen, EnableMouseCapture)?;
    // Forget the previous frame: the other program drew over the screen.
    term.clear()?;
    Ok(())
}

/// What `ratatui::restore()` does, except for the input mode it leaves.
///
/// crossterm's `disable_raw_mode` turns "processed input" back on, and in
/// that mode Windows makes a Ctrl+C a signal for every program on the console.
/// Between the two programs nobody reads keys, so such a Ctrl+C ended the
/// shell. `between_in` has processed input off (see `run`).
fn release_terminal(term: &mut Term, between_in: Option<u32>) -> io::Result<()> {
    term.show_cursor()?;
    execute!(io::stdout(), DisableMouseCapture, LeaveAlternateScreen)?;
    match between_in {
        Some(mode) => unsafe {
            SetConsoleMode(GetStdHandle(-10i32 as u32), mode);
        },
        None => disable_raw_mode()?,
    }
    Ok(())
}

/// Ends the host when the session cannot go on (before its first report),
/// and puts the terminal back: the host may have started Textual already.
fn end_at_boot(child: &mut Child, log: &Log, why: &str, code: i32) -> i32 {
    log.write(json!({"kind": "ended_at_boot", "why": why,
        "ctrl_c_signals": CTRL_C_SIGNALS.load(Ordering::Relaxed)}));
    let started = Instant::now();
    let mut left_by_itself = false;
    if why.starts_with("ctrl_c") {
        // The signal reached the host too, and the host's own rule answers
        // it with a bounded exit. The shell waits for that exit and does not
        // cut it off: the application may be writing while it starts. The
        // bound here is the spike's; a product shell waits as long as the
        // application's own bound allows.
        let wait = env::var("HANDOFF_BOOT_EXIT_WAIT_S")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(5.0);
        let deadline = started + Duration::from_secs_f64(wait.max(0.0));
        loop {
            if let Ok(Some(_)) = child.try_wait() {
                left_by_itself = true;
                break;
            }
            if Instant::now() > deadline {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }
    if !left_by_itself {
        let _ = child.kill();
    }
    let host_code = child.wait().ok().and_then(|status| status.code());
    let waited_ms = started.elapsed().as_secs_f64() * 1000.0;
    restore_start_state(true);
    let (mode_in, mode_out) = console_modes();
    log.write(
        json!({"kind": "exit", "modes": [mode_in, mode_out], "code": code,
        "host_code": host_code, "restored_from": "BOOT",
        "host_left_by_itself": left_by_itself, "waited_ms": waited_ms,
        "ctrl_c_signals": CTRL_C_SIGNALS.load(Ordering::Relaxed)}),
    );
    code
}

fn size() -> (u16, u16) {
    terminal::size().unwrap_or((0, 0))
}

/// A late key as the legacy UI sends it: Textual's key name and the
/// character it produced, if any. `None` when this shell has no such key.
fn wire_to_key(entry: &Value) -> Option<(KeyCode, KeyModifiers)> {
    if let Some(text) = entry["char"].as_str() {
        let mut chars = text.chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            if !c.is_control() {
                return Some((KeyCode::Char(c), KeyModifiers::NONE));
            }
        }
    }
    let name = entry["key"].as_str()?;
    if name == "shift+tab" {
        return Some((KeyCode::BackTab, KeyModifiers::SHIFT));
    }
    let (name, mods) = match name.strip_prefix("ctrl+") {
        Some(rest) => (rest, KeyModifiers::CONTROL),
        None => (name, KeyModifiers::NONE),
    };
    let code = match name {
        "enter" => KeyCode::Enter,
        "tab" => KeyCode::Tab,
        "escape" => KeyCode::Esc,
        "backspace" => KeyCode::Backspace,
        "delete" => KeyCode::Delete,
        "insert" => KeyCode::Insert,
        "up" => KeyCode::Up,
        "down" => KeyCode::Down,
        "left" => KeyCode::Left,
        "right" => KeyCode::Right,
        "home" => KeyCode::Home,
        "end" => KeyCode::End,
        "pageup" => KeyCode::PageUp,
        "pagedown" => KeyCode::PageDown,
        "space" => KeyCode::Char(' '),
        other => {
            let function = other.strip_prefix('f').and_then(|n| n.parse::<u8>().ok());
            let mut chars = other.chars();
            match (function, chars.next(), chars.next()) {
                (Some(n), _, _) => KeyCode::F(n),
                (None, Some(c), None) => KeyCode::Char(c),
                _ => return None,
            }
        }
    };
    Some((code, mods))
}

/// One name for a key, whichever way it arrived (for the key log).
fn key_name(code: KeyCode, mods: KeyModifiers) -> String {
    let base = match code {
        KeyCode::Char(c) => c.to_string(),
        KeyCode::Enter => "enter".into(),
        KeyCode::Tab => "tab".into(),
        KeyCode::BackTab => "shift+tab".into(),
        KeyCode::Esc => "escape".into(),
        KeyCode::Backspace => "backspace".into(),
        KeyCode::Delete => "delete".into(),
        KeyCode::Insert => "insert".into(),
        KeyCode::Up => "up".into(),
        KeyCode::Down => "down".into(),
        KeyCode::Left => "left".into(),
        KeyCode::Right => "right".into(),
        KeyCode::Home => "home".into(),
        KeyCode::End => "end".into(),
        KeyCode::PageUp => "pageup".into(),
        KeyCode::PageDown => "pagedown".into(),
        KeyCode::F(n) => format!("f{n}"),
        other => format!("{other:?}"),
    };
    if mods.contains(KeyModifiers::CONTROL) {
        format!("ctrl+{base}")
    } else {
        base
    }
}

fn main() {
    // A panic is a way out too: the terminal goes back first.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore_start_state(true);
        default_hook(info);
    }));
    let code = match run() {
        Ok(code) => code,
        Err(error) => {
            restore_start_state(true);
            eprintln!("shell-rs failed: {error}");
            5
        }
    };
    println!("SHELL-STUB-EXITED");
    std::process::exit(code);
}

fn run() -> io::Result<i32> {
    let args: Vec<String> = env::args().collect();
    let separator = args
        .iter()
        .position(|a| a == "--")
        .ok_or_else(|| io::Error::other("usage: shell-rs <log> -- <child command...>"))?;
    let log = Log {
        path: args[1].clone(),
    };
    let child_cmd = &args[separator + 1..];

    let (orig_in, orig_out) = console_modes();
    ORIG_IN.store(orig_in, Ordering::Relaxed);
    ORIG_OUT.store(orig_out, Ordering::Relaxed);
    // The input mode this shell leaves when it hands the terminal over.
    let processed_between = env::var("HANDOFF_PROCESSED_BETWEEN").is_ok_and(|v| v == "1");
    let between_in = (!processed_between).then_some(orig_in & !ENABLE_PROCESSED_INPUT);
    unsafe {
        SetConsoleCtrlHandler(Some(on_console_ctrl), 1);
    }
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let secret = token();
    let (width, height) = size();
    log.write(
        json!({"kind": "start", "shell": "ratatui", "orig_in": orig_in, "orig_out": orig_out,
                     "raw_in": null, "raw_out": null, "size": [width, height],
                     "between_in": between_in, "pid": std::process::id()}),
    );

    let t_spawn = now_ns();
    let mut child = Command::new(&child_cmd[0])
        .args(&child_cmd[1..])
        .env("HANDOFF_ADDR", format!("127.0.0.1:{port}"))
        .env("HANDOFF_TOKEN", &secret)
        .env("HANDOFF_SHELL_PID", std::process::id().to_string())
        .spawn()?;

    listener.set_nonblocking(true)?;
    let accept_deadline = Instant::now() + Duration::from_secs(180);
    let stream = loop {
        match listener.accept() {
            Ok((stream, _)) => break stream,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                if CTRL_C_SIGNALS.load(Ordering::Relaxed) > 0 {
                    return Ok(end_at_boot(
                        &mut child,
                        &log,
                        "ctrl_c_before_connect",
                        EXIT_CTRL_C_AT_BOOT,
                    ));
                }
                if child.try_wait()?.is_some() || Instant::now() > accept_deadline {
                    return Ok(end_at_boot(&mut child, &log, "child_never_connected", 3));
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(error) => return Err(error),
        }
    };
    stream.set_nonblocking(false)?;
    stream.set_nodelay(true)?;
    let mut writer = stream.try_clone()?;
    let rx = spawn_reader(stream);

    let mut term: Term = Terminal::new(CrosstermBackend::new(io::stdout()))?;

    let mut state = "BOOT";
    let mut owns_terminal = false;
    let mut keys: u64 = 0;
    let mut keys_by_state: BTreeMap<&str, u64> = BTreeMap::new();
    let key_log = env::var("HANDOFF_KEYLOG").is_ok_and(|v| v == "1");
    // Late keys from the legacy UI, waiting to be handled in order.
    let mut late_keys: VecDeque<Value> = VecDeque::new();
    let (mut forwarded, mut returned, mut unmapped, mut stragglers) = (0u64, 0u64, 0u64, 0u64);
    let (mut mouse, mut resize, mut other) = (0u64, 0u64, 0u64);
    let mut last_tick = Value::Null;
    let mut last_tick_at = Instant::now();
    let mut max_tick_gap_ms = 0.0f64;
    let mut frames: u64 = 0;
    let mut t_show_sent: i64 = 0;
    let mut cycles: u64 = 0;
    let mut frozen_logged = false;
    let mut last_stats = Instant::now();
    let mut last_frame = Instant::now() - Duration::from_secs(1);
    let mut quitting_at: Option<Instant> = None;
    let mut exit_code = 0;
    let mut channel_closed = false;
    let mut ctrl_c_logged: u64 = 0;

    loop {
        // -- Ctrl+C that arrived as a signal (it should be a key: see the top)
        let ctrl_c_signals = CTRL_C_SIGNALS.load(Ordering::Relaxed);
        if ctrl_c_signals > ctrl_c_logged {
            log.write(json!({"kind": "ctrl_c_signal", "state": state,
                "count": ctrl_c_signals - ctrl_c_logged, "total": ctrl_c_signals}));
            ctrl_c_logged = ctrl_c_signals;
            if state == "BOOT" {
                // Nothing is on screen yet and no key is read: the user's
                // only way out, so it ends the session, by the host's own exit.
                return Ok(end_at_boot(
                    &mut child,
                    &log,
                    "ctrl_c_at_boot",
                    EXIT_CTRL_C_AT_BOOT,
                ));
            }
        }

        // -- messages from the child
        loop {
            let message = match rx.try_recv() {
                Ok(Msg::Line(message)) => message,
                Ok(Msg::Closed) | Err(mpsc::TryRecvError::Disconnected) => {
                    channel_closed = true;
                    break;
                }
                Err(mpsc::TryRecvError::Empty) => break,
            };
            match message["event"].as_str().unwrap_or("") {
                "hello" => {
                    let ok = message["token"].as_str() == Some(secret.as_str());
                    log.write(
                        json!({"kind": "hello", "ok": ok, "boot_ms": ms(t_spawn, now_ns()),
                        "pid": message["pid"], "guard": message["guard"],
                        "quit_mode": message["quit_mode"], "textual": message["textual"],
                        "driver": message["driver"], "app": message["app"]}),
                    );
                    if !ok {
                        return Ok(end_at_boot(&mut child, &log, "token_refused", 3));
                    }
                }
                "tick" => {
                    let now = Instant::now();
                    if !last_tick.is_null() {
                        let gap = now.duration_since(last_tick_at).as_secs_f64() * 1000.0;
                        max_tick_gap_ms = max_tick_gap_ms.max(gap);
                    }
                    last_tick_at = now;
                    last_tick = message;
                    frozen_logged = false;
                }
                "hidden" => {
                    let t_seen = now_ns();
                    let (seen_in, seen_out) = console_modes();
                    take_terminal(&mut term)?;
                    owns_terminal = true;
                    state = "SHELL";
                    draw(
                        &mut term,
                        &mut frames,
                        state,
                        &last_tick,
                        keys,
                        forwarded,
                        mouse,
                        resize,
                        cycles,
                    )?;
                    last_frame = Instant::now();
                    let t_frame = now_ns();
                    let late_count = message["late_keys"].as_array().map_or(0, |list| {
                        late_keys.extend(list.iter().cloned());
                        list.len()
                    });
                    let (set_in, set_out) = console_modes();
                    let (width, height) = size();
                    log.write(json!({"kind": "took_terminal", "reason": message["reason"],
                        "seen_in": seen_in, "seen_out": seen_out, "set_in": set_in,
                        "set_out": set_out, "size": [width, height], "cycles": cycles}));
                    let t_req = message["t_req"].as_i64().unwrap_or(0);
                    let t_child = message["t"].as_i64().unwrap_or(0);
                    log.write(
                        json!({"kind": "handoff_to_shell", "reason": message["reason"],
                        "child_suspend_ms": ms(t_req, t_child), "total_ms": ms(t_req, t_frame),
                        "channel_ms": ms(t_child, t_seen), "late_keys": late_count,
                        "late_wait_ms": message["late_wait_ms"],
                        "late_timed_out": message["late_timed_out"]}),
                    );
                }
                "late_keys" => {
                    // After "hidden": not expected, the legacy UI's input
                    // thread has stopped by then. Handled, and counted.
                    if let Some(list) = message["keys"].as_array() {
                        stragglers += list.len() as u64;
                        late_keys.extend(list.iter().cloned());
                        log.write(json!({"kind": "late_keys_after_hidden", "state": state,
                            "count": list.len()}));
                    }
                }
                "shown" => {
                    cycles += 1;
                    let t_child = message["t"].as_i64().unwrap_or(0);
                    let t_resume = message["t_resume"].as_i64().unwrap_or(0);
                    log.write(json!({"kind": "handoff_to_legacy",
                        "total_ms": ms(t_show_sent, t_child),
                        "child_resume_ms": ms(t_resume, t_child),
                        "size": message["size"], "cycle": cycles}));
                }
                "report" => {
                    let mut record = message.clone();
                    record["kind"] = json!("child_report");
                    log.write(record);
                }
                _ => {}
            }
        }
        if channel_closed {
            log.write(json!({"kind": "channel_closed", "state": state}));
            break;
        }

        let now = Instant::now();
        if !last_tick.is_null()
            && now.duration_since(last_tick_at) > Duration::from_secs(2)
            && !frozen_logged
        {
            frozen_logged = true;
            log.write(json!({"kind": "child_ticks_stopped", "state": state,
                "silent_s": now.duration_since(last_tick_at).as_secs_f64(), "last": last_tick}));
        }

        // -- input and drawing, only while this process owns the terminal
        if state == "SHELL" && quitting_at.is_none() {
            let mut to_legacy = false;
            let mut quit = false;
            // Late keys first: they were typed before anything that is still
            // in the console's buffer.
            while let Some(entry) = late_keys.pop_front() {
                let Some((code, mods)) = wire_to_key(&entry) else {
                    unmapped += 1;
                    log.write(json!({"kind": "unmapped_key", "entry": entry}));
                    continue;
                };
                keys += 1;
                forwarded += 1;
                *keys_by_state.entry(state).or_insert(0) += 1;
                if key_log {
                    log.write(json!({"kind": "key", "src": "forwarded",
                        "key": key_name(code, mods)}));
                }
                match code {
                    KeyCode::Char('l') => to_legacy = true,
                    KeyCode::Char('q') => quit = true,
                    _ => {}
                }
                if to_legacy || quit {
                    break;
                }
            }
            if !to_legacy && !quit && event::poll(Duration::from_millis(10))? {
                loop {
                    match event::read()? {
                        Event::Key(key) if key.kind == KeyEventKind::Press => {
                            keys += 1;
                            *keys_by_state.entry(state).or_insert(0) += 1;
                            if key_log {
                                log.write(json!({"kind": "key", "src": "console",
                                    "key": key_name(key.code, key.modifiers)}));
                            }
                            match key.code {
                                KeyCode::Char('l') => to_legacy = true,
                                KeyCode::Char('q') => quit = true,
                                _ => {}
                            }
                        }
                        Event::Key(_) => {}
                        Event::Mouse(_) => mouse += 1,
                        Event::Resize(_, _) => resize += 1,
                        _ => other += 1,
                    }
                    // After the handoff key, leave every later event in the
                    // console's buffer: it belongs to the legacy UI now.
                    if to_legacy || quit || !event::poll(Duration::ZERO)? {
                        break;
                    }
                }
            }
            if to_legacy {
                state = "LEGACY";
                release_terminal(&mut term, between_in)?;
                owns_terminal = false;
                let (left_in, left_out) = console_modes();
                log.write(json!({"kind": "released_terminal", "reason": "to_legacy",
                    "left_in": left_in, "left_out": left_out}));
                // Late keys typed after this `l` belong to the legacy UI.
                let rest: Vec<Value> = late_keys.drain(..).collect();
                returned += rest.len() as u64;
                t_show_sent = now_ns();
                let command = json!({"cmd": "show", "keys": rest});
                writer.write_all(format!("{command}\n").as_bytes())?;
            } else if quit {
                quitting_at = Some(Instant::now());
                log.write(json!({"kind": "quit_requested", "state": state,
                    "late_keys_discarded": late_keys.len()}));
                late_keys.clear();
                writer.write_all(b"{\"cmd\":\"quit\"}\n")?;
            } else if last_frame.elapsed() > Duration::from_millis(100) {
                last_frame = Instant::now();
                draw(
                    &mut term,
                    &mut frames,
                    state,
                    &last_tick,
                    keys,
                    forwarded,
                    mouse,
                    resize,
                    cycles,
                )?;
            }
        } else {
            thread::sleep(Duration::from_millis(10));
        }

        if last_stats.elapsed() > Duration::from_millis(250) {
            last_stats = Instant::now();
            let (mode_in, mode_out) = console_modes();
            let (width, height) = size();
            log.write(json!({"kind": "stats", "state": state, "keys": keys,
                "keys_by_state": keys_by_state, "forwarded": forwarded, "returned": returned,
                "unmapped": unmapped, "stragglers": stragglers,
                "mouse": mouse, "resize": resize, "other": other,
                "ctrl_c_signals": CTRL_C_SIGNALS.load(Ordering::Relaxed),
                "max_tick_gap_ms": max_tick_gap_ms, "child_n": last_tick["n"], "cycles": cycles,
                "modes": [mode_in, mode_out], "size": [width, height]}));
        }

        if let Some(status) = child.try_wait()? {
            log.write(json!({"kind": "child_exited", "code": status.code(), "state": state}));
            break;
        }
        if let Some(started) = quitting_at {
            if started.elapsed() > Duration::from_secs(15) {
                log.write(json!({"kind": "child_quit_timeout"}));
                let _ = child.kill();
                exit_code = 4;
                break;
            }
        }
    }

    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            exit_code = 4;
            break None;
        }
        thread::sleep(Duration::from_millis(20));
    };
    let host_code = status.and_then(|s| s.code());
    let (mode_in, mode_out) = console_modes();
    log.write(json!({"kind": "after_child_exit", "code": host_code,
        "modes": [mode_in, mode_out], "owns_terminal": owns_terminal, "state": state}));
    // The host has ended, so the session has. Whoever held the terminal, it
    // goes back as this shell found it (rule 2; rule 3 "mode repair"). If the
    // host held it, or was in the middle of a switch, nobody has left the
    // alternate screen for it.
    if owns_terminal {
        release_terminal(&mut term, between_in)?;
        log.write(json!({"kind": "released_terminal", "reason": "exit"}));
    }
    restore_start_state(!owns_terminal);
    let asked = quitting_at.is_some();
    if exit_code == 0 {
        // The shell had no failure of its own: report the host's exit code.
        exit_code = host_code.unwrap_or(1);
    }
    // A Ctrl+C signal is the host's to answer (its own rule: a bounded exit).
    // When the host ends after one, say so: its exit code may well be 0.
    let signals = CTRL_C_SIGNALS.load(Ordering::Relaxed);
    if exit_code != 0 || (signals > 0 && !asked) {
        eprintln!(
            "shell-rs: the host ended {} (exit code {}){}. The terminal was put back.",
            if asked { "after a quit" } else { "on its own" },
            host_code.map_or("unknown".to_string(), |code| code.to_string()),
            if signals > 0 {
                "; a Ctrl+C signal had arrived"
            } else {
                ""
            },
        );
    }
    let (mode_in, mode_out) = console_modes();
    log.write(
        json!({"kind": "exit", "modes": [mode_in, mode_out], "code": exit_code,
        "host_code": host_code, "restored_from": state,
        "ctrl_c_signals": CTRL_C_SIGNALS.load(Ordering::Relaxed)}),
    );
    Ok(exit_code)
}

#[allow(clippy::too_many_arguments)]
fn draw(
    term: &mut Term,
    frames: &mut u64,
    state: &str,
    tick: &Value,
    keys: u64,
    forwarded: u64,
    mouse: u64,
    resize: u64,
    cycles: u64,
) -> io::Result<()> {
    *frames += 1;
    let frame_no = *frames;
    term.draw(|frame| {
        let area = frame.area();
        let lines = vec![
            Line::from(format!(
                "SHELL-STUB ratatui frame={frame_no} state={state} size={}x{}",
                area.width, area.height
            )),
            Line::from(format!(
                "child tick n={} suspended={} writer_queue={} dropped={}",
                tick["n"], tick["suspended"], tick["writer_queue"], tick["dropped_writes"]
            )),
            Line::from(format!(
                "shell keys={keys} forwarded={forwarded} mouse={mouse} resize={resize} cycles={cycles}"
            )),
            Line::from("keys: l = legacy UI, q = quit"),
        ];
        frame.render_widget(Paragraph::new(lines), area);
    })?;
    Ok(())
}
