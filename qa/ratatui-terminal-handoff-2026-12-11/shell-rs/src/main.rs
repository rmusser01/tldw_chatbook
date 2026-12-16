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
//! for the host's own exit (HANDOFF_BOOT_EXIT_WAIT_S, 120 s, the application's
//! own bound) before it ends the host itself.
//!
//! HANDOFF_SHELL_FIRST=1 (ADR-385 rule 2, Q8): the shell draws and reads
//! before the host exists. It takes the terminal at once, asks the terminal
//! which image protocols it has, and only then spawns the host, with the
//! answer (HANDOFF_TERM_*), HANDOFF_START_HIDDEN=1 (Textual must not touch
//! the terminal before its first show) and HANDOFF_START_LOG (where the
//! host's start lines go in place of the terminal). It also passes the
//! console modes the session began with (HANDOFF_TERM_START_MODES), which
//! the host needs to put the terminal back if the shell is lost, and the
//! terminal's size (HANDOFF_TERM_SIZE). While the host starts,
//! `q` or Ctrl+C stops the start: the shell sends the host a Ctrl+C signal
//! and waits for the host's own exit; a second Ctrl+C sends a second signal.
//! A host that ends while it starts has its last lines printed by the shell.
//! Controls: HANDOFF_ASK_TERMINAL=0 (the shell does not ask), and
//! HANDOFF_START_HIDDEN=0 or an empty HANDOFF_START_LOG (the host starts as
//! it does without the shell).
//!
//! A crash of the host's UI (an exception nothing handled). The host says so
//! at once ("ui_crashed", with the error's first line), and again when
//! Textual has stopped writing to the terminal ("ui_stopped"). With a quiet
//! host (shell first) the shell then takes the terminal, shows the error
//! (state ENDING) and waits for the host's own exit, as long as the
//! application's bound allows; Ctrl+C there sends the host a Ctrl+C signal.
//! When the host has ended the shell puts the terminal back, prints the
//! error and the end of the host's log, and exits with a code that is not 0.
//! A host that says nothing is still caught by its exit code.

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
    fn GenerateConsoleCtrlEvent(ctrl_event: u32, process_group: u32) -> i32;
    fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
    fn GetNumberOfConsoleInputEvents(handle: *mut c_void, count: *mut u32) -> i32;
    fn ReadConsoleInputW(
        handle: *mut c_void,
        buffer: *mut InputRecord,
        length: u32,
        read: *mut u32,
    ) -> i32;
}

/// Windows' KEY_EVENT_RECORD.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KeyEventRecord {
    key_down: i32,
    repeat_count: u16,
    virtual_key: u16,
    scan_code: u16,
    unicode_char: u16,
    control_keys: u32,
}

/// Windows' INPUT_RECORD. Its union is as large as a key record, and only
/// key records are looked at here.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct InputRecord {
    event_type: u16,
    _padding: u16,
    key: KeyEventRecord,
}

const KEY_EVENT: u16 = 0x0001;
const ENABLE_VIRTUAL_TERMINAL_INPUT: u32 = 0x0200;

const ENABLE_PROCESSED_INPUT: u32 = 0x0001;
const ENABLE_PROCESSED_OUTPUT: u32 = 0x0001;
const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
const CTRL_C_EVENT: u32 = 0;
/// The shell's exit code when a Ctrl+C signal ended the session before the
/// host's first report.
const EXIT_CTRL_C_AT_BOOT: i32 = 130;
/// How long the shell waits for the host's own exit when a start is stopped:
/// the application's own bound for a graceful exit.
const BOOT_EXIT_WAIT_S: f64 = 120.0;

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

/// What the terminal said about images (ADR-385 Q8: the shell asks, once,
/// before the host exists, and passes the answer on).
#[derive(Default)]
struct TermAnswer {
    /// The terminal answered the last question (its primary attributes).
    answered: bool,
    sixel: bool,
    /// The Kitty terminal graphics protocol.
    tgp: bool,
    /// A cell in pixels, (width, height), if the terminal said.
    cell: Option<(u32, u32)>,
    took_ms: f64,
    /// Characters read that were no part of an answer: typed meanwhile.
    typed: u64,
    ctrl_c_typed: bool,
}

/// The parameters of the first `ESC <intro> ... <last>` in `text`, and where
/// it starts and ends.
fn find_reply(text: &str, intro: &str, last: char) -> Option<(usize, usize, String)> {
    let start = text.find(intro)?;
    let body = &text[start + intro.len()..];
    let end = body.find(last)?;
    if !body[..end]
        .chars()
        .all(|c| c.is_ascii_digit() || c == ';' || c == '=' || c == 'O' || c == 'K')
    {
        return None;
    }
    Some((
        start,
        start + intro.len() + end + last.len_utf8(),
        body[..end].to_string(),
    ))
}

/// Asks the terminal the three questions `textual_image` asks (Kitty
/// graphics, the size of a cell, and the primary attributes, which every
/// terminal answers and which say whether it has Sixel), and reads the
/// replies itself. The shell holds the terminal, in raw mode on its own
/// screen; the caller redraws afterwards, because a terminal that does not
/// know the first question prints part of it.
fn ask_terminal(timeout: Duration) -> TermAnswer {
    let started = Instant::now();
    let mut got = String::new();
    unsafe {
        let hin = GetStdHandle(-10i32 as u32);
        let mut mode = 0u32;
        GetConsoleMode(hin, &mut mode);
        // Replies arrive as characters only in this input mode.
        SetConsoleMode(
            hin,
            (mode | ENABLE_VIRTUAL_TERMINAL_INPUT) & !ENABLE_PROCESSED_INPUT,
        );
        let mut out = io::stdout();
        let _ = out.write_all(b"\x1b_Gi=31,s=1,v=1,a=q,t=d,f=24;AAAA\x1b\\\x1b[16t\x1b[c");
        let _ = out.flush();
        while let Some(left) = timeout.checked_sub(started.elapsed()) {
            if WaitForSingleObject(hin, (left.as_millis() as u32).clamp(1, 50)) != 0 {
                continue;
            }
            let mut pending = 0u32;
            GetNumberOfConsoleInputEvents(hin, &mut pending);
            for _ in 0..pending {
                let mut record = InputRecord::default();
                let mut read = 0u32;
                if ReadConsoleInputW(hin, &mut record, 1, &mut read) == 0 || read == 0 {
                    break;
                }
                if record.event_type == KEY_EVENT
                    && record.key.key_down != 0
                    && record.key.unicode_char != 0
                {
                    if let Some(c) = char::from_u32(record.key.unicode_char as u32) {
                        got.push(c);
                    }
                }
            }
            if find_reply(&got, "\x1b[?", 'c').is_some() || got.contains('\x03') {
                break; // the last question is answered, or Ctrl+C was typed
            }
        }
        SetConsoleMode(hin, mode);
    }
    let mut answer = TermAnswer {
        took_ms: started.elapsed().as_secs_f64() * 1000.0,
        ..TermAnswer::default()
    };
    let mut rest = got;
    if let Some((start, end, params)) = find_reply(&rest, "\x1b[?", 'c') {
        answer.answered = true;
        answer.sixel = params.split(';').any(|p| p == "4");
        rest.replace_range(start..end, "");
    }
    if let Some((start, end, params)) = find_reply(&rest, "\x1b[6;", 't') {
        let mut parts = params.split(';').filter_map(|p| p.parse::<u32>().ok());
        if let (Some(height), Some(width)) = (parts.next(), parts.next()) {
            answer.cell = Some((width, height));
        }
        rest.replace_range(start..end, "");
    }
    if let Some((start, end, params)) = find_reply(&rest, "\x1b_Gi=", '\x1b') {
        answer.tgp = params.ends_with(";OK");
        // The reply ends with ESC and a backslash.
        let end = if rest[end..].starts_with('\\') {
            end + 1
        } else {
            end
        };
        rest.replace_range(start..end, "");
    }
    answer.typed = rest.chars().count() as u64;
    answer.ctrl_c_typed = rest.contains('\x03');
    answer
}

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
        // bound is the application's own (its ordinary exit took up to 9.7 s
        // while it was still mounting its first screen).
        let wait = env::var("HANDOFF_BOOT_EXIT_WAIT_S")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(BOOT_EXIT_WAIT_S);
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
    let t_run = Instant::now();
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
    let shell_first = env::var("HANDOFF_SHELL_FIRST").is_ok_and(|v| v == "1");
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
                     "between_in": between_in, "pid": std::process::id(),
                     "shell_first": shell_first}),
    );

    let mut term: Term = Terminal::new(CrosstermBackend::new(io::stdout()))?;
    let mut state = "BOOT";
    let mut owns_terminal = false;
    let mut frames: u64 = 0;
    // What the host is told at its start, when the shell is there first.
    let mut host_env: Vec<(&str, String)> = Vec::new();
    let start_log =
        env::var("HANDOFF_START_LOG").unwrap_or_else(|_| format!("{}.host-start.log", log.path));
    // The host's own output is in that log and not on the terminal: shell
    // first, and no control run has taken the log away.
    let host_quiet = shell_first && !env::var("HANDOFF_START_LOG").is_ok_and(|v| v.is_empty());
    if shell_first {
        // The host must get the Ctrl+C signal this shell sends to stop a
        // start. An inherited "ignore Ctrl+C" would reach the host too.
        unsafe {
            SetConsoleCtrlHandler(None, 0);
        }
        take_terminal(&mut term)?;
        owns_terminal = true;
        state = "STARTING";
        draw_starting(&mut term, &mut frames, state, 0.0, 0)?;
        let first_frame_ms = t_run.elapsed().as_secs_f64() * 1000.0;
        let (set_in, set_out) = console_modes();
        log.write(json!({"kind": "took_terminal", "reason": "start",
            "seen_in": orig_in, "seen_out": orig_out, "set_in": set_in, "set_out": set_out,
            "size": [width, height], "cycles": 0, "first_frame_ms": first_frame_ms}));
        if !env::var("HANDOFF_ASK_TERMINAL").is_ok_and(|v| v == "0") {
            let timeout_ms = env::var("HANDOFF_ASK_TIMEOUT_MS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(1000);
            let answer = ask_terminal(Duration::from_millis(timeout_ms));
            let asked_at = Instant::now();
            // A terminal that does not know a question prints part of it.
            term.clear()?;
            let clear_ms = asked_at.elapsed().as_secs_f64() * 1000.0;
            draw_starting(&mut term, &mut frames, state, 0.0, 0)?;
            let redraw_ms = asked_at.elapsed().as_secs_f64() * 1000.0;
            log.write(json!({"kind": "term_asked", "answered": answer.answered,
                "clear_ms": clear_ms, "redraw_ms": redraw_ms,
                "sixel": answer.sixel, "tgp": answer.tgp,
                "cell": answer.cell.map(|(w, h)| vec![w, h]),
                "took_ms": answer.took_ms, "typed": answer.typed,
                "ctrl_c_typed": answer.ctrl_c_typed}));
            let flag = |on: bool| if on { "1" } else { "0" }.to_string();
            host_env.push(("HANDOFF_TERM_ANSWERED", flag(answer.answered)));
            host_env.push(("HANDOFF_TERM_SIXEL", flag(answer.sixel)));
            host_env.push(("HANDOFF_TERM_TGP", flag(answer.tgp)));
            host_env.push((
                "HANDOFF_TERM_CELL",
                answer
                    .cell
                    .map_or(String::new(), |(w, h)| format!("{w}x{h}")),
            ));
            if answer.ctrl_c_typed {
                // Typed while the terminal was being asked: no host to stop yet.
                release_terminal(&mut term, between_in)?;
                restore_start_state(false);
                let (mode_in, mode_out) = console_modes();
                log.write(json!({"kind": "exit", "modes": [mode_in, mode_out],
                    "code": EXIT_CTRL_C_AT_BOOT, "host_code": null,
                    "restored_from": state, "stopped_at_start": true,
                    "host_started": false, "ctrl_c_signals": 0}));
                return Ok(EXIT_CTRL_C_AT_BOOT);
            }
        }
        host_env.push(("HANDOFF_TERM_SIZE", format!("{width}x{height}")));
        // The host puts the terminal back itself if this shell is lost. It
        // cannot read the session's start state any more: the console is in
        // this shell's raw mode before the host exists.
        host_env.push(("HANDOFF_TERM_START_MODES", format!("{orig_in},{orig_out}")));
        if env::var_os("HANDOFF_START_HIDDEN").is_none() {
            host_env.push(("HANDOFF_START_HIDDEN", "1".to_string()));
        }
        if env::var_os("HANDOFF_START_LOG").is_none() {
            let _ = std::fs::remove_file(&start_log);
            host_env.push(("HANDOFF_START_LOG", start_log.clone()));
        }
    }

    let t_spawn = now_ns();
    let spawned = Instant::now();
    let mut command = Command::new(&child_cmd[0]);
    command
        .args(&child_cmd[1..])
        .env("HANDOFF_ADDR", format!("127.0.0.1:{port}"))
        .env("HANDOFF_TOKEN", &secret)
        .env("HANDOFF_SHELL_PID", std::process::id().to_string());
    for (name, value) in &host_env {
        command.env(name, value);
    }
    let mut child = command.spawn()?;

    listener.set_nonblocking(true)?;
    let accept_deadline = Instant::now() + Duration::from_secs(180);
    let mut writer: Option<TcpStream> = None;
    let mut rx: Option<Receiver<Msg>> = None;
    // The shell that draws first reads keys and draws while it waits for the
    // host, in the loop below. The other one waits here, with nothing on screen.
    if !shell_first {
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
        writer = Some(stream.try_clone()?);
        rx = Some(spawn_reader(stream));
    }

    let boot_exit_wait = Duration::from_secs_f64(
        env::var("HANDOFF_BOOT_EXIT_WAIT_S")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(BOOT_EXIT_WAIT_S)
            .max(0.0),
    );
    // A start that is being stopped: since when, and how it went.
    let mut stopping: Option<Instant> = None;
    let mut stop_signals: u64 = 0;
    let mut killed_at_start = false;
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
    let mut t_show_sent: i64 = 0;
    let mut cycles: u64 = 0;
    let mut frozen_logged = false;
    let mut last_stats = Instant::now();
    let mut last_frame = Instant::now() - Duration::from_secs(1);
    let mut quitting_at: Option<Instant> = None;
    let mut exit_code = 0;
    let mut channel_closed = false;
    let mut ctrl_c_logged: u64 = 0;
    // A crash of the host's UI: what was raised, and when the shell heard.
    let mut ui_crash: Option<String> = None;
    let mut ui_crash_at: Option<Instant> = None;
    // Textual has just said it wrote its last to the terminal.
    let mut ui_stopped = false;
    // The shell shows the crash while the host shuts down: since when.
    let mut ending: Option<Instant> = None;
    let mut end_signals: u64 = 0;
    let mut killed_after_crash = false;
    // The channel has closed and the shell goes on (see ENDING).
    let mut channel_done = false;

    loop {
        // -- the host connects when its UI is up (shell first: not before)
        if rx.is_none() && !channel_done {
            match listener.accept() {
                Ok((stream, _)) => {
                    stream.set_nonblocking(false)?;
                    stream.set_nodelay(true)?;
                    writer = Some(stream.try_clone()?);
                    rx = Some(spawn_reader(stream));
                    log.write(json!({"kind": "host_connected",
                        "after_ms": spawned.elapsed().as_secs_f64() * 1000.0}));
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    if Instant::now() > accept_deadline {
                        return Ok(end_at_boot(&mut child, &log, "child_never_connected", 3));
                    }
                }
                Err(error) => return Err(error),
            }
        }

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
            if state == "STARTING" {
                // Sent by another program. The host answers it by its own
                // rule; the shell waits for that, as for its own.
                state = "STOPPING";
                stopping = Some(Instant::now());
                log.write(json!({"kind": "stop_at_start", "why": "signal"}));
            }
        }

        // -- messages from the child
        while let Some(receiver) = rx.as_ref() {
            let message = match receiver.try_recv() {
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
                    if state == "STOPPING" {
                        // The host got this far on its way out.
                        log.write(json!({"kind": "hidden_while_stopping"}));
                        continue;
                    }
                    let t_seen = now_ns();
                    let (seen_in, seen_out) = console_modes();
                    // Shell first: it has held the terminal since its start.
                    let held_since_start = owns_terminal;
                    if !held_since_start {
                        take_terminal(&mut term)?;
                        owns_terminal = true;
                    }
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
                    if held_since_start {
                        log.write(json!({"kind": "host_attached",
                            "after_ms": spawned.elapsed().as_secs_f64() * 1000.0,
                            "modes": [seen_in, seen_out], "frames": frames, "keys": keys}));
                    } else {
                        log.write(json!({"kind": "took_terminal", "reason": message["reason"],
                            "seen_in": seen_in, "seen_out": seen_out, "set_in": set_in,
                            "set_out": set_out, "size": [width, height], "cycles": cycles}));
                    }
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
                "prepared" => {
                    // A host that started hidden has laid out and rendered
                    // its first screen, with every write dropped: its first
                    // show is a repaint from here on.
                    log.write(json!({"kind": "host_prepared", "state": state,
                        "after_ms": spawned.elapsed().as_secs_f64() * 1000.0,
                        "ended": message["ended"], "ms": message["ms"],
                        "frames": message["frames"]}));
                }
                "ui_crashed" => {
                    // Textual prints the error when it has shut down. After a
                    // quiet start that print is in the host's log, and the
                    // host's entry point may still end with code 0: this
                    // message is how the shell knows.
                    if ui_crash.is_none() {
                        ui_crash = Some(message["error"].as_str().unwrap_or("unknown").to_string());
                        ui_crash_at = Some(Instant::now());
                    }
                    log.write(json!({"kind": "ui_crashed", "state": state,
                        "error": message["error"], "suspended": message["suspended"],
                        "never_shown": message["never_shown"]}));
                }
                "ui_stopped" => {
                    ui_stopped = true;
                    let (seen_in, seen_out) = console_modes();
                    log.write(json!({"kind": "ui_stopped", "state": state,
                        "ms_after_crash": message["ms_after_crash"],
                        "modes": [seen_in, seen_out]}));
                }
                "report" => {
                    let mut record = message.clone();
                    record["kind"] = json!("child_report");
                    log.write(record);
                }
                _ => {}
            }
        }
        // -- after a crash of the host's UI: show it while the host shuts down
        if ui_crash.is_some() && host_quiet {
            // The shell may draw if it holds the terminal already (the host
            // was hidden), or once Textual has stopped, or once the host's
            // loop is gone. Textual's stop resets the console's input mode
            // even when it was hidden, so the terminal is taken again then.
            if (ending.is_none() && (owns_terminal || ui_stopped || channel_closed)) || ui_stopped {
                let (seen_in, seen_out) = console_modes();
                let took = !owns_terminal;
                take_terminal(&mut term)?;
                owns_terminal = true;
                let (set_in, set_out) = console_modes();
                let after_ms = ui_crash_at.map(|at| at.elapsed().as_secs_f64() * 1000.0);
                if ending.is_none() {
                    ending = Some(Instant::now());
                    late_keys.clear();
                    log.write(
                        json!({"kind": "ending", "from": state, "took_terminal": took,
                        "ui_stopped": ui_stopped, "channel_closed": channel_closed,
                        "ms_after_crash_heard": after_ms,
                        "seen": [seen_in, seen_out], "set": [set_in, set_out]}),
                    );
                    state = "ENDING";
                } else {
                    log.write(
                        json!({"kind": "ending_retaken", "ms_after_crash_heard": after_ms,
                        "seen": [seen_in, seen_out], "set": [set_in, set_out]}),
                    );
                }
                ui_stopped = false;
                draw_ending(
                    &mut term,
                    &mut frames,
                    ui_crash.as_deref().unwrap_or(""),
                    ending.map_or(0.0, |at| at.elapsed().as_secs_f64()),
                    keys,
                )?;
                last_frame = Instant::now();
            }
        }
        if channel_closed && !channel_done {
            log.write(json!({"kind": "channel_closed", "state": state}));
            if ending.is_none() {
                break;
            }
            // The host's UI is gone and its process is finishing. The shell
            // goes on drawing and reading until that process has ended.
            channel_done = true;
            rx = None;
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
        if (matches!(state, "SHELL" | "STARTING" | "STOPPING") && quitting_at.is_none())
            || state == "ENDING"
        {
            let mut to_legacy = false;
            let mut quit = false;
            let mut stop_key = false;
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
                            let ctrl_c = key.code == KeyCode::Char('c')
                                && key.modifiers.contains(KeyModifiers::CONTROL);
                            if state == "SHELL" {
                                match key.code {
                                    KeyCode::Char('l') => to_legacy = true,
                                    KeyCode::Char('q') => quit = true,
                                    _ => {}
                                }
                            } else if ctrl_c
                                || (state == "STARTING" && key.code == KeyCode::Char('q'))
                            {
                                stop_key = true;
                            }
                        }
                        Event::Key(_) => {}
                        Event::Mouse(_) => mouse += 1,
                        Event::Resize(_, _) => resize += 1,
                        _ => other += 1,
                    }
                    // After the handoff key, leave every later event in the
                    // console's buffer: it belongs to the legacy UI now.
                    if to_legacy || quit || stop_key || !event::poll(Duration::ZERO)? {
                        break;
                    }
                }
            }
            if stop_key && state == "ENDING" {
                // The host is shutting down after a crash of its UI. A Ctrl+C
                // signal is answered by its own rule: a second one ends it at
                // once.
                let sent = unsafe { GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0) } != 0;
                end_signals += 1;
                log.write(json!({"kind": "end_signal", "signal_sent": sent,
                    "signals_sent": end_signals,
                    "s_since_ending": ending.map(|at| at.elapsed().as_secs_f64())}));
            } else if stop_key {
                // The host has no channel yet: a Ctrl+C signal is the one way
                // to ask it to end, and it answers by its own rule (a second
                // one ends it at once). The shell waits for its exit.
                let sent = unsafe { GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0) } != 0;
                stop_signals += 1;
                if state == "STARTING" {
                    state = "STOPPING";
                    stopping = Some(Instant::now());
                }
                log.write(json!({"kind": "stop_at_start", "why": "key",
                    "signal_sent": sent, "signals_sent": stop_signals}));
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
                if let Some(writer) = writer.as_mut() {
                    writer.write_all(format!("{command}\n").as_bytes())?;
                }
            } else if quit {
                quitting_at = Some(Instant::now());
                log.write(json!({"kind": "quit_requested", "state": state,
                    "late_keys_discarded": late_keys.len()}));
                late_keys.clear();
                if let Some(writer) = writer.as_mut() {
                    writer.write_all(b"{\"cmd\":\"quit\"}\n")?;
                }
            } else if last_frame.elapsed() > Duration::from_millis(100) && state == "ENDING" {
                last_frame = Instant::now();
                draw_ending(
                    &mut term,
                    &mut frames,
                    ui_crash.as_deref().unwrap_or(""),
                    ending.map_or(0.0, |at| at.elapsed().as_secs_f64()),
                    keys,
                )?;
            } else if last_frame.elapsed() > Duration::from_millis(100) && state != "SHELL" {
                last_frame = Instant::now();
                draw_starting(
                    &mut term,
                    &mut frames,
                    state,
                    spawned.elapsed().as_secs_f64(),
                    keys,
                )?;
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

        if let Some(started) = stopping {
            if started.elapsed() > boot_exit_wait && !killed_at_start {
                log.write(json!({"kind": "stop_wait_over",
                    "waited_s": started.elapsed().as_secs_f64()}));
                let _ = child.kill();
                killed_at_start = true;
            }
        }
        if let Some(at) = ui_crash_at {
            // The host shuts down by its own rule after a crash; the shell
            // waits as long as the application's bound allows.
            if at.elapsed() > boot_exit_wait && !killed_after_crash {
                log.write(json!({"kind": "end_wait_over",
                    "waited_s": at.elapsed().as_secs_f64()}));
                let _ = child.kill();
                killed_after_crash = true;
            }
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

    // A start that is being stopped, and a host that shuts down after a crash
    // of its UI, have the application's bound, not 10 s.
    let grace = stopping
        .or(ui_crash_at)
        .map_or(Duration::from_secs(10), |started| {
            boot_exit_wait
                .saturating_sub(started.elapsed())
                .max(Duration::from_secs(10))
        });
    let deadline = Instant::now() + grace;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            killed_at_start = stopping.is_some();
            killed_after_crash = killed_after_crash || ui_crash.is_some();
            exit_code = 4;
            break None;
        }
        thread::sleep(Duration::from_millis(5));
    };
    let stop_waited_ms = stopping.map(|started| started.elapsed().as_secs_f64() * 1000.0);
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
    let stopped_at_start = stopping.is_some();
    // Shell first: the host ended before its UI was up, and nobody asked.
    let failed_at_start = state == "STARTING";
    if stopped_at_start {
        exit_code = EXIT_CTRL_C_AT_BOOT;
    } else if exit_code == 0 {
        // The shell had no failure of its own: report the host's exit code.
        exit_code = host_code.unwrap_or(1);
        if failed_at_start && exit_code == 0 {
            exit_code = 3;
        } else if ui_crash.is_some() && exit_code == 0 {
            exit_code = 1; // the host's entry point did not pass the crash on
        }
    }
    let host_code_text = host_code.map_or("unknown".to_string(), |code| code.to_string());
    // A Ctrl+C signal is the host's to answer (its own rule: a bounded exit).
    // When the host ends after one, say so: its exit code may well be 0.
    let signals = CTRL_C_SIGNALS.load(Ordering::Relaxed);
    if stopped_at_start {
        eprintln!(
            "shell-rs: the start was stopped; the host {} (exit code {host_code_text}). The terminal was put back.",
            if killed_at_start {
                "did not end in time and was ended"
            } else {
                "ended on its own"
            },
        );
    } else if let Some(error) = ui_crash.as_ref() {
        // The host's UI crashed and said so. Textual printed the traceback
        // where the host's output goes: with a quiet host that is its log,
        // and the shell shows the end of it. Otherwise Textual printed it on
        // this terminal itself.
        eprintln!("shell-rs: the application's UI crashed: {error}");
        eprintln!(
            "shell-rs: the host {} (exit code {host_code_text}). The terminal was put back.",
            if killed_after_crash {
                "did not end in time and was ended"
            } else if end_signals > 0 {
                "then ended after Ctrl+C"
            } else {
                "then ended on its own"
            },
        );
        let text = if host_quiet {
            std::fs::read_to_string(&start_log).unwrap_or_default()
        } else {
            String::new()
        };
        let lines: Vec<&str> = text
            .lines()
            .filter(|line| !line.trim().is_empty())
            .collect();
        let tail = &lines[lines.len().saturating_sub(12)..];
        if !tail.is_empty() {
            eprintln!("shell-rs: the last lines of the host's log ({start_log}):");
        }
        for line in tail {
            eprintln!("  | {line}");
        }
        log.write(
            json!({"kind": "ui_crash_shown", "error": error, "code": host_code,
            "host_quiet": host_quiet, "lines_shown": tail.len(),
            "lines_in_start_log": lines.len(), "killed": killed_after_crash,
            "ending_screen_s": ending.map(|at| at.elapsed().as_secs_f64()),
            "end_signals_sent": end_signals}),
        );
    } else if failed_at_start || (shell_first && !asked && signals == 0 && exit_code != 0) {
        // The host has no terminal to print to (ADR-385 Q8): what it wrote
        // on its way out is in its log, and the shell shows the end of it.
        let text = std::fs::read_to_string(&start_log).unwrap_or_default();
        let lines: Vec<&str> = text
            .lines()
            .filter(|line| !line.trim().is_empty())
            .collect();
        let tail = &lines[lines.len().saturating_sub(12)..];
        eprintln!(
            "shell-rs: the host ended {} (exit code {host_code_text}). The terminal was put back. Its last lines:",
            if failed_at_start {
                "while it was starting"
            } else {
                "on its own"
            },
        );
        for line in tail {
            eprintln!("  | {line}");
        }
        log.write(
            json!({"kind": "host_last_lines_shown", "at_start": failed_at_start,
            "code": host_code, "lines_shown": tail.len(), "lines_in_start_log": lines.len()}),
        );
    } else if exit_code != 0 || (signals > 0 && !asked) {
        eprintln!(
            "shell-rs: the host ended {} (exit code {}){}. The terminal was put back.",
            if asked { "after a quit" } else { "on its own" },
            host_code_text,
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
        "stopped_at_start": stopped_at_start, "failed_at_start": failed_at_start,
        "host_left_by_itself": stopped_at_start.then_some(!killed_at_start),
        "waited_ms": stop_waited_ms, "stop_signals_sent": stop_signals,
        "keys": keys, "keys_by_state": keys_by_state,
        "ui_crash": ui_crash, "ending_screen": ending.is_some(),
        "end_signals_sent": end_signals, "killed_after_crash": killed_after_crash,
        "ctrl_c_signals": CTRL_C_SIGNALS.load(Ordering::Relaxed)}),
    );
    Ok(exit_code)
}

/// The frame after a crash of the host's UI, while the host shuts down.
fn draw_ending(
    term: &mut Term,
    frames: &mut u64,
    error: &str,
    seconds: f64,
    keys: u64,
) -> io::Result<()> {
    *frames += 1;
    let frame_no = *frames;
    term.draw(|frame| {
        let area = frame.area();
        let lines = vec![
            Line::from(format!(
                "SHELL-STUB ratatui frame={frame_no} state=ENDING size={}x{}",
                area.width, area.height
            )),
            Line::from(format!("the application's UI crashed: {error}")),
            Line::from(format!("host shutting down for {seconds:.1} s")),
            Line::from(format!("shell keys={keys}")),
            Line::from("keys: Ctrl+C = ask the host to end now (twice: at once)"),
        ];
        frame.render_widget(Paragraph::new(lines), area);
    })?;
    Ok(())
}

/// The frame while the host starts, or while a stopped start ends.
fn draw_starting(
    term: &mut Term,
    frames: &mut u64,
    state: &str,
    seconds: f64,
    keys: u64,
) -> io::Result<()> {
    *frames += 1;
    let frame_no = *frames;
    term.draw(|frame| {
        let area = frame.area();
        let doing = if state == "STOPPING" {
            "stopping"
        } else {
            "starting"
        };
        let lines = vec![
            Line::from(format!(
                "SHELL-STUB ratatui frame={frame_no} state={state} size={}x{}",
                area.width, area.height
            )),
            Line::from(format!("host {doing} for {seconds:.1} s")),
            Line::from(format!("shell keys={keys}")),
            Line::from("keys: q or Ctrl+C = stop the start"),
        ];
        frame.render_widget(Paragraph::new(lines), area);
    })?;
    Ok(())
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
                "child tick n={} suspended={} writer_queue={} dropped={} first_screen={}",
                tick["n"],
                tick["suspended"],
                tick["writer_queue"],
                tick["dropped_writes"],
                tick["first_screen"].as_str().unwrap_or("-")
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
