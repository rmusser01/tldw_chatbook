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

use std::{
    collections::{hash_map::RandomState, BTreeMap},
    env,
    ffi::c_void,
    fs::OpenOptions,
    hash::{BuildHasher, Hasher},
    io::{self, BufRead, BufReader, Write},
    net::{TcpListener, TcpStream},
    process::Command,
    sync::mpsc::{self, Receiver},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use ratatui::{
    backend::CrosstermBackend,
    crossterm::{
        event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEventKind},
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

/// What `ratatui::restore()` does.
fn release_terminal(term: &mut Term) -> io::Result<()> {
    term.show_cursor()?;
    execute!(io::stdout(), DisableMouseCapture, LeaveAlternateScreen)?;
    disable_raw_mode()?;
    Ok(())
}

fn size() -> (u16, u16) {
    terminal::size().unwrap_or((0, 0))
}

fn main() {
    let code = match run() {
        Ok(code) => code,
        Err(error) => {
            let _ = disable_raw_mode();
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
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let secret = token();
    let (width, height) = size();
    log.write(
        json!({"kind": "start", "shell": "ratatui", "orig_in": orig_in, "orig_out": orig_out,
                     "raw_in": null, "raw_out": null, "size": [width, height]}),
    );

    let t_spawn = now_ns();
    let mut child = Command::new(&child_cmd[0])
        .args(&child_cmd[1..])
        .env("HANDOFF_ADDR", format!("127.0.0.1:{port}"))
        .env("HANDOFF_TOKEN", &secret)
        .spawn()?;

    listener.set_nonblocking(true)?;
    let accept_deadline = Instant::now() + Duration::from_secs(180);
    let stream = loop {
        match listener.accept() {
            Ok((stream, _)) => break stream,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                if child.try_wait()?.is_some() || Instant::now() > accept_deadline {
                    log.write(json!({"kind": "child_never_connected"}));
                    let _ = child.kill();
                    return Ok(3);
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

    loop {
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
                        let _ = child.kill();
                        return Ok(3);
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
                        mouse,
                        resize,
                        cycles,
                    )?;
                    last_frame = Instant::now();
                    let t_frame = now_ns();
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
                        "channel_ms": ms(t_child, t_seen)}),
                    );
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
            if event::poll(Duration::from_millis(10))? {
                loop {
                    match event::read()? {
                        Event::Key(key) if key.kind == KeyEventKind::Press => {
                            keys += 1;
                            *keys_by_state.entry(state).or_insert(0) += 1;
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
                release_terminal(&mut term)?;
                owns_terminal = false;
                log.write(json!({"kind": "released_terminal", "reason": "to_legacy"}));
                t_show_sent = now_ns();
                writer.write_all(b"{\"cmd\":\"show\"}\n")?;
            } else if quit {
                quitting_at = Some(Instant::now());
                log.write(json!({"kind": "quit_requested", "state": state}));
                writer.write_all(b"{\"cmd\":\"quit\"}\n")?;
            } else if last_frame.elapsed() > Duration::from_millis(100) {
                last_frame = Instant::now();
                draw(
                    &mut term,
                    &mut frames,
                    state,
                    &last_tick,
                    keys,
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
                "keys_by_state": keys_by_state, "mouse": mouse, "resize": resize, "other": other,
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
    let (mode_in, mode_out) = console_modes();
    log.write(
        json!({"kind": "after_child_exit", "code": status.and_then(|s| s.code()),
        "modes": [mode_in, mode_out], "owns_terminal": owns_terminal}),
    );
    if owns_terminal {
        release_terminal(&mut term)?;
        log.write(json!({"kind": "released_terminal", "reason": "exit"}));
    }
    let (mode_in, mode_out) = console_modes();
    log.write(json!({"kind": "exit", "modes": [mode_in, mode_out], "code": exit_code}));
    Ok(exit_code)
}

#[allow(clippy::too_many_arguments)]
fn draw(
    term: &mut Term,
    frames: &mut u64,
    state: &str,
    tick: &Value,
    keys: u64,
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
                "shell keys={keys} mouse={mouse} resize={resize} cycles={cycles}"
            )),
            Line::from("keys: l = legacy UI, q = quit"),
        ];
        frame.render_widget(Paragraph::new(lines), area);
    })?;
    Ok(())
}
