//! Minimal ratatui Console view for the terminal-handoff spike (Windows).
//!
//! It owns the terminal for the whole session, starts a Python host on a
//! loopback channel, and draws the streamed reply that the host's engine
//! sends. No Textual application runs.
//!
//! The view is deliberately small: a session rail, a transcript of plain
//! wrapped text, a composer and a status line. It parses no Markdown and has
//! no tool cards, so what it costs is a lower bound for a real Console view.
//!
//! Usage: console <client_log> -- <host command...>
//!
//! Keys: text goes to the composer, Enter sends it, Ctrl+Q quits.

use std::{
    collections::hash_map::RandomState,
    env,
    fs::{File, OpenOptions},
    hash::{BuildHasher, Hasher},
    io::{self, Read, Write},
    net::{TcpListener, TcpStream},
    process::{Command, Stdio},
    sync::mpsc::{self, RecvTimeoutError, Sender},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use ratatui::{
    backend::CrosstermBackend,
    crossterm::{
        event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
        execute,
        terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
    },
    layout::{Constraint, Layout},
    style::{Modifier, Style},
    text::Line,
    widgets::{Block, Paragraph},
    Terminal,
};
use serde_json::{json, Value};

type Term = Terminal<CrosstermBackend<io::Stdout>>;

/// At most one frame in this long, however fast the host sends.
const FRAME: Duration = Duration::from_millis(16);
const MAX_FRAME_BYTES: usize = 1024 * 1024;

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

enum Ev {
    Host(Value),
    HostClosed,
    Term(Event),
}

/// Frames from the host: a 4-byte big-endian length, then a JSON body.
fn read_host(mut stream: TcpStream, tx: Sender<Ev>) {
    thread::spawn(move || {
        loop {
            let mut header = [0u8; 4];
            if stream.read_exact(&mut header).is_err() {
                break;
            }
            let size = u32::from_be_bytes(header) as usize;
            if size > MAX_FRAME_BYTES {
                break;
            }
            let mut body = vec![0u8; size];
            if stream.read_exact(&mut body).is_err() {
                break;
            }
            let Ok(value) = serde_json::from_slice::<Value>(&body) else {
                break;
            };
            if tx.send(Ev::Host(value)).is_err() {
                return;
            }
        }
        let _ = tx.send(Ev::HostClosed);
    });
}

fn read_terminal(tx: Sender<Ev>) {
    thread::spawn(move || {
        while let Ok(input) = event::read() {
            if tx.send(Ev::Term(input)).is_err() {
                return;
            }
        }
    });
}

fn send_frame(writer: &mut TcpStream, message: &Value) -> io::Result<()> {
    let body = serde_json::to_vec(message)?;
    let mut out = Vec::with_capacity(body.len() + 4);
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(&body);
    writer.write_all(&out)
}

struct Message {
    who: &'static str,
    id: String,
    text: String,
}

struct App {
    messages: Vec<Message>,
    input: String,
    status: &'static str,
    session: String,
    deltas: u64,
    chars: u64,
    turn_chars: u64,
    turn_started: Option<Instant>,
    rate: f64,
}

impl App {
    /// Put a delta into the reply it belongs to; offsets count code points.
    fn apply_delta(&mut self, id: &str, offset: usize, text: &str) {
        let index = match self
            .messages
            .iter()
            .rposition(|m| m.who == "Assistant" && m.id == id)
        {
            Some(index) => index,
            None => {
                self.messages.push(Message {
                    who: "Assistant",
                    id: id.to_string(),
                    text: String::new(),
                });
                self.messages.len() - 1
            }
        };
        let target = &mut self.messages[index].text;
        if let Some((cut, _)) = target.char_indices().nth(offset) {
            target.truncate(cut);
        }
        target.push_str(text);
        let count = text.chars().count() as u64;
        self.deltas += 1;
        self.chars += count;
        self.turn_chars += count;
        if let Some(started) = self.turn_started {
            let seconds = started.elapsed().as_secs_f64();
            if seconds > 0.2 {
                self.rate = self.turn_chars as f64 / seconds;
            }
        }
    }

    /// The whole transcript, wrapped again for every frame.
    fn transcript(&self, width: usize) -> Vec<Line<'static>> {
        let bold = Style::new().add_modifier(Modifier::BOLD);
        let mut lines = Vec::new();
        for message in &self.messages {
            lines.push(Line::from(message.who).style(bold));
            wrap(&message.text, width.max(1), &mut lines);
            lines.push(Line::default());
        }
        lines
    }
}

fn wrap(text: &str, width: usize, out: &mut Vec<Line<'static>>) {
    for paragraph in text.split('\n') {
        if paragraph.trim().is_empty() {
            out.push(Line::default());
            continue;
        }
        let mut line = String::new();
        let mut used = 0usize;
        for word in paragraph.split(' ').filter(|word| !word.is_empty()) {
            let mut rest: Vec<char> = word.chars().collect();
            // A word wider than the pane is cut; the stand-in sends none.
            while rest.len() > width {
                if used > 0 {
                    out.push(Line::from(std::mem::take(&mut line)));
                }
                out.push(Line::from(rest.drain(..width).collect::<String>()));
                used = 0;
            }
            if used > 0 && used + 1 + rest.len() > width {
                out.push(Line::from(std::mem::take(&mut line)));
                used = 0;
            }
            if used > 0 {
                line.push(' ');
                used += 1;
            }
            used += rest.len();
            line.extend(rest);
        }
        if used > 0 {
            out.push(Line::from(line));
        }
    }
}

fn draw(term: &mut Term, app: &App) -> io::Result<()> {
    term.draw(|frame| {
        let [body, composer, status] = Layout::vertical([
            Constraint::Min(3),
            Constraint::Length(3),
            Constraint::Length(1),
        ])
        .areas(frame.area());
        let [rail, main] =
            Layout::horizontal([Constraint::Length(30), Constraint::Min(20)]).areas(body);

        let rail_lines = vec![
            Line::from(format!("> {}", app.session)),
            Line::default(),
            Line::from("Provider  llama.cpp"),
            Line::from("Model     stub-model"),
            Line::default(),
            Line::from(format!("Messages  {}", app.messages.len())),
        ];
        frame.render_widget(
            Paragraph::new(rail_lines).block(Block::bordered().title("Sessions")),
            rail,
        );

        let lines = app.transcript(main.width.saturating_sub(2) as usize);
        let visible = main.height.saturating_sub(2) as usize;
        let start = lines.len().saturating_sub(visible);
        frame.render_widget(
            Paragraph::new(lines[start..].to_vec()).block(Block::bordered().title("Console")),
            main,
        );

        frame.render_widget(
            Paragraph::new(app.input.as_str()).block(Block::bordered().title("Composer")),
            composer,
        );
        let typed = (app.input.chars().count() as u16).min(composer.width.saturating_sub(3));
        frame.set_cursor_position((composer.x + 1 + typed, composer.y + 1));

        frame.render_widget(
            Paragraph::new(format!(
                "RATATUI-CONSOLE {} | {} chars | {:.0} chars/s | {} deltas | Enter sends, Ctrl+Q quits",
                app.status, app.chars, app.rate, app.deltas
            )),
            status,
        );
    })?;
    Ok(())
}

fn main() {
    let code = match run() {
        Ok(code) => code,
        Err(error) => {
            let _ = execute!(io::stdout(), LeaveAlternateScreen);
            let _ = disable_raw_mode();
            eprintln!("console failed: {error}");
            5
        }
    };
    println!("CONSOLE-RS-EXITED");
    std::process::exit(code);
}

fn run() -> io::Result<i32> {
    let args: Vec<String> = env::args().collect();
    let separator = args
        .iter()
        .position(|a| a == "--")
        .filter(|at| *at >= 2 && args.len() > at + 1)
        .ok_or_else(|| io::Error::other("usage: console <log> -- <host command...>"))?;
    let log = Log {
        path: args[1].clone(),
    };
    let host_cmd = &args[separator + 1..];

    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    listener.set_nonblocking(true)?;
    let secret = token();

    // The host shares this console but must not read or write it.
    let output = File::create(format!("{}.host-output.txt", log.path))?;
    let t_spawn = now_ns();
    let mut child = Command::new(&host_cmd[0])
        .args(&host_cmd[1..])
        .env("HANDOFF_ADDR", format!("127.0.0.1:{port}"))
        .env("HANDOFF_TOKEN", &secret)
        .stdin(Stdio::null())
        .stdout(Stdio::from(output.try_clone()?))
        .stderr(Stdio::from(output))
        .spawn()?;

    enable_raw_mode()?;
    execute!(io::stdout(), EnterAlternateScreen)?;
    let mut term: Term = Terminal::new(CrosstermBackend::new(io::stdout()))?;
    term.clear()?;
    let size = term.size()?;
    log.write(
        json!({"kind": "start", "client": "ratatui", "pid": std::process::id(),
        "size": [size.width, size.height]}),
    );

    let (tx, rx) = mpsc::channel();
    read_terminal(tx.clone());

    let mut app = App {
        messages: Vec::new(),
        input: String::new(),
        status: "starting host",
        session: String::from("(no session)"),
        deltas: 0,
        chars: 0,
        turn_chars: 0,
        turn_started: None,
        rate: 0.0,
    };
    let mut writer: Option<TcpStream> = None;
    let mut ready = false;
    let mut dirty = true;
    let mut last_frame = Instant::now() - FRAME;
    let mut last_stats = Instant::now();
    let (mut frames, mut draw_us_total, mut draw_us_max) = (0u64, 0u64, 0u64);
    let (mut keys, mut host_frames) = (0u64, 0u64);
    let (mut lag_ms_total, mut lag_ms_max) = (0.0f64, 0.0f64);
    let mut command_id = 0u64;
    let mut t_enter: i64 = 0;
    let mut turn_deltas = 0u64;
    let mut first_delta: Option<(i64, usize, String)> = None;
    let mut first_words_host: Option<i64> = None;
    let mut turn_has_words = false;
    // Deltas received but not on a drawn frame yet, by the host's send time.
    let mut waiting_deltas: Vec<i64> = Vec::new();
    let (mut shown_ms_total, mut shown_ms_max) = (0.0f64, 0.0f64);
    let mut done_host: Option<i64> = None;
    let mut quitting_at: Option<Instant> = None;
    let mut exit_code = 0;

    loop {
        if writer.is_none() {
            match listener.accept() {
                Ok((stream, _)) => {
                    stream.set_nonblocking(false)?;
                    stream.set_nodelay(true)?;
                    read_host(stream.try_clone()?, tx.clone());
                    writer = Some(stream);
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
                Err(error) => return Err(error),
            }
        }

        let wait = if dirty {
            FRAME.saturating_sub(last_frame.elapsed())
        } else if writer.is_none() {
            Duration::from_millis(20)
        } else {
            Duration::from_millis(100)
        };
        let mut next = match rx.recv_timeout(wait) {
            Ok(first) => Some(first),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => Some(Ev::HostClosed),
        };
        let mut closed = false;
        while let Some(received) = next.take() {
            match received {
                Ev::HostClosed => closed = true,
                Ev::Host(message) => {
                    host_frames += 1;
                    let t_host = message["t"].as_i64().unwrap_or(0);
                    let lag = ms(t_host, now_ns());
                    lag_ms_total += lag;
                    lag_ms_max = lag_ms_max.max(lag);
                    match message["type"].as_str().unwrap_or("") {
                        "hello" => {
                            let ok = message["token"].as_str() == Some(secret.as_str());
                            log.write(json!({"kind": "hello", "ok": ok,
                                "boot_ms": ms(t_spawn, now_ns()), "pid": message["pid"],
                                "app": message["app"]}));
                            if !ok {
                                let _ = child.kill();
                                closed = true;
                                exit_code = 3;
                            }
                        }
                        "ready" => {
                            ready = true;
                            app.status = "ready";
                            app.session = String::from("ratatui client");
                            log.write(json!({"kind": "ready", "boot_ms": ms(t_spawn, now_ns()),
                                "delta_interval": message["delta_interval"]}));
                        }
                        "receipt" => {
                            log.write(json!({"kind": "receipt", "id": message["id"],
                                "ok": message["ok"], "reason": message["reason"],
                                "ms": ms(t_enter, now_ns())}));
                            if message["ok"].as_bool() != Some(true) {
                                app.status = "refused";
                            }
                        }
                        "run_started" => {
                            app.status = "streaming";
                        }
                        "delta" => {
                            let payload = &message["payload"];
                            let id = match payload["message_id"].as_str() {
                                Some(id) => id.to_string(),
                                None => payload["message_id"].to_string(),
                            };
                            let text = payload["text"].as_str().unwrap_or("");
                            app.apply_delta(
                                &id,
                                payload["offset"].as_u64().unwrap_or(0) as usize,
                                text,
                            );
                            app.status = "streaming";
                            waiting_deltas.push(t_host);
                            if turn_deltas == 0 {
                                let preview = text.chars().take(12).collect();
                                first_delta = Some((t_host, text.chars().count(), preview));
                            }
                            // The engine's first delta can be a one-character placeholder.
                            if !turn_has_words && text.trim().chars().count() > 1 {
                                turn_has_words = true;
                                first_words_host = Some(t_host);
                            }
                            turn_deltas += 1;
                        }
                        "run_completed" | "run_failed" => {
                            app.status = if message["type"] == "run_completed" {
                                "done"
                            } else {
                                "failed"
                            };
                            done_host = Some(t_host);
                            log.write(json!({"kind": "run_end", "type": message["type"],
                                "payload": message["payload"], "t_host": t_host,
                                "turn_deltas": turn_deltas}));
                        }
                        _ => {}
                    }
                    dirty = true;
                }
                Ev::Term(Event::Key(key)) if key.kind == KeyEventKind::Press => {
                    keys += 1;
                    let control = key.modifiers.contains(KeyModifiers::CONTROL);
                    match key.code {
                        KeyCode::Char('q') if control => {
                            if quitting_at.is_none() {
                                quitting_at = Some(Instant::now());
                                app.status = "quitting";
                                log.write(json!({"kind": "quit_requested"}));
                                match writer.as_mut() {
                                    Some(writer) => {
                                        send_frame(writer, &json!({"v": 1, "type": "quit"}))?
                                    }
                                    None => {
                                        let _ = child.kill();
                                    }
                                }
                            }
                        }
                        KeyCode::Enter => {
                            let idle =
                                matches!(app.status, "ready" | "done" | "failed" | "refused");
                            if let (true, true, false, Some(writer)) =
                                (ready, idle, app.input.trim().is_empty(), writer.as_mut())
                            {
                                command_id += 1;
                                let text = std::mem::take(&mut app.input);
                                t_enter = now_ns();
                                send_frame(
                                    writer,
                                    &json!({"v": 1, "type": "send", "id": command_id, "text": text}),
                                )?;
                                log.write(json!({"kind": "enter", "id": command_id,
                                    "chars": text.chars().count()}));
                                app.messages.push(Message {
                                    who: "You",
                                    id: String::new(),
                                    text,
                                });
                                app.status = "sending";
                                app.turn_chars = 0;
                                app.rate = 0.0;
                                app.turn_started = Some(Instant::now());
                                turn_deltas = 0;
                                turn_has_words = false;
                            }
                        }
                        KeyCode::Backspace => {
                            app.input.pop();
                        }
                        KeyCode::Char(typed) if !control => app.input.push(typed),
                        _ => {}
                    }
                    dirty = true;
                }
                Ev::Term(Event::Resize(_, _)) => dirty = true,
                Ev::Term(_) => {}
            }
            next = rx.try_recv().ok();
        }
        if closed {
            log.write(json!({"kind": "channel_closed", "status": app.status}));
            break;
        }

        if dirty && last_frame.elapsed() >= FRAME {
            let started = Instant::now();
            draw(&mut term, &app)?;
            let took = started.elapsed().as_micros() as u64;
            frames += 1;
            draw_us_total += took;
            draw_us_max = draw_us_max.max(took);
            last_frame = Instant::now();
            dirty = false;
            let drawn = now_ns();
            for t_host in waiting_deltas.drain(..) {
                let shown = ms(t_host, drawn);
                shown_ms_total += shown;
                shown_ms_max = shown_ms_max.max(shown);
            }
            if let Some((t_host, chars, preview)) = first_delta.take() {
                log.write(json!({"kind": "first_delta_drawn", "t_host": t_host,
                    "chars": chars, "preview": preview,
                    "ms_after_host": ms(t_host, drawn),
                    "ms_after_enter": ms(t_enter, drawn)}));
            }
            if let Some(t_host) = first_words_host.take() {
                log.write(json!({"kind": "first_words_drawn", "t_host": t_host,
                    "ms_after_host": ms(t_host, drawn),
                    "ms_after_enter": ms(t_enter, drawn)}));
            }
            if let Some(t_host) = done_host.take() {
                log.write(json!({"kind": "done_drawn", "t_host": t_host,
                    "ms_after_host": ms(t_host, now_ns())}));
            }
        }

        if last_stats.elapsed() > Duration::from_millis(250) {
            last_stats = Instant::now();
            log.write(
                json!({"kind": "stats", "status": app.status, "frames": frames,
                "draw_us_total": draw_us_total, "draw_us_max": draw_us_max, "keys": keys,
                "host_frames": host_frames, "deltas": app.deltas, "chars": app.chars,
                "lag_ms_total": lag_ms_total, "lag_ms_max": lag_ms_max,
                "delta_shown_ms_total": shown_ms_total, "delta_shown_ms_max": shown_ms_max}),
            );
        }

        if let Some(status) = child.try_wait()? {
            log.write(json!({"kind": "child_exited", "code": status.code()}));
            break;
        }
        if let Some(started) = quitting_at {
            if started.elapsed() > Duration::from_secs(20) {
                log.write(json!({"kind": "child_quit_timeout"}));
                let _ = child.kill();
                exit_code = 4;
                break;
            }
        }
    }

    let deadline = Instant::now() + Duration::from_secs(20);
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
    term.show_cursor()?;
    execute!(io::stdout(), LeaveAlternateScreen)?;
    disable_raw_mode()?;
    log.write(json!({"kind": "exit", "code": exit_code,
        "child_code": status.and_then(|s| s.code()), "frames": frames,
        "draw_us_total": draw_us_total, "draw_us_max": draw_us_max, "keys": keys,
        "host_frames": host_frames, "deltas": app.deltas, "chars": app.chars,
        "lag_ms_total": lag_ms_total, "lag_ms_max": lag_ms_max,
                "delta_shown_ms_total": shown_ms_total, "delta_shown_ms_max": shown_ms_max}));
    Ok(exit_code)
}
