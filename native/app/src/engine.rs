//! The engine: Python with the camera, the models, the timer's rules and the page's server
//! (`src/mlcube/web/main.py --app`). It says on which address the page is, and ends when its input
//! is closed, so it never outlives the app, however the app ends.

use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const LAST_WORDS: usize = 8; // lines shown when it stops by itself
const PATIENCE: Duration = Duration::from_secs(8); // to save and let go of the camera

pub enum News {
    /// The page is at this address.
    Ready(String),
    /// It ended by itself; its last lines.
    Stopped(String),
}

pub struct Engine {
    child: Arc<Mutex<Option<Child>>>,
}

/// How the engine is run: the app's own Python, or `FASTQUBES_ENGINE` (a shell command) when
/// working on the app from a checkout.
fn command(resources: &Path) -> Command {
    if let Ok(own) = std::env::var("FASTQUBES_ENGINE") {
        let mut c = Command::new("/bin/sh");
        c.arg("-c").arg(format!("exec {own}"));
        return c;
    }
    let mut c = Command::new(resources.join("engine/bin/python3"));
    // -I: nothing of the user's Python; -B: the app is signed, so nothing is written into it.
    c.args(["-I", "-B", "-m", "mlcube.web.main", "--app"]);
    c.env("FASTQUBES_MODELS", resources.join("models"));
    c
}

impl Engine {
    /// Starts it; `tell` hears when the page is there and when the engine stops by itself.
    pub fn start(resources: &Path, log: &Path, tell: impl Fn(News) + Send + 'static) -> Engine {
        let child = Arc::new(Mutex::new(None));
        let spawned = File::create(log).and_then(|file| {
            command(resources)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(file.try_clone()?)
                .env("PYTHONUNBUFFERED", "1")
                .spawn()
                .map(|c| (c, file))
        });
        let (mut started, mut file) = match spawned {
            Ok(got) => got,
            Err(err) => {
                tell(News::Stopped(format!("The engine could not be started: {err}")));
                return Engine { child };
            }
        };
        let out = started.stdout.take().expect("its output is piped");
        *child.lock().unwrap() = Some(started);
        let (mine, log) = (child.clone(), log.to_path_buf());
        thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                let _ = writeln!(file, "{line}");
                if let Some(url) = line.strip_prefix("page ") {
                    tell(News::Ready(url.trim().to_string()));
                }
            }
            // Still there: nobody asked it to stop.
            if let Some(mut c) = mine.lock().unwrap().take() {
                let _ = c.wait();
                tell(News::Stopped(last_lines(&log)));
            }
        });
        Engine { child }
    }

    /// Asks it to end and waits until it has, by force after `PATIENCE`.
    pub fn stop(&self) {
        let Some(mut c) = self.child.lock().unwrap().take() else { return };
        drop(c.stdin.take());
        let since = Instant::now();
        while since.elapsed() < PATIENCE {
            if !matches!(c.try_wait(), Ok(None)) {
                return;
            }
            thread::sleep(Duration::from_millis(30));
        }
        let _ = c.kill();
        let _ = c.wait();
    }
}

fn last_lines(log: &Path) -> String {
    let mut last = VecDeque::new();
    for line in fs::read_to_string(log).unwrap_or_default().lines().filter(|l| !l.trim().is_empty()) {
        last.push_back(line.to_string());
        if last.len() > LAST_WORDS {
            last.pop_front();
        }
    }
    Vec::from(last).join("\n")
}

/// `~/Library/Logs/FastQubes/engine.log`, of the last start.
pub fn log_path(logs: PathBuf) -> PathBuf {
    let _ = fs::create_dir_all(&logs);
    logs.join("engine.log")
}
