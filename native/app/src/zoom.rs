//! How large the page is shown, as in a browser: Cmd + and Cmd - go through `STEPS`, Cmd 0 back to
//! the usual size. The choice is kept in a file of its own for the next start.

use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use tauri::{AppHandle, Manager, WebviewWindow};

/// Safari's steps, as far as the page keeps its layout in a window of the least size.
const STEPS: [f64; 9] = [0.75, 0.85, 1.0, 1.15, 1.25, 1.5, 1.75, 2.0, 2.5];
const USUAL: f64 = 1.0;

/// Cmd = is Cmd + without the shift key, and no menu item can have two shortcuts: the page asks.
pub const SCRIPT: &str = "addEventListener('keydown', (e) => {
  if (e.key !== '=' || !e.metaKey || e.ctrlKey || e.altKey) return;
  e.preventDefault();
  e.stopImmediatePropagation();
  location.href = 'fastqubes:zoom-in';
}, true);";

pub struct Zoom(Mutex<f64>);

impl Zoom {
    /// As it was left.
    pub fn load(app: &AppHandle) -> Zoom {
        let kept = file(app).and_then(|f| fs::read_to_string(f).ok());
        Zoom(Mutex::new(kept.map_or(USUAL, |text| read(&text))))
    }
}

fn file(app: &AppHandle) -> Option<PathBuf> {
    app.path().app_config_dir().ok().map(|dir| dir.join("zoom"))
}

/// A size the page can have, whatever the file says.
fn read(text: &str) -> f64 {
    let size = text.trim().parse().unwrap_or(USUAL);
    if STEPS.contains(&size) { size } else { USUAL }
}

/// The next step up or down; the last one stays.
fn next(size: f64, up: bool) -> f64 {
    let step = if up { STEPS.iter().find(|s| **s > size) } else { STEPS.iter().rev().find(|s| **s < size) };
    *step.unwrap_or(&size)
}

/// `zoom-in`, `zoom-out` or `zoom-usual`.
pub fn asked(app: &AppHandle, window: &WebviewWindow, what: &str) {
    let zoom = app.state::<Zoom>();
    let mut size = zoom.0.lock().unwrap();
    let new = match what {
        "zoom-in" => next(*size, true),
        "zoom-out" => next(*size, false),
        _ => USUAL,
    };
    if new == *size {
        return;
    }
    *size = new;
    let _ = window.set_zoom(new);
    if let Some(file) = file(app) {
        let _ = file.parent().map(fs::create_dir_all);
        let _ = fs::write(file, new.to_string());
    }
}

pub fn apply(app: &AppHandle, window: &WebviewWindow) {
    let _ = window.set_zoom(*app.state::<Zoom>().0.lock().unwrap());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_up_and_down_and_stops_at_the_ends() {
        assert_eq!(next(1.0, true), 1.15);
        assert_eq!(next(1.0, false), 0.85);
        assert_eq!(next(next(1.25, true), false), 1.25);
        assert_eq!(next(2.5, true), 2.5);
        assert_eq!(next(0.75, false), 0.75);
    }

    #[test]
    fn a_kept_size_is_read_and_anything_else_is_the_usual_one() {
        for size in STEPS {
            assert_eq!(read(&format!("{size}\n")), size);
        }
        for text in ["", "abc", "0", "-1", "40", "NaN", "inf"] {
            assert_eq!(read(text), USUAL);
        }
    }
}
