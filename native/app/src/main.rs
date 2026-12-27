//! The FastQubes Mac app: one window with the timer's page, and the engine that serves it
//! (`engine.rs`). The page is an ordinary web page on 127.0.0.1 and gets no access to the app: it
//! asks by opening `fastqubes:` addresses (`asked`), the app tells it things as page events.

mod engine;
mod glass;
mod zoom;

use engine::{log_path, Engine, News};
use std::path::PathBuf;
use std::sync::Mutex;
use tauri::menu::{AboutMetadata, Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::utils::config::BackgroundThrottlingPolicy;
use tauri::webview::PageLoadEvent;
use tauri::window::Color;
use tauri::{AppHandle, Manager, RunEvent, Theme, TitleBarStyle, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder};
use tauri_plugin_opener::OpenerExt;

const REPO: &str = "https://github.com/amadrafi/FastQubes";
const LOADING: &str = "tauri://localhost/index.html";

#[derive(Default)]
struct State {
    engine: Mutex<Option<Engine>>,
    page: Mutex<Option<Url>>, // the engine's address, once it is up
}

fn window(app: &AppHandle) -> Option<WebviewWindow> {
    app.get_webview_window("main")
}

fn log(app: &AppHandle) -> PathBuf {
    let logs = app.path().home_dir().unwrap_or_default().join("Library/Logs/FastQubes");
    log_path(logs)
}

fn open(app: &AppHandle, url: &str) {
    if let (Some(w), Ok(url)) = (window(app), Url::parse(url)) {
        let _ = w.navigate(url);
    }
}

fn start_engine(app: &AppHandle) {
    let state = app.state::<State>();
    let mut engine = state.engine.lock().unwrap();
    if let Some(old) = engine.take() {
        old.stop();
    }
    *state.page.lock().unwrap() = None;
    let resources = app.path().resource_dir().unwrap_or_default();
    let to = app.clone();
    *engine = Some(Engine::start(&resources, &log(app), move |news| match news {
        News::Ready(url) => {
            *to.state::<State>().page.lock().unwrap() = Url::parse(&url).ok();
            open(&to, &url);
        }
        News::Stopped(why) => {
            *to.state::<State>().page.lock().unwrap() = None;
            let mut url = Url::parse(LOADING).expect("an address");
            url.set_fragment(Some(&format!("stopped={}", percent(&why))));
            open(&to, url.as_str());
        }
    }));
}

/// For `decodeURIComponent`.
fn percent(text: &str) -> String {
    let plain = |b: u8| b.is_ascii_alphanumeric() || b"-_.~".contains(&b);
    text.bytes().map(|b| if plain(b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// A page event `fastqubes:<name>` with a text.
fn tell_page(app: &AppHandle, name: &str, detail: &str) {
    if let Some(w) = window(app) {
        let _ = w.eval(format!("dispatchEvent(new CustomEvent('fastqubes:{name}', {{ detail: {detail:?} }}))"));
    }
}

/// The page's colours behind it, which the window's top shows (web/src/app.css).
fn ground(theme: Theme) -> Color {
    if theme == Theme::Light { Color(0xe2, 0xe5, 0xe9, 0xff) } else { Color(0x0d, 0x0e, 0x11, 0xff) }
}

/// `<chosen>-<shown>` from the page (web/src/look.ts): "system-dark", "light-light" ...
fn look(app: &AppHandle, look: &str) {
    let (Some(w), Some((chosen, shown))) = (window(app), look.split_once('-')) else { return };
    let named = |name: &str| match name {
        "light" => Some(Theme::Light),
        "dark" => Some(Theme::Dark),
        _ => None, // as the Mac
    };
    let _ = w.set_theme(named(chosen));
    let _ = w.set_background_color(Some(ground(named(shown).unwrap_or(Theme::Dark))));
}

/// What the menu and the page's `fastqubes:` links ask for.
fn asked(app: &AppHandle, what: &str) {
    if let Some(what) = what.strip_prefix("look-") {
        return look(app, what);
    }
    match what {
        "settings" => tell_page(app, "settings", ""),
        "shortcuts" => tell_page(app, "shortcuts", ""),
        "import" => {
            let to = app.clone();
            let _ = app.run_on_main_thread(move || {
                let mut dialog = rfd::FileDialog::new().set_title("Import solves: choose the folder they are in");
                if let Some(w) = window(&to) {
                    dialog = dialog.set_parent(&w);
                }
                if let Some(folder) = dialog.pick_folder() {
                    tell_page(&to, "import", &folder.to_string_lossy());
                }
            });
        }
        "restart" => {
            open(app, LOADING);
            let to = app.clone();
            std::thread::spawn(move || start_engine(&to));
        }
        "log" => {
            let _ = app.opener().reveal_item_in_dir(log(app));
        }
        "zoom-in" | "zoom-out" | "zoom-usual" => {
            if let Some(w) = window(app) {
                zoom::asked(app, &w, what);
            }
        }
        "github" => {
            let _ = app.opener().open_url(REPO, None::<&str>);
        }
        _ => {}
    }
}

/// The window shows the loading page and the engine's page; other sites open in the browser.
fn may_open(app: &AppHandle, url: &Url) -> bool {
    match url.scheme() {
        "tauri" | "about" => return true,
        "fastqubes" => asked(app, url.path()),
        "http" | "https" => {
            let page = app.state::<State>().page.lock().unwrap().clone();
            if page.is_some_and(|p| p.origin() == url.origin()) {
                return true;
            }
            let _ = app.opener().open_url(url.as_str(), None::<&str>);
        }
        _ => {}
    }
    false
}

fn menu(app: &AppHandle) -> tauri::Result<Menu<tauri::Wry>> {
    let item = |id: &str, text: &str, keys: Option<&str>| MenuItem::with_id(app, id, text, true, keys);
    let about = AboutMetadata {
        website: Some(REPO.into()),
        copyright: Some("Open source, AGPL-3.0".into()),
        ..Default::default()
    };
    let line = || PredefinedMenuItem::separator(app);
    Menu::with_items(app, &[
        &Submenu::with_items(app, "FastQubes", true, &[
            &PredefinedMenuItem::about(app, None, Some(about))?,
            &line()?,
            &item("settings", "Settings…", Some("Cmd+,"))?,
            &line()?,
            &PredefinedMenuItem::hide(app, None)?,
            &PredefinedMenuItem::hide_others(app, None)?,
            &PredefinedMenuItem::show_all(app, None)?,
            &line()?,
            &PredefinedMenuItem::quit(app, None)?,
        ])?,
        &Submenu::with_items(app, "File", true, &[
            &item("import", "Import Solves…", Some("Cmd+O"))?,
            &line()?,
            &PredefinedMenuItem::close_window(app, None)?,
        ])?,
        &Submenu::with_items(app, "Edit", true, &[
            &PredefinedMenuItem::undo(app, None)?,
            &PredefinedMenuItem::redo(app, None)?,
            &line()?,
            &PredefinedMenuItem::cut(app, None)?,
            &PredefinedMenuItem::copy(app, None)?,
            &PredefinedMenuItem::paste(app, None)?,
            &PredefinedMenuItem::select_all(app, None)?,
        ])?,
        &Submenu::with_items(app, "View", true, &[
            &item("zoom-usual", "Actual Size", Some("Cmd+0"))?,
            &item("zoom-in", "Zoom In", Some("Cmd+NumpadAdd"))?, // shown as ⌘+; ⌘=: zoom::SCRIPT
            &item("zoom-out", "Zoom Out", Some("Cmd+-"))?,
            &line()?,
            &PredefinedMenuItem::fullscreen(app, None)?,
        ])?,
        &Submenu::with_items(app, "Window", true, &[
            &PredefinedMenuItem::minimize(app, None)?,
            &PredefinedMenuItem::maximize(app, None)?,
        ])?,
        &Submenu::with_items(app, "Help", true, &[
            &item("shortcuts", "Keyboard Shortcuts", None)?,
            &item("github", "FastQubes on GitHub", None)?,
            &item("log", "Show Log", None)?,
        ])?,
    ])
}

fn open_window(app: &AppHandle) -> tauri::Result<()> {
    let to = app.clone();
    let window = WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
        .title("FastQubes")
        .inner_size(1320.0, 860.0)
        .min_inner_size(760.0, 560.0)
        .with_webview_configuration(glass::configuration())
        .title_bar_style(TitleBarStyle::Transparent)
        .background_throttling(BackgroundThrottlingPolicy::Disabled) // the clock runs on
        .initialization_script("window.FASTQUBES_APP = true;")
        .initialization_script(zoom::SCRIPT)
        .on_navigation(move |url| may_open(&to, url))
        .on_page_load(|w, load| {
            if load.event() == PageLoadEvent::Finished {
                let _ = w.set_focus(); // the space bar works at once
            }
        })
        .build()?;
    window.set_background_color(Some(ground(window.theme()?))) // until the page says what it shows
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _, _| {
            if let Some(w) = window(app) {
                let _ = w.unminimize();
                let _ = w.set_focus();
            }
        }))
        .plugin(tauri_plugin_window_state::Builder::default().build())
        .plugin(tauri_plugin_opener::init())
        .manage(State::default())
        .menu(menu)
        .on_menu_event(|app, event| asked(app, event.id().as_ref()))
        .setup(|app| {
            app.manage(zoom::Zoom::load(app.handle()));
            open_window(app.handle())?;
            if let Some(w) = window(app.handle()) {
                zoom::apply(app.handle(), &w);
            }
            start_engine(app.handle());
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("the app")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                if let Some(engine) = app.state::<State>().engine.lock().unwrap().take() {
                    engine.stop();
                }
            }
        });
}
