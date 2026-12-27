//! Apple's own glass in the page: WebKit draws `-apple-visual-effect` (web/src/app.css) only for
//! apps that ask for the system's appearance, with a setting it does not document. Without it, or
//! on a macOS that has no such glass, the page draws its own (`@supports` decides).

use objc2::rc::Retained;
use objc2::{msg_send, runtime::NSObjectProtocol, sel, MainThreadMarker};
use objc2_web_kit::WKWebViewConfiguration;

pub fn configuration() -> Retained<WKWebViewConfiguration> {
    let main = MainThreadMarker::new().expect("windows are made on the main thread");
    // SAFETY: a new object, used on the main thread; the setting is one it says it knows, and takes
    // a BOOL.
    unsafe {
        let conf = WKWebViewConfiguration::new(main);
        let preferences = conf.preferences();
        if preferences.respondsToSelector(sel!(_setUseSystemAppearance:)) {
            let _: () = msg_send![&*preferences, _setUseSystemAppearance: true];
        }
        conf
    }
}
