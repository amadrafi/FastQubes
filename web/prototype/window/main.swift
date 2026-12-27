// The prototype in a window like the Mac app's: WebKit, with Apple's own glass switched on.
//   swift prototype/window/main.swift [address]                     to look at
//   swift prototype/window/main.swift <address> measure.js          runs the script off-screen, prints
//   swift prototype/window/main.swift <address> measure.js visible  the same in a window on screen
// `useSystemAppearance` is a private setting of WKPreferences: it is what makes WebKit take
// `-apple-visual-effect` (docs/design/ui-refresh.md). native/app does not set it.

import AppKit
import WebKit

let args = CommandLine.arguments
let address = args.count > 1 ? args[1] : "http://127.0.0.1:5210/"
let script = args.count > 2 ? try! String(contentsOfFile: args[2], encoding: .utf8) : nil
let onScreen = script == nil || args.count > 3

final class Host: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKScriptMessageHandlerWithReply {
  var web: WKWebView!
  var window: NSWindow!
  var ran = false

  func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }

  /// `log(x)` prints; `cpu()` is the seconds of processor time the page's process has used.
  func userContentController(_ c: WKUserContentController, didReceive m: WKScriptMessage) async -> (Any?, String?) {
    if let text = m.body as? String {
      print(text)
      return (nil, nil)
    }
    let pid = web.value(forKey: "_webProcessIdentifier") as? Int32 ?? 0
    var info = rusage_info_v2()
    _ = withUnsafeMutablePointer(to: &info) {
      $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(pid, RUSAGE_INFO_V2, $0) }
    }
    var base = mach_timebase_info_data_t()
    mach_timebase_info(&base)
    return (Double(info.ri_user_time + info.ri_system_time) * Double(base.numer) / Double(base.denom) / 1e9, nil)
  }

  func webView(_ view: WKWebView, didFinish navigation: WKNavigation!) {
    guard let script, !ran else { return }
    ran = true
    let tools = """
      const post = (o) => window.webkit.messageHandlers.host.postMessage(o);
      const log = (x) => post(JSON.stringify(x)), cpu = () => post(0);
      const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

      """
    view.callAsyncJavaScript(tools + script, arguments: [:], in: nil, in: .page) { result in
      if case .failure(let error) = result { print(error) }
      NSApp.terminate(nil)
    }
  }
}

let app = NSApplication.shared
app.setActivationPolicy(script == nil ? .regular : .accessory)
let host = Host()
app.delegate = host
let conf = WKWebViewConfiguration()
conf.userContentController.addScriptMessageHandler(host, contentWorld: .page, name: "host")
conf.preferences.inactiveSchedulingPolicy = .none
if conf.preferences.responds(to: Selector(("_setUseSystemAppearance:"))) {
  conf.preferences.setValue(true, forKey: "useSystemAppearance")
}
let frame = NSRect(x: 0, y: 0, width: 1320, height: 828)
host.web = WKWebView(frame: frame, configuration: conf)
host.web.navigationDelegate = host
host.window = NSWindow(contentRect: frame, styleMask: onScreen ? [.titled, .closable, .resizable, .miniaturizable] : [.borderless],
                       backing: .buffered, defer: false)
host.window.title = "FastQubes prototype"
host.window.isReleasedWhenClosed = false
host.window.contentMinSize = NSSize(width: 760, height: 528)
host.window.contentView = host.web
if onScreen {
  host.window.center()
  host.window.makeKeyAndOrderFront(nil)
  if script == nil { app.activate() }
} else {
  // Off-screen WebKit stops drawing, unless told not to look.
  let look = Selector(("_setWindowOcclusionDetectionEnabled:"))
  if host.web.responds(to: look) {
    typealias Set = @convention(c) (AnyObject, Selector, Bool) -> Void
    unsafeBitCast(host.web.method(for: look), to: Set.self)(host.web, look, false)
  }
  host.window.setFrameOrigin(NSPoint(x: -6000, y: 100))
  host.window.orderBack(nil)
}
host.web.load(URLRequest(url: URL(string: address)!))
app.run()
