// Native macOS host. The private analysis worker lives only as long as this app.
import Cocoa
import UniformTypeIdentifiers
import WebKit

let appName = "RC Track Studio"

enum Paths {
    static let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent(appName, isDirectory: true)
    static let library = support.appendingPathComponent("Library", isDirectory: true)
    static let logs = FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("Logs/" + appName, isDirectory: true)
    static let log = logs.appendingPathComponent("startup.log")
    static let python = Bundle.main.resourceURL!.appendingPathComponent("python/bin/python3.11")
    static let entry = Bundle.main.resourceURL!.appendingPathComponent("app/entry.py")
}

/// Run on the main thread even while AppKit waits in a modal or quit loop, or
/// while the main dispatch queue is busy.
func onMain(_ work: @escaping () -> Void) {
    RunLoop.main.perform(inModes: [.common, .modalPanel], block: work)
    CFRunLoopWakeUp(CFRunLoopGetMain())
}

struct StudioError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

final class Log {
    private let queue = DispatchQueue(label: "rc-studio.log")
    private let stamp = ISO8601DateFormatter()

    func write(_ message: String) {
        let text = message.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        queue.async { [stamp] in
            let line = Data((stamp.string(from: Date()) + " " + text + "\n").utf8)
            guard let file = try? FileHandle(forWritingTo: Paths.log) else {
                try? line.write(to: Paths.log)
                return
            }
            defer { try? file.close() }
            _ = try? file.seekToEnd()
            try? file.write(contentsOf: line)
        }
    }
}

/// Owns the Python process. Closing its standard input asks it to shut down, so
/// the worker also exits if this app crashes.
final class Worker {
    private let process = Process()
    private let input = Pipe()
    private let output = Pipe()
    private let errors = Pipe()
    private let log: Log
    private var buffer = Data()
    private var ready: ((Result<(port: Int, token: String), Error>) -> Void)?
    var onExit: (() -> Void)?

    init(log: Log) { self.log = log }

    /// Callbacks arrive on the main queue. `ready` is called exactly once.
    func start(ready: @escaping (Result<(port: Int, token: String), Error>) -> Void) throws {
        self.ready = ready
        process.executableURL = Paths.python
        process.arguments = ["-I", "-B", "-X", "utf8", Paths.entry.path]
        process.currentDirectoryURL = Paths.support
        process.environment = [
            "RC_STUDIO_DATA": Paths.library.path,
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": NSHomeDirectory(),
            "TMPDIR": NSTemporaryDirectory(),
            "LANG": "en_US.UTF-8",
        ]
        process.standardInput = input
        process.standardOutput = output
        process.standardError = errors
        errors.fileHandleForReading.readabilityHandler = { [log] handle in
            let data = handle.availableData
            if data.isEmpty { handle.readabilityHandler = nil }
            log.write(String(decoding: data, as: UTF8.self))
        }
        output.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            if data.isEmpty { handle.readabilityHandler = nil }
            DispatchQueue.main.async { self?.receive(data) }
        }
        process.terminationHandler = { [weak self] _ in
            DispatchQueue.main.async {
                self?.finish(.failure(StudioError("The analysis engine could not load.")))
                self?.onExit?()
            }
        }
        try process.run()
        // The first launch can be slow while macOS checks the bundled libraries.
        DispatchQueue.main.asyncAfter(deadline: .now() + 120) { [weak self] in
            self?.finish(.failure(StudioError("Analysis startup took too long.")))
        }
    }

    private func receive(_ data: Data) {
        guard ready != nil else { return }
        buffer.append(data)
        guard let end = buffer.firstIndex(of: 10) else { return }
        let parts = String(decoding: buffer[..<end], as: UTF8.self).split(separator: " ")
        if parts.count == 3, parts[0] == "READY", let port = Int(parts[1]), parts[2].count == 64 {
            finish(.success((port, String(parts[2]))))
        } else {
            finish(.failure(StudioError("The analysis engine could not load.")))
        }
    }

    private func finish(_ result: Result<(port: Int, token: String), Error>) {
        let callback = ready
        ready = nil
        callback?(result)
    }

    var running: Bool { process.isRunning }

    /// Blocks until the worker has gone. Call it away from the main thread.
    func stop() {
        guard process.isRunning else { return }
        try? input.fileHandleForWriting.close()
        let deadline = Date().addingTimeInterval(10)
        while process.isRunning && Date() < deadline { usleep(50_000) }
        if process.isRunning { kill(process.processIdentifier, SIGKILL) }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate,
                         WKNavigationDelegate, WKUIDelegate, WKDownloadDelegate {
    private let log = Log()
    private lazy var worker = Worker(log: log)
    private var window: NSWindow!
    private var web: WKWebView!
    private let status = NSTextField(wrappingLabelWithString: "")
    private var origin: URL?
    private var token = ""
    private var leaving = false
    private var checking = false

    // MARK: Startup

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.appearance = NSAppearance(named: .darkAqua)
        buildMenu()
        buildWindow()
        do {
            for folder in [Paths.library, Paths.logs] {
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            }
            log.write("Starting RC Track Studio on macOS " + ProcessInfo.processInfo.operatingSystemVersionString)
            worker.onExit = { [weak self] in
                guard let self, !self.leaving, self.origin != nil else { return }
                self.fail("Analysis stopped unexpectedly. Reopen the app to continue.")
            }
            try worker.start { [weak self] result in
                guard let self, !self.leaving else { return }
                switch result {
                case .success(let endpoint): self.open(port: endpoint.port, token: endpoint.token)
                case .failure(let error): self.fail(error.localizedDescription)
                }
            }
        } catch {
            fail("The analysis process could not start. " + error.localizedDescription)
        }
    }

    private func buildWindow() {
        let background = NSColor(srgbRed: 14/255, green: 19/255, blue: 27/255, alpha: 1)
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1480, height: 960),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = appName
        window.backgroundColor = background
        window.contentMinSize = NSSize(width: 680, height: 500)
        window.collectionBehavior = .fullScreenPrimary
        window.tabbingMode = .disallowed
        window.isReleasedWhenClosed = false
        window.delegate = self

        let config = WKWebViewConfiguration()
        config.preferences.isElementFullscreenEnabled = true
        config.mediaTypesRequiringUserActionForPlayback = []
        web = WKWebView(frame: .zero, configuration: config)
        web.navigationDelegate = self
        web.uiDelegate = self
        web.underPageBackgroundColor = background
        web.isHidden = true

        status.alignment = .center
        status.isSelectable = true
        status.font = .systemFont(ofSize: 17, weight: .bold)
        status.textColor = NSColor(srgbRed: 141/255, green: 185/255, blue: 255/255, alpha: 1)
        status.stringValue = "RC  TRACK  STUDIO\n\nStarting local analysis…"

        let content = NSView()
        window.contentView = content
        for view in [web!, status] as [NSView] {
            view.translatesAutoresizingMaskIntoConstraints = false
            content.addSubview(view)
        }
        NSLayoutConstraint.activate([
            web.topAnchor.constraint(equalTo: content.topAnchor),
            web.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            web.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            web.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            status.centerXAnchor.constraint(equalTo: content.centerXAnchor),
            status.centerYAnchor.constraint(equalTo: content.centerYAnchor),
            status.widthAnchor.constraint(lessThanOrEqualTo: content.widthAnchor, constant: -80),
        ])
        if !window.setFrameUsingName("Studio") {
            if let screen = NSScreen.main { window.setFrame(screen.visibleFrame, display: false) }
        }
        window.setFrameAutosaveName("Studio")
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func open(port: Int, token: String) {
        let url = URL(string: "http://127.0.0.1:\(port)/")!
        origin = url
        self.token = token
        let cookie = HTTPCookie(properties: [
            .domain: "127.0.0.1", .path: "/", .name: "rc_window", .value: token,
            .sameSitePolicy: HTTPCookieStringPolicy.sameSiteStrict,
            HTTPCookiePropertyKey("HttpOnly"): "TRUE",
        ])!
        web.configuration.websiteDataStore.httpCookieStore.setCookie(cookie) { [weak self] in
            self?.web.load(URLRequest(url: url))
        }
    }

    private func fail(_ message: String) {
        log.write(message)
        web.isHidden = true
        status.isHidden = false
        status.textColor = .white
        status.stringValue = message + "\n\nLog file\n" + Paths.log.path
    }

    // MARK: Shutdown

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        // Quitting may be declined while tracking, so the window must stay open.
        NSApp.terminate(nil)
        return false
    }

    func applicationShouldHandleReopen(_ app: NSApplication, hasVisibleWindows: Bool) -> Bool {
        if window.isMiniaturized { window.deminiaturize(nil) }
        window.makeKeyAndOrderFront(nil)
        return false
    }

    func applicationSupportsSecureRestorableState(_ app: NSApplication) -> Bool { true }

    func applicationShouldTerminate(_ app: NSApplication) -> NSApplication.TerminateReply {
        if checking { return .terminateLater }
        checking = true
        jobsRunning { [self] busy in
            log.write("Quit requested. Tracking job running: \(busy)")
            if busy {
                let alert = NSAlert()
                alert.messageText = "Cancel tracking and quit?"
                alert.informativeText = "A tracking job is still running. Its results will not be saved."
                alert.addButton(withTitle: "Keep Tracking")
                alert.addButton(withTitle: "Cancel and Quit")
                if alert.runModal() == .alertFirstButtonReturn {
                    checking = false
                    app.reply(toApplicationShouldTerminate: false)
                    return
                }
            }
            leaving = true
            window.orderOut(nil)
            log.write("Stopping the analysis engine")
            DispatchQueue.global(qos: .userInitiated).async { [self] in
                worker.stop()
                onMain { app.reply(toApplicationShouldTerminate: true) }
            }
        }
        return .terminateLater
    }

    private func jobsRunning(_ done: @escaping (Bool) -> Void) {
        // The reply to terminateLater is delivered in a modal run loop mode.
        func reply(_ busy: Bool) { onMain { done(busy) } }
        guard let origin, worker.running else { return reply(false) }
        var request = URLRequest(url: origin.appendingPathComponent("api/jobs"), timeoutInterval: 2)
        request.httpShouldHandleCookies = false
        request.setValue("rc_window=" + token, forHTTPHeaderField: "Cookie")
        let config = URLSessionConfiguration.ephemeral
        config.connectionProxyDictionary = [:]
        URLSession(configuration: config).dataTask(with: request) { data, _, _ in
            // No answer from a live worker means that it could still be busy.
            let jobs = data.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [Any] }
            reply(jobs.map { !$0.isEmpty } ?? true)
        }.resume()
    }

    // MARK: Navigation

    private func local(_ url: URL) -> Bool {
        guard let origin else { return false }
        if url.scheme == "blob" { return url.absoluteString.hasPrefix("blob:" + origin.absoluteString) }
        return url.scheme == origin.scheme && url.host == origin.host && url.port == origin.port
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url = action.request.url else { return decisionHandler(.cancel) }
        // The analysis workspace renders in a frame built from srcdoc. Allow that inline
        // document in subframes only; the window itself stays on the local engine.
        let inline = url.absoluteString == "about:srcdoc" || url.absoluteString == "about:blank"
        if inline && action.targetFrame?.isMainFrame == false { return decisionHandler(.allow) }
        guard local(url) else { return decisionHandler(.cancel) }
        decisionHandler(action.shouldPerformDownload ? .download : .allow)
    }

    func webView(_ webView: WKWebView, decidePolicyFor response: WKNavigationResponse,
                 decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void) {
        let http = response.response as? HTTPURLResponse
        if response.isForMainFrame, let code = http?.statusCode, code != 200 {
            decisionHandler(.cancel)
            fail("Could not load the workspace (\(code)).")
            return
        }
        let attachment = http?.value(forHTTPHeaderField: "Content-Disposition")?.hasPrefix("attachment") ?? false
        decisionHandler(attachment || !response.canShowMIMEType ? .download : .allow)
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        status.isHidden = true
        web.isHidden = false
        window.makeFirstResponder(web)
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        // Cancelled navigations and conversions to downloads also arrive here.
        if web.isHidden && !leaving && status.textColor != .white { fail(error.localizedDescription) }
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        log.write("The web content process ended. Reloading.")
        webView.reload()
    }

    // MARK: Downloads

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) {
        download.delegate = self
    }

    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse, suggestedFilename: String,
                  completionHandler: @escaping (URL?) -> Void) {
        if let code = (response as? HTTPURLResponse)?.statusCode, code != 200 {
            completionHandler(nil)
            show("Could not export this file.", "The analysis engine returned an error (\(code)).")
            return
        }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedFilename
        panel.canCreateDirectories = true
        panel.beginSheetModal(for: window) { choice in
            guard choice == .OK, let url = panel.url else { return completionHandler(nil) }
            // The panel has already confirmed replacement. WebKit refuses to overwrite.
            try? FileManager.default.removeItem(at: url)
            completionHandler(url)
        }
    }

    func download(_ download: WKDownload, didFailWithError error: Error, resumeData: Data?) {
        if (error as NSError).code == NSURLErrorCancelled { return }
        log.write("Export failed. " + error.localizedDescription)
        show("Could not save this file.", error.localizedDescription)
    }

    private func show(_ title: String, _ detail: String) {
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = detail
        alert.beginSheetModal(for: window)
    }

    // MARK: Page dialogs

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for action: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? { nil }

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping () -> Void) {
        let alert = NSAlert()
        alert.messageText = message
        alert.beginSheetModal(for: window) { _ in completionHandler() }
    }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) {
        let alert = NSAlert()
        alert.messageText = message
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        alert.beginSheetModal(for: window) { completionHandler($0 == .alertFirstButtonReturn) }
    }

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
        // Every upload in Studio is a recording.
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.allowedContentTypes = ["mp4", "mov", "avi", "mkv", "webm"].compactMap { UTType(filenameExtension: $0) }
        panel.beginSheetModal(for: window) { completionHandler($0 == .OK ? panel.urls : nil) }
    }

    func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin,
                 initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
                 decisionHandler: @escaping (WKPermissionDecision) -> Void) { decisionHandler(.deny) }

    // MARK: Menu

    @objc private func showLibrary() {
        NSWorkspace.shared.selectFile(nil, inFileViewerRootedAtPath: Paths.library.path)
    }
    @objc private func showLog() { NSWorkspace.shared.activateFileViewerSelecting([Paths.log]) }
    @objc private func reload() { if origin != nil { web.reload() } }
    @objc private func zoomIn() { web.pageZoom = min(web.pageZoom * 1.1, 3) }
    @objc private func zoomOut() { web.pageZoom = max(web.pageZoom / 1.1, 0.5) }
    @objc private func actualSize() { web.pageZoom = 1 }

    private func buildMenu() {
        let bar = NSMenu()
        func menu(_ title: String, _ items: [NSMenuItem]) -> NSMenu {
            let item = NSMenuItem(), sub = NSMenu(title: title)
            items.forEach(sub.addItem)
            item.submenu = sub
            bar.addItem(item)
            return sub
        }
        func item(_ title: String, _ action: Selector, _ key: String = "",
                  _ flags: NSEvent.ModifierFlags = .command, target: AnyObject? = nil) -> NSMenuItem {
            let entry = NSMenuItem(title: title, action: action, keyEquivalent: key)
            entry.keyEquivalentModifierMask = flags
            entry.target = target
            return entry
        }
        _ = menu(appName, [
            item("About " + appName, #selector(NSApplication.orderFrontStandardAboutPanel(_:))), .separator(),
            item("Hide " + appName, #selector(NSApplication.hide(_:)), "h"),
            item("Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option]),
            item("Show All", #selector(NSApplication.unhideAllApplications(_:))), .separator(),
            item("Quit " + appName, #selector(NSApplication.terminate(_:)), "q"),
        ])
        _ = menu("File", [
            item("Show Library in Finder", #selector(showLibrary), target: self),
            item("Show Log in Finder", #selector(showLog), target: self), .separator(),
            item("Close", #selector(NSWindow.performClose(_:)), "w"),
        ])
        _ = menu("Edit", [
            item("Undo", Selector(("undo:")), "z"),
            item("Redo", Selector(("redo:")), "z", [.command, .shift]), .separator(),
            item("Cut", #selector(NSText.cut(_:)), "x"),
            item("Copy", #selector(NSText.copy(_:)), "c"),
            item("Paste", #selector(NSText.paste(_:)), "v"),
            item("Select All", #selector(NSText.selectAll(_:)), "a"),
        ])
        _ = menu("View", [
            item("Reload", #selector(reload), "r", target: self), .separator(),
            item("Actual Size", #selector(actualSize), "0", target: self),
            item("Zoom In", #selector(zoomIn), "+", target: self),
            item("Zoom Out", #selector(zoomOut), "-", target: self), .separator(),
            item("Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control]),
        ])
        NSApp.windowsMenu = menu("Window", [
            item("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"),
            item("Zoom", #selector(NSWindow.performZoom(_:))),
        ])
        NSApp.mainMenu = bar
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
