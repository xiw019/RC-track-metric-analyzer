"""RC Track Studio's local service window. All traffic stays on loopback."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
(ROOT / "local_data").mkdir(exist_ok=True)
sys.stdout = sys.stderr = (ROOT / "local_data/host.log").open("w", encoding="utf-8", buffering=1)
sys.executable = str(Path(sys.prefix) / "python.exe")
sys.argv = [str(ROOT / "RCTrackStudio.exe")]

import json
import logging
import threading
import tkinter as tk
import traceback
import urllib.request
import webbrowser
from tkinter import messagebox

from desktop import PORT, URL, make_server, running

def main():
    logging.basicConfig(format="%(asctime)s %(message)s",level=logging.WARNING)
    app = tk.Tk()
    app.withdraw()
    if running():
        webbrowser.open(URL)
        app.destroy()
        return
    app.title("RC Track Studio")
    app.resizable(False, False)
    bg, ink, lime = "#15181d", "#f4f6fa", "#c1fb50"
    app.configure(bg=bg, padx=26, pady=24)
    def label(txt, font, color=ink):
        item = tk.Label(app, text=txt, font=font, bg=bg, fg=color, anchor="w")
        item.pack(fill="x", pady=(0,9))
        return item
    label("RC  /  TRACK STUDIO", ("Segoe UI", 16, "bold italic"), lime)
    status = label("正在启动本机服务…", ("Microsoft YaHei UI", 11))
    label(URL, ("Consolas", 12), "#b8bec9")
    actions = tk.Frame(app,bg=bg)
    actions.pack(fill="x",pady=(12,0))
    def button(text, command, fg, background, side):
        b = tk.Button(actions,text=text, command=command, relief="flat", cursor="hand2",
                      font=("Microsoft YaHei UI",10,"bold"),fg=fg,bg=background,
                      activebackground="#ddd",padx=14,pady=6,bd=0)
        b.pack(side=side)
        return b
    launch = button("打开工作区",lambda:webbrowser.open(URL),bg,lime,"left")
    launch.configure(state="disabled")
    stop = threading.Event()
    state = {}
    def serve():
        try:
            srv = make_server()
            state["server"] = srv
            if not stop.is_set():
                srv.run()
        except BaseException as exc:
            traceback.print_exc()
            state["error"] = str(exc)
    worker = threading.Thread(target=serve, name="rc-studio")
    def close():
        if stop.is_set():
            return
        srv = state.get("server")
        if srv and srv.started:
            try:
                local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with local.open(URL + "/api/jobs",timeout=1) as r:
                    busy = bool(json.load(r))
            except (OSError,ValueError):
                busy = True
            if busy and not messagebox.askyesno("RC Track Studio","跟踪任务可能仍在运行。确定要停止服务吗？"):
                return
        stop.set()
        if srv:
            srv.should_exit = True
        launch.configure(state="disabled")
        quit_button.configure(state="disabled")
        status.configure(text="正在停止服务…")
    quit_button = button("停止服务",close,ink,"#2b3038","right")
    app.protocol("WM_DELETE_WINDOW",close)
    def check():
        if not worker.is_alive():
            if stop.is_set():
                app.destroy()
                return
            status.configure(text=f"无法启动，请检查端口 {PORT} 和 host.log",fg="#ffb35b")
            launch.configure(state="disabled")
            quit_button.configure(text="关闭",command=app.destroy)
            return
        if not stop.is_set() and not state.get("ready") and getattr(state.get("server"),"started",False) and running():
            state["ready"] = True
            status.configure(text="本机服务已启动，可最小化此窗口。")
            launch.configure(state="normal")
            print("Ready", URL)
        app.after(350, check)
    app.update_idletasks()
    app.geometry(f"+{(app.winfo_screenwidth()-app.winfo_reqwidth())//2}+{(app.winfo_screenheight()-app.winfo_reqheight())//2}")
    app.deiconify()
    worker.start()
    check()
    app.mainloop()
