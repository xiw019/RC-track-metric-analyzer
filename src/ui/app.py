"""
Gradio Web UI for Track & Trajectory.

This is the main orchestrator that:
  - Composes per-tab handler objects (video, tracking, homography, results)
  - Manages per-user sessions
  - Defines the Gradio layout and event bindings
"""

import os
import logging
from pathlib import Path
from typing import Optional

import gradio as gr

from ..auth import UserManager
from .session import UserSession
from . import helpers
from .tab_video import VideoHandlers
from .tab_tracking import TrackingHandlers
from .tab_homography import HomographyHandlers
from .tab_results import ResultsHandlers

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════
#  AppUI — thin coordinator
# ════════════════════════════════════════════════════════════════════════

class AppUI:
    """
    Gradio-based web interface for SAM2 tracking and BEV trajectory.

    All per-user mutable state lives in UserSession objects (keyed by
    username).  The SAM2 model itself is shared across sessions via
    Tracker's class-level cache.
    """

    def __init__(self, frames_dir: str, output_dir: str, exports_dir: str,
                 model_id: str = "facebook/sam2.1-hiera-tiny"):
        self._default_frames_dir = frames_dir
        self._default_output_dir = output_dir
        self._default_exports_dir = exports_dir
        self.model_id = model_id
        self.root_dir = os.path.dirname(os.path.dirname(frames_dir))
        self._sessions: dict[str, UserSession] = {}

        for d in [frames_dir, output_dir, exports_dir]:
            os.makedirs(d, exist_ok=True)

        # Per-tab handler groups
        self.video = VideoHandlers(self)
        self.tracking = TrackingHandlers(self)
        self.homography = HomographyHandlers(self)
        self.results = ResultsHandlers(self)

    # ── Session management ──────────────────────────────────────────────

    def _get_session(self, username: str) -> Optional[UserSession]:
        """Get or create a session for the given user."""
        if not username:
            return None
        if username not in self._sessions:
            user_dir = os.path.join(self.root_dir, "data", "users", username)
            session = UserSession(
                username=username,
                frames_dir=os.path.join(user_dir, "cache", "frames"),
                output_dir=os.path.join(user_dir, "cache", "output"),
                exports_dir=os.path.join(user_dir, "cache", "exports"),
                model_id=self.model_id,
            )
            os.makedirs(os.path.join(user_dir, "videos"), exist_ok=True)
            self._sessions[username] = session
            logger.info("Created session for user: %s", username)
        return self._sessions[username]

    def _get_user_videos_dir(self, username: str) -> str:
        return os.path.join(self.root_dir, "data", "users", username, "videos")

    # ── Helpers for .then() chains ──────────────────────────────────────

    def _get_track_image(self, username):
        s = self._get_session(username)
        if s and s.video_ready:
            return helpers.get_annotated_frame(s)
        return helpers.create_placeholder_image()

    def _is_video_ready(self, username):
        s = self._get_session(username)
        return gr.update(interactive=bool(s and s.video_ready))

    def _can_track(self, username):
        s = self._get_session(username)
        ready = bool(s and s.video_ready and any(
            any(obj.labels) for obj in s.objects.values()
        ))
        return gr.update(interactive=ready)

    def _has_tracks(self, username):
        s = self._get_session(username)
        return gr.update(interactive=bool(s and s.video_ready and s.tracker
                                         and s.tracker.trajectories))


# ════════════════════════════════════════════════════════════════════════
#  create_app — Gradio layout + event wiring
# ════════════════════════════════════════════════════════════════════════

def create_app(
    frames_dir: str,
    output_dir: str,
    exports_dir: str,
    video_path: Optional[str] = None,
    **kwargs,
) -> gr.Blocks:
    """Create and return the complete Gradio application."""
    ui = AppUI(frames_dir, output_dir, exports_dir, **kwargs)
    user_manager = UserManager()

    custom_css = Path(__file__).with_name("styles.css").read_text(encoding="utf-8")
    with gr.Blocks(title="RC Track Analyzer") as app:
        logged_in_user = gr.State(value=None)
        gr.HTML('<header class="brand"><span class="brand-mark">RC</span>'
                '<div><strong>Track Analyzer</strong><small>YOUR SESSION. EVERY LAP.</small></div>'
                '<span class="brand-note">Video performance studio</span></header>')

        with gr.Column(visible=True, elem_id="login-panel") as login_section:
            gr.Markdown("## Your next session starts here\nSelect a car. Follow its line. Understand every lap.")
            with gr.Tabs() as auth_tabs:
                with gr.TabItem("Sign in"):
                    login_username = gr.Textbox(label="Username", max_lines=1)
                    login_password = gr.Textbox(label="Password", type="password", max_lines=1)
                    login_btn = gr.Button("Open workspace", variant="primary", size="lg")
                    login_status = gr.Markdown("")
                with gr.TabItem("Create account"):
                    reg_username = gr.Textbox(label="Username", placeholder="3–20 characters", max_lines=1)
                    reg_password = gr.Textbox(label="Password", placeholder="At least 8 characters", type="password", max_lines=1)
                    reg_password_confirm = gr.Textbox(label="Confirm password", type="password", max_lines=1)
                    register_btn = gr.Button("Create account", variant="primary")
                    register_status = gr.Markdown("")
            user_count_info = gr.Markdown(visible=False)

        with gr.Column(visible=False) as main_section:
            with gr.Row(elem_classes=["session-bar"]):
                welcome_msg = gr.Markdown("")
                logout_btn = gr.Button("Sign out", size="sm", scale=0)
            with gr.Tabs(selected="workspace", elem_id="workspace-tabs") as main_tabs:
                with gr.TabItem("01  Video & cars", id="workspace"):
                    gr.Markdown("## Follow your car\nPrepare a recording, then click a car in the frame below.")
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=3, min_width=280):
                            with gr.Group():
                                gr.Markdown("### Recording")
                                video_preview = gr.Video(label="Upload video · up to 50 MB", value=video_path, height=190, sources=["upload"])
                                with gr.Accordion("Previous recordings", open=False):
                                    saved_videos_dropdown = gr.Dropdown(label="Recording", choices=[], interactive=True)
                                    load_video_btn = gr.Button("Use recording", size="sm")
                                upload_status = gr.Textbox(label="Recording status", value="Upload a video to start", interactive=False, lines=1)
                                process_btn = gr.Button("Prepare video", variant="primary", interactive=video_path is not None)
                                process_status = gr.Textbox(label="Preparation", value="Choose a recording above.", interactive=False, lines=2)
                                frame_preview = gr.Image(visible=False)
                            with gr.Group():
                                gr.Markdown("### Selected cars")
                                track_status = gr.Textbox(label="Selection", value="Click the car you want to follow.", interactive=False)
                                points_info = gr.Textbox(label="Cars & points", lines=3, interactive=False)
                                new_btn = gr.Button("+ Select another car", interactive=False)
                                with gr.Accordion("Selection & tracking options", open=False):
                                    point_mode = gr.Radio(["Add Point", "Exclude Point"], value="Add Point", label="Point type")
                                    gr.Markdown("Use exclusion points to correct a selection. Tracking currently uses SAM2.")
                                    stride = gr.Slider(1, 60, 1, step=1, label="Save every N frames", info="1 keeps every frame for video exports.")
                                run_btn = gr.Button("Track selected cars", variant="primary", size="lg", interactive=False)
                        with gr.Column(scale=8, min_width=340):
                            track_img = gr.Image(value=helpers.create_placeholder_image("Prepare a video to select your car"), label="Click a car to select it", interactive=True, sources=[], height=510)
                            prompt_frame_slider = gr.Slider(0, 0, 0, step=1, label="Selection frame", interactive=False)
                            with gr.Row():
                                undo_btn = gr.Button("Undo last point", size="sm")
                                clear_btn = gr.Button("Clear selections", size="sm")
                            result_txt = gr.Textbox(label="Tracking progress", interactive=False)
                            with gr.Accordion("Tracking preview", open=False):
                                gallery = gr.Gallery(label="Tracked frames", columns=4, height=230)
                            go_calibration = gr.Button("Next: calibrate the track →")

                with gr.TabItem("02  Track calibration", id="calibration"):
                    gr.Markdown("## Give your track a scale\nMark a known rectangle to measure speed and distance. Calibrate each recording when the camera position changes.")
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=8, min_width=340):
                            calib_mode = gr.Radio(["Homography Points", "Start/Finish Line"], value="Homography Points", label="Mark on the frame")
                            gr.Markdown("**Rectangle:** top-left → top-right → bottom-right → bottom-left. **Finish line:** click its two ends.")
                            homo_img = gr.Image(value=helpers.create_placeholder_image("Prepare a video first"), label="Track reference points", interactive=True, sources=[], height=490)
                            with gr.Row():
                                homo_undo = gr.Button("Undo corner", size="sm")
                                homo_clear = gr.Button("Clear corners", size="sm")
                                line_clear = gr.Button("Clear finish line", size="sm")
                            homo_status = gr.Textbox(label="Selection status", interactive=False)
                        with gr.Column(scale=3, min_width=280):
                            with gr.Group():
                                gr.Markdown("### Reference rectangle")
                                gr.Markdown("Enter the measured size. A standard 50 cm tile is **0.5 × 0.5 m**.")
                                with gr.Row():
                                    r1w = gr.Number(label="Width (m)", value=0.5)
                                    r1h = gr.Number(label="Height (m)", value=0.5)
                                with gr.Accordion("Second rectangle · optional", open=False):
                                    with gr.Row():
                                        r2w = gr.Number(label="Width (m)", value=0.5)
                                        r2h = gr.Number(label="Height (m)", value=0.5)
                                    with gr.Row():
                                        r2dx = gr.Number(label="Offset X (m)", value=1.0)
                                        r2dy = gr.Number(label="Offset Y (m)", value=0.0)
                                with gr.Accordion("Map size & origin", open=False):
                                    with gr.Row():
                                        bw = gr.Number(label="Map width (m)", value=15.0)
                                        bh = gr.Number(label="Map height (m)", value=20.0)
                                    with gr.Row():
                                        off_x = gr.Number(label="Origin X (m)", value=0.0)
                                        off_y = gr.Number(label="Origin Y (m)", value=0.0)
                                calc_btn = gr.Button("Apply calibration", variant="primary", interactive=False)
                                homo_result = gr.Textbox(label="Calibration status", interactive=False)
                                with gr.Accordion("Saved calibration", open=False):
                                    gr.Markdown("Save or restore calibration for this recording.")
                                    with gr.Row():
                                        homo_save = gr.Button("Save", size="sm")
                                        homo_load = gr.Button("Restore", size="sm")
                                    homo_io_status = gr.Textbox(show_label=False, interactive=False)
                                with gr.Accordion("Point coordinates", open=False):
                                    homo_info = gr.Textbox(label="Selected points", lines=6, interactive=False)
                                    with gr.Row():
                                        mx = gr.Number(label="X (px)", value=0)
                                        my = gr.Number(label="Y (px)", value=0)
                                    add_btn = gr.Button("Add coordinate")
                    with gr.Accordion("Bird’s-eye preview", open=False):
                        homo_preview = gr.Image(label="Calibrated track", height=380)
                    go_results = gr.Button("Next: analyse the session →")

                with gr.TabItem("03  Analysis", id="analysis"):
                    gr.Markdown("## Every lap, in detail\nTrack your cars and apply calibration, then build the session report. Add a finish line for lap timing.")
                    with gr.Row():
                        plot_btn = gr.Button("Build session report", variant="primary", scale=2)
                        lap_selector = gr.Dropdown(label="Lap", choices=["All"], value="All", interactive=True, scale=1)
                    with gr.Tabs():
                        with gr.TabItem("Overview"):
                            with gr.Row():
                                bev_img = gr.Image(label="Racing line", height=430)
                                speed_img = gr.Image(label="Speed & acceleration", height=430)
                            plot_info = gr.Textbox(label="Session statistics", lines=6, interactive=False)
                        with gr.TabItem("Lap times"):
                            detect_laps_btn = gr.Button("Refresh lap timing")
                            lap_summary = gr.Textbox(label="Lap summary", lines=3, interactive=False)
                            lap_table = gr.Dataframe(headers=["Car", "Lap", "Time (s)", "Delta", "Top Speed (km/h)", "Avg Speed (km/h)", "Max Brake (G)", "Max Lat (G)"], interactive=False, wrap=True)
                        with gr.TabItem("Detailed plots"):
                            with gr.Row():
                                coord_img = gr.Image(label="Trajectory coordinates", height=420)
                                gg_img = gr.Image(label="G-force diagram", height=420)
                        with gr.TabItem("Export"):
                            gr.Markdown("### Session data")
                            save_btn = gr.Button("Save JSON & CSV")
                            save_status = gr.Textbox(label="Export status", interactive=False)
                            with gr.Accordion("Tracked video", open=False):
                                video_fps = gr.Slider(10, 60, 30, step=5, label="Export FPS")
                                video_btn = gr.Button("Create tracked video", interactive=False)
                                video_out = gr.Video(label="Tracked video")
                            with gr.Accordion("Track & map animation", open=False):
                                with gr.Row():
                                    anim_fps = gr.Slider(10, 60, 30, step=5, label="Animation FPS")
                                    anim_trail = gr.Slider(10, 200, 50, step=10, label="Trail length (frames)")
                                anim_btn = gr.Button("Create animation")
                                anim_video = gr.Video(label="Animation")
                                anim_status = gr.Textbox(label="Animation status", interactive=False)

        # ═══════════════ Event Bindings ═════════════════════════════════

        go_calibration.click(lambda: gr.update(selected="calibration"), outputs=main_tabs)
        go_results.click(lambda: gr.update(selected="analysis"), outputs=main_tabs)

        # -- Video tab ---------------------------------------------------
        video_preview.change(
            ui.video.on_video_upload,
            inputs=[video_preview, logged_in_user],
            outputs=[upload_status, process_btn, saved_videos_dropdown],
        )
        load_video_btn.click(
            lambda name, user: ui.video.load_user_video(name, user),
            inputs=[saved_videos_dropdown, logged_in_user],
            outputs=[video_preview, upload_status, process_btn],
        )
        process_btn.click(
            ui.video.on_process_video,
            inputs=[logged_in_user],
            outputs=[frame_preview, process_status, calc_btn,
                     homo_img, new_btn, prompt_frame_slider],
        ).then(
            ui._get_track_image,
            inputs=[logged_in_user],
            outputs=[track_img],
        ).then(
            ui._can_track,
            inputs=[logged_in_user],
            outputs=[run_btn],
        ).then(
            ui._has_tracks,
            inputs=[logged_in_user],
            outputs=[video_btn],
        )

        # -- Frame selection ---------------------------------------------
        prompt_frame_slider.change(
            ui.video.on_frame_change,
            inputs=[prompt_frame_slider, logged_in_user],
            outputs=[track_img],
        )

        # -- Calibration tab ---------------------------------------------
        homo_img.select(
            ui.homography.on_homo_click,
            inputs=[homo_img, calib_mode, logged_in_user],
            outputs=[homo_img, homo_status, homo_info],
        )
        homo_clear.click(
            ui.homography.on_clear_homo,
            inputs=[logged_in_user],
            outputs=[homo_img, homo_status, homo_info],
        )
        homo_undo.click(
            ui.homography.on_undo_homo,
            inputs=[logged_in_user],
            outputs=[homo_img, homo_status, homo_info],
        )
        line_clear.click(
            ui.homography.on_clear_line,
            inputs=[logged_in_user],
            outputs=[homo_img, homo_status, homo_info],
        )
        add_btn.click(
            ui.homography.on_add_manual_homo,
            inputs=[mx, my, logged_in_user],
            outputs=[homo_img, homo_status, homo_info],
        )
        calc_btn.click(
            ui.homography.on_calculate_homo,
            inputs=[r1w, r1h, r2w, r2h, r2dx, r2dy,
                    bw, bh, off_x, off_y, logged_in_user],
            outputs=[homo_preview, homo_result],
        )
        homo_save.click(
            ui.homography.on_save_homography,
            inputs=[r1w, r1h, r2w, r2h, r2dx, r2dy,
                    bw, bh, off_x, off_y, logged_in_user],
            outputs=[homo_io_status],
        )
        homo_load.click(
            ui.homography.on_load_homography,
            inputs=[logged_in_user],
            outputs=[homo_img, homo_status, homo_info,
                     r1w, r1h, r2w, r2h, r2dx, r2dy, bw, bh, off_x, off_y],
        )

        # -- Tracking tab ------------------------------------------------
        track_img.select(
            ui.tracking.on_track_click,
            inputs=[track_img, point_mode, logged_in_user],
            outputs=[track_img, track_status, points_info],
        ).then(ui._can_track, inputs=[logged_in_user], outputs=[run_btn])
        new_btn.click(
            ui.tracking.on_new_object,
            inputs=[logged_in_user],
            outputs=[track_img, track_status, points_info],
        ).then(ui._can_track, inputs=[logged_in_user], outputs=[run_btn])
        undo_btn.click(
            ui.tracking.on_undo_point,
            inputs=[logged_in_user],
            outputs=[track_img, track_status, points_info],
        ).then(ui._can_track, inputs=[logged_in_user], outputs=[run_btn])
        clear_btn.click(
            ui.tracking.on_clear_points,
            inputs=[logged_in_user],
            outputs=[track_img, track_status, points_info],
        ).then(ui._can_track, inputs=[logged_in_user], outputs=[run_btn])
        run_btn.click(
            ui.tracking.on_run_tracking,
            inputs=[stride, prompt_frame_slider, logged_in_user],
            outputs=[gallery, result_txt],
        ).then(ui._has_tracks, inputs=[logged_in_user], outputs=[video_btn])
        video_btn.click(
            ui.tracking.on_generate_video,
            inputs=[video_fps, logged_in_user],
            outputs=[video_out, result_txt],
        )

        # -- Results tab -------------------------------------------------
        save_btn.click(
            ui.results.on_save_data,
            inputs=[logged_in_user],
            outputs=[save_status],
        )
        detect_laps_btn.click(
            ui.results.on_detect_laps,
            inputs=[logged_in_user],
            outputs=[lap_summary, lap_selector],
        )
        lap_selector.input(
            ui.results.on_select_lap,
            inputs=[lap_selector, logged_in_user],
        ).then(
            ui.results.on_plot,
            inputs=[logged_in_user],
            outputs=[coord_img, bev_img, speed_img, gg_img, plot_info, lap_table],
        )
        plot_btn.click(
            ui.results.on_detect_laps,
            inputs=[logged_in_user],
            outputs=[lap_summary, lap_selector],
        ).then(
            ui.results.on_plot,
            inputs=[logged_in_user],
            outputs=[coord_img, bev_img, speed_img, gg_img,
                     plot_info, lap_table],
        )
        anim_btn.click(
            ui.results.on_generate_animation,
            inputs=[anim_fps, anim_trail, logged_in_user],
            outputs=[anim_video, anim_status],
        )

        # ═══════════════ Auth Handlers ══════════════════════════════════

        def do_login(username, password):
            success, message, user = user_manager.login(username, password)
            if success:
                ui._get_session(username)   # ensure session exists
                saved_videos = ui.video.get_user_videos(username)
                video_choices = [v["name"] for v in saved_videos]

                return (
                    gr.update(visible=False),       # login_section
                    gr.update(visible=True),        # main_section
                    username,                       # logged_in_user
                    f"Welcome, **{username}**",     # welcome_msg
                    "",                             # login_status
                    f"*{user_manager.get_user_count()} registered users*",
                    gr.update(choices=video_choices, value=None),
                    None,                           # video_preview
                    "Upload a video to start",      # upload_status
                    gr.update(interactive=False),   # process_btn
                    helpers.create_placeholder_image("Upload and process "
                                                     "video"),
                    "Choose a recording, then prepare it.",
                )
            else:
                return (
                    gr.update(visible=True),
                    gr.update(visible=False),
                    None, "",
                    f"Error: {message}",
                    f"*{user_manager.get_user_count()} registered users*",
                    gr.update(choices=[], value=None),
                    gr.update(), gr.update(), gr.update(),
                    gr.update(), gr.update(),
                )

        def do_register(username, password, password_confirm):
            if password != password_confirm:
                return ("Error: Passwords do not match",
                        f"*{user_manager.get_user_count()} registered users*")
            success, message = user_manager.register(username, password)
            return (message,
                    f"*{user_manager.get_user_count()} registered users*")

        def do_logout(username):
            if username and username in ui._sessions:
                del ui._sessions[username]
                logger.info("Removed session for user: %s", username)
            return (
                gr.update(visible=True),        # login_section
                gr.update(visible=False),       # main_section
                None,                           # logged_in_user
                "",                             # welcome_msg
                "",                             # login_username
                "",                             # login_password
                gr.update(choices=[], value=None),
                None,                           # video_preview
                "Upload a video to start",      # upload_status
                gr.update(interactive=False),   # process_btn
            )

        login_btn.click(
            do_login,
            inputs=[login_username, login_password],
            outputs=[login_section, main_section, logged_in_user,
                     welcome_msg, login_status, user_count_info,
                     saved_videos_dropdown, video_preview, upload_status,
                     process_btn, frame_preview, process_status],
        )
        login_password.submit(
            do_login,
            inputs=[login_username, login_password],
            outputs=[login_section, main_section, logged_in_user,
                     welcome_msg, login_status, user_count_info,
                     saved_videos_dropdown, video_preview, upload_status,
                     process_btn, frame_preview, process_status],
        )
        register_btn.click(
            do_register,
            inputs=[reg_username, reg_password, reg_password_confirm],
            outputs=[register_status, user_count_info],
        )
        reg_password_confirm.submit(
            do_register,
            inputs=[reg_username, reg_password, reg_password_confirm],
            outputs=[register_status, user_count_info],
        )
        logout_btn.click(
            do_logout,
            inputs=[logged_in_user],
            outputs=[login_section, main_section, logged_in_user,
                     welcome_msg, login_username, login_password,
                     saved_videos_dropdown, video_preview, upload_status,
                     process_btn],
        )

    # Gradio 6 accepts appearance settings at launch rather than Blocks construction.
    app.rc_launch_options = {"css": custom_css, "theme": gr.themes.Soft(
        primary_hue="teal", neutral_hue="slate", radius_size="lg",
        font=["Inter", "Segoe UI", "sans-serif"],
    )}
    return app
