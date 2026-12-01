"""
chatpdf_gui.py
----------------
The full desktop application: a login screen, then a Dashboard, Chat,
History, and Settings, navigated via a sidebar -- not just a single
chat window. Every page here is a thin UI layer; none of them
reimplement backend logic. They call the exact same chatpdf.py /
slide_export.py functions the CLI uses, and persist to the exact same
auth_db.py / app_db.py used by nothing else -- one shared local database.

WHY HISTORY HERE IS BETTER THAN A SESSION-SCOPED WEB HISTORY: chat
messages and generated decks (as real bytes, not just file paths) are
written to a local SQLite file next to the app. Close the app, reopen it
next week, log back in -- your History tab still has everything, because
it was never just in-memory.

THREADING NOTE: every Gemini API call runs on a background thread so the
window never freezes (see _run_in_background()); results are delivered
back to the GUI thread via a queue polled every 80ms, since Tkinter
widgets aren't thread-safe to touch directly from a worker thread.

RUN:  python chatpdf_gui.py   (same requirements.txt, same .env as before)
"""

import os
import queue
import sys
import threading
import traceback

import customtkinter as ctk
from dotenv import load_dotenv
from google import genai
from tkinter import filedialog

import auth_db
import app_db
import chatpdf
import slide_export
from theme_visuals import THEMES, THEME_LABELS
from markdown_lite import parse_text

# ---------------------------------------------------------------
# Palette -- matches DeckSpark / the converter app's dark+amber look
# ---------------------------------------------------------------
BG = "#0E1015"
SURFACE = "#171A22"
SURFACE_2 = "#1E222C"
SURFACE_3 = "#262B37"
BORDER = "#2B303C"
TEXT = "#ECEEF3"
TEXT_DIM = "#9BA1AF"
SPARK = "#F5A623"
SPARK_HOVER = "#FFB944"
BUBBLE_USER = "#2A2E3A"
BUBBLE_AI = "#1E2A22"
ERROR = "#FF8A80"
SUCCESS = "#7CE0B0"

ctk.set_appearance_mode("dark")

FONT_H1 = ("Segoe UI", 22, "bold")
FONT_H2 = ("Segoe UI", 16, "bold")
FONT_BODY = ("Segoe UI", 13)
FONT_DIM = ("Segoe UI", 12)


# =================================================================
# Root application -- owns navigation between Login and the main app
# =================================================================
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("PDF Chat Toolkit")
        self.geometry("1180x760")
        self.configure(fg_color=BG)

        auth_db.init_db()
        app_db.init_db()

        self.current_user_id = None
        self.current_username = None
        self.client = None

        self._queue = queue.Queue()
        self.after(80, self._poll_queue)

        self.container = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        self.container.pack(fill="both", expand=True)

        self._init_api_client()
        self.show_login()

    # ---------- shared background-thread plumbing (used by every page) ----------
    def run_in_background(self, fn, on_done, on_error=None):
        def worker():
            try:
                result = fn()
                self._queue.put(("done", on_done, result))
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                self._queue.put(("error", on_error, exc))
        threading.Thread(target=worker, daemon=True).start()

    def _poll_queue(self):
        try:
            while True:
                kind, callback, payload = self._queue.get_nowait()
                if callback:
                    callback(payload)
        except queue.Empty:
            pass
        self.after(80, self._poll_queue)

    # ---------- API key ----------
    def _init_api_client(self):
        if getattr(sys, "frozen", False):
            app_dir = os.path.dirname(sys.executable)
        else:
            app_dir = os.path.dirname(os.path.abspath(__file__))
        load_dotenv(dotenv_path=os.path.join(app_dir, ".env"))
        api_key = os.environ.get("GEMINI_API_KEY")
        if api_key:
            self.client = genai.Client(api_key=api_key)

    def set_api_key(self, api_key):
        """Called from Settings when the user updates their key at runtime."""
        self.client = genai.Client(api_key=api_key) if api_key else None
        if getattr(sys, "frozen", False):
            app_dir = os.path.dirname(sys.executable)
        else:
            app_dir = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(app_dir, ".env"), "w") as f:
            f.write(f"GEMINI_API_KEY={api_key}\n")

    # ---------- page navigation ----------
    def clear_container(self):
        for w in self.container.winfo_children():
            w.destroy()

    def show_login(self):
        self.clear_container()
        LoginFrame(self.container, self).pack(fill="both", expand=True)

    def show_main(self):
        self.clear_container()
        MainFrame(self.container, self).pack(fill="both", expand=True)

    def logout(self):
        self.current_user_id = None
        self.current_username = None
        self.show_login()


# =================================================================
# Login / Register
# =================================================================
class LoginFrame(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=BG)
        self.app = app
        self.grid_columnconfigure(0, weight=45)
        self.grid_columnconfigure(1, weight=55)
        self.grid_rowconfigure(0, weight=1)

        self._build_brand_panel()
        self._build_form_panel()

    # ---------- left: branding panel ----------
    def _build_brand_panel(self):
        panel = ctk.CTkFrame(self, fg_color=SURFACE, corner_radius=0)
        panel.grid(row=0, column=0, sticky="nswe")

        # subtle accent glow behind the icon, purely decorative
        glow = ctk.CTkFrame(panel, width=220, height=220, corner_radius=110,
                            fg_color=SURFACE_3)
        glow.place(relx=0.5, rely=0.32, anchor="center")

        center = ctk.CTkFrame(panel, fg_color="transparent")
        center.place(relx=0.5, rely=0.5, anchor="center")

        icon_ring = ctk.CTkFrame(center, width=84, height=84, corner_radius=42,
                                 fg_color=SPARK)
        icon_ring.pack(pady=(0, 22))
        icon_ring.pack_propagate(False)
        ctk.CTkLabel(icon_ring, text="\U0001F4C4", font=("Segoe UI", 32),
                     text_color="#1A1200").place(relx=0.5, rely=0.5, anchor="center")

        ctk.CTkLabel(center, text="PDF Chat", font=("Segoe UI", 38, "bold"),
                     text_color=TEXT, justify="center").pack()
        ctk.CTkLabel(center, text="Toolkit", font=("Segoe UI", 38, "bold"),
                     text_color=SPARK, justify="center").pack(pady=(0, 22))

        ctk.CTkFrame(center, width=44, height=3, fg_color=SPARK, corner_radius=2).pack(pady=(0, 22))

        ctk.CTkLabel(center, text="Chat with your PDFs.", font=("Segoe UI", 15),
                     text_color=TEXT_DIM, justify="center").pack()
        ctk.CTkLabel(center, text="Turn documents into knowledge.", font=("Segoe UI", 15),
                     text_color=TEXT_DIM, justify="center").pack(pady=(0, 34))

        badge = ctk.CTkFrame(center, fg_color=SURFACE_2, corner_radius=16)
        badge.pack()
        ctk.CTkLabel(badge, text="\u2728  AI-powered PDF Assistant", font=("Segoe UI", 11, "bold"),
                     text_color=SPARK).pack(padx=16, pady=7)

    # ---------- right: form panel ----------
    def _build_form_panel(self):
        panel = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        panel.grid(row=0, column=1, sticky="nswe")

        card = ctk.CTkFrame(panel, fg_color=SURFACE, corner_radius=20, width=400)
        card.place(relx=0.5, rely=0.5, anchor="center")
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(padx=44, pady=44)

        ctk.CTkLabel(inner, text="Welcome Back", font=("Segoe UI", 27, "bold"),
                     text_color=TEXT).pack(pady=(0, 4))
        ctk.CTkLabel(inner, text="Sign in to continue", font=FONT_DIM,
                     text_color=TEXT_DIM).pack(pady=(0, 30))

        ctk.CTkLabel(inner, text="USERNAME", font=("Segoe UI", 10, "bold"),
                     text_color=TEXT_DIM).pack(anchor="w", pady=(0, 4))
        self.username_entry = ctk.CTkEntry(inner, placeholder_text="Enter your username",
                                            width=340, height=44, corner_radius=10,
                                            fg_color=SURFACE_2, border_width=1,
                                            border_color=BORDER, text_color=TEXT,
                                            font=FONT_BODY)
        self.username_entry.pack(pady=(0, 16))

        ctk.CTkLabel(inner, text="PASSWORD", font=("Segoe UI", 10, "bold"),
                     text_color=TEXT_DIM).pack(anchor="w", pady=(0, 4))
        self.password_entry = ctk.CTkEntry(inner, placeholder_text="Enter your password",
                                            width=340, height=44, corner_radius=10,
                                            show="*", fg_color=SURFACE_2, border_width=1,
                                            border_color=BORDER, text_color=TEXT,
                                            font=FONT_BODY)
        self.password_entry.pack(pady=(0, 8))
        self.password_entry.bind("<Return>", lambda e: self.on_login())

        self.show_pw_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(inner, text="Show password", variable=self.show_pw_var,
                        command=self._toggle_show_password, font=FONT_DIM, text_color=TEXT_DIM,
                        fg_color=SPARK, hover_color=SPARK_HOVER, checkmark_color="#1A1200",
                        border_color=BORDER, checkbox_width=18, checkbox_height=18
                        ).pack(anchor="w", pady=(2, 4))

        self.error_label = ctk.CTkLabel(inner, text="", font=FONT_DIM, text_color=ERROR,
                                        wraplength=340)
        self.error_label.pack(pady=(2, 4))

        ctk.CTkButton(inner, text="Login", width=340, height=46, corner_radius=10,
                     command=self.on_login, fg_color=SPARK, hover_color=SPARK_HOVER,
                     text_color="#1A1200", font=("Segoe UI", 14, "bold")).pack(pady=(16, 12))

        divider = ctk.CTkFrame(inner, fg_color="transparent")
        divider.pack(fill="x", pady=(0, 12))
        ctk.CTkFrame(divider, height=1, fg_color=BORDER).pack(side="left", fill="x", expand=True, padx=(0, 10))
        ctk.CTkLabel(divider, text="or", font=FONT_DIM, text_color=TEXT_DIM).pack(side="left")
        ctk.CTkFrame(divider, height=1, fg_color=BORDER).pack(side="left", fill="x", expand=True, padx=(10, 0))

        ctk.CTkButton(inner, text="Create Account", width=340, height=46, corner_radius=10,
                     command=self.on_register, fg_color="transparent", hover_color=SURFACE_2,
                     text_color=TEXT, border_width=1, border_color=SPARK,
                     font=("Segoe UI", 14, "bold")).pack()

    def _toggle_show_password(self):
        self.password_entry.configure(show="" if self.show_pw_var.get() else "*")

    def on_login(self):
        username = self.username_entry.get().strip()
        password = self.password_entry.get()
        ok, result = auth_db.verify_login(username, password)
        if not ok:
            self.error_label.configure(text=result)
            return
        self.app.current_user_id = result
        self.app.current_username = username
        self.app.show_main()

    def on_register(self):
        username = self.username_entry.get().strip()
        password = self.password_entry.get()
        ok, result = auth_db.register_user(username, password)
        if not ok:
            self.error_label.configure(text=result)
            return
        self.app.current_user_id = result
        self.app.current_username = username
        self.app.show_main()


# =================================================================
# Main shell: sidebar nav + swappable content area, shared PDF state
# =================================================================
class MainFrame(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color=BG)
        self.app = app
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Shared state across pages for the currently-open PDF/chat.
        self.pdf_state = {
            "pdf_path": None, "pages": None, "pdf_name": None, "store": None,
            "history": [], "last_sources": [], "session_id": None, "extra_docs": [],
        }

        self._nav_buttons = {}
        self._build_nav()
        self.content_area = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        self.content_area.grid(row=0, column=1, sticky="nswe")

        self.show_page("dashboard")

    def run_in_background(self, fn, on_done, on_error=None):
        """Delegates to the root App's queue-based background runner, so
        pages can call self.main.run_in_background(...) without needing a
        reference to the App instance directly."""
        self.app.run_in_background(fn, on_done, on_error)

    def _build_nav(self):
        nav = ctk.CTkFrame(self, width=210, fg_color=SURFACE, corner_radius=0)
        nav.grid(row=0, column=0, sticky="nswe")
        nav.grid_propagate(False)

        ctk.CTkLabel(nav, text="\U0001F4C4 PDF Chat", font=FONT_H2, text_color=TEXT
                     ).pack(anchor="w", padx=20, pady=(24, 2))
        ctk.CTkLabel(nav, text=f"Hi, {self.app.current_username}", font=FONT_DIM,
                     text_color=TEXT_DIM).pack(anchor="w", padx=20, pady=(0, 20))

        pages = [("dashboard", "\U0001F3E0  Dashboard"), ("chat", "\U0001F4AC  Chat"),
                 ("quiz", "\U0001F4DD  Quiz"), ("history", "\U0001F4CA  History"),
                 ("settings", "\u2699\uFE0F  Settings")]
        for key, label in pages:
            btn = ctk.CTkButton(nav, text=label, anchor="w", font=FONT_BODY,
                                 fg_color="transparent", hover_color=SURFACE_2,
                                 text_color=TEXT_DIM, command=lambda k=key: self.show_page(k))
            btn.pack(fill="x", padx=10, pady=2)
            self._nav_buttons[key] = btn

        ctk.CTkButton(nav, text="Log out", fg_color=SURFACE_2, hover_color=BORDER,
                      text_color=TEXT_DIM, command=self.app.logout
                      ).pack(side="bottom", fill="x", padx=10, pady=16)

    def show_page(self, key):
        for k, btn in self._nav_buttons.items():
            btn.configure(fg_color=SURFACE_3 if k == key else "transparent",
                          text_color=TEXT if k == key else TEXT_DIM)
        for w in self.content_area.winfo_children():
            w.destroy()

        page_classes = {"dashboard": DashboardPage, "chat": ChatPage, "quiz": QuizPage,
                         "history": HistoryPage, "settings": SettingsPage}
        page_classes[key](self.content_area, self).pack(fill="both", expand=True)


# =================================================================
# Dashboard
# =================================================================
class DashboardPage(ctk.CTkFrame):
    def __init__(self, parent, main):
        super().__init__(parent, fg_color=BG)
        self.main = main

        scroll = ctk.CTkScrollableFrame(self, fg_color=BG)
        scroll.pack(fill="both", expand=True, padx=32, pady=28)
        pad = scroll

        ctk.CTkLabel(pad, text=f"{self._greeting()}, {main.app.current_username}", font=FONT_H1,
                     text_color=TEXT).pack(anchor="w")
        ctk.CTkLabel(pad, text="Chat with a PDF, or turn it into slides.", font=FONT_DIM,
                     text_color=TEXT_DIM).pack(anchor="w", pady=(2, 24))

        sessions = app_db.list_sessions(main.app.current_user_id)
        decks = app_db.list_decks(main.app.current_user_id)
        total_msgs = sum(s["msg_count"] for s in sessions)

        stats_row = ctk.CTkFrame(pad, fg_color="transparent")
        stats_row.pack(fill="x", pady=(0, 24))
        self._stat_card(stats_row, "\U0001F4AC", str(len(sessions)), "Chat sessions").pack(
            side="left", padx=(0, 12))
        self._stat_card(stats_row, "\U0001F4CA", str(len(decks)), "Decks generated").pack(
            side="left", padx=(0, 12))
        self._stat_card(stats_row, "\u2728", str(total_msgs), "Questions answered").pack(side="left")

        ctk.CTkLabel(pad, text="Quick actions", font=FONT_H2, text_color=TEXT
                     ).pack(anchor="w", pady=(0, 10))
        actions_row = ctk.CTkFrame(pad, fg_color="transparent")
        actions_row.pack(fill="x", pady=(0, 28))
        self._action_card(actions_row, "\U0001F4C4", "New Chat", "Open a PDF and start asking",
                          lambda: main.show_page("chat")).pack(side="left", padx=(0, 12))
        self._action_card(actions_row, "\U0001F4CA", "View History", "Past chats & decks",
                          lambda: main.show_page("history")).pack(side="left", padx=(0, 12))
        self._action_card(actions_row, "\u2699\uFE0F", "Settings", "API key & defaults",
                          lambda: main.show_page("settings")).pack(side="left")

        activity = self._build_recent_activity(sessions, decks)
        if activity:
            ctk.CTkLabel(pad, text="Recent activity", font=FONT_H2, text_color=TEXT
                         ).pack(anchor="w", pady=(0, 8))
            for item in activity[:5]:
                row = ctk.CTkFrame(pad, fg_color=SURFACE, corner_radius=10)
                row.pack(fill="x", pady=4)
                icon = "\U0001F4AC" if item["type"] == "chat" else "\U0001F4CA"
                left = ctk.CTkFrame(row, fg_color="transparent")
                left.pack(side="left", padx=16, pady=10)
                ctk.CTkLabel(left, text=f"{icon}  {item['label']}", font=FONT_BODY,
                             text_color=TEXT, anchor="w").pack(anchor="w")
                ctk.CTkLabel(left, text=item["meta"], font=FONT_DIM, text_color=TEXT_DIM,
                             anchor="w").pack(anchor="w")
                ctk.CTkLabel(row, text=item["created_at"], font=FONT_DIM, text_color=TEXT_DIM
                             ).pack(side="right", padx=16)
        else:
            ctk.CTkLabel(pad, text="Nothing here yet -- start a new chat above to get going.",
                        font=FONT_DIM, text_color=TEXT_DIM).pack(anchor="w")

    @staticmethod
    def _greeting():
        import datetime
        hour = datetime.datetime.now().hour
        if hour < 12:
            return "Good morning"
        if hour < 17:
            return "Good afternoon"
        return "Good evening"

    @staticmethod
    def _build_recent_activity(sessions, decks):
        items = []
        for s in sessions:
            items.append({"type": "chat", "label": s["pdf_name"],
                         "meta": f'{s["msg_count"]} messages', "created_at": s["created_at"]})
        for d in decks:
            items.append({"type": "deck", "label": d["filename"],
                         "meta": f'{d["theme"]} \u00b7 {d["slide_count"]} slides',
                         "created_at": d["created_at"]})
        items.sort(key=lambda x: x["created_at"], reverse=True)
        return items

    def _stat_card(self, parent, icon, number, label):
        card = ctk.CTkFrame(parent, fg_color=SURFACE, corner_radius=12, width=170, height=90)
        card.pack_propagate(False)
        top = ctk.CTkFrame(card, fg_color="transparent")
        top.pack(anchor="w", padx=16, pady=(12, 0), fill="x")
        ctk.CTkLabel(top, text=icon, font=("Segoe UI", 16)).pack(side="left")
        ctk.CTkLabel(top, text=number, font=("Segoe UI", 24, "bold"), text_color=SPARK
                     ).pack(side="left", padx=(8, 0))
        ctk.CTkLabel(card, text=label, font=FONT_DIM, text_color=TEXT_DIM).pack(anchor="w", padx=16)
        return card

    def _action_card(self, parent, icon, title, subtitle, command):
        card = ctk.CTkButton(parent, fg_color=SURFACE, hover_color=SURFACE_3, corner_radius=12,
                             width=190, height=90, text="", command=command)
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.place(relx=0.5, rely=0.5, anchor="center")
        ctk.CTkLabel(inner, text=icon, font=("Segoe UI", 22)).pack()
        ctk.CTkLabel(inner, text=title, font=("Segoe UI", 13, "bold"), text_color=TEXT).pack()
        ctk.CTkLabel(inner, text=subtitle, font=("Segoe UI", 10), text_color=TEXT_DIM).pack()
        return card


# =================================================================
# Chat (open PDF, ask questions, generate slides) -- persists to DB
# =================================================================
class ChatPage(ctk.CTkFrame):
    def __init__(self, parent, main):
        super().__init__(parent, fg_color=BG)
        self.main = main
        self.app = main.app
        self.state = main.pdf_state

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_chat_area()

        if self.state["pdf_name"]:
            self.pdf_label.configure(text=f'\u2713 {self.state["pdf_name"]}')
        self._replay_history()

    def _build_sidebar(self):
        sidebar = ctk.CTkFrame(self, width=280, fg_color=SURFACE, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nswe")
        sidebar.grid_propagate(False)

        ctk.CTkButton(sidebar, text="Open PDF...", command=self.on_open_pdf,
                      fg_color=SPARK, hover_color=SPARK_HOVER, text_color="#1A1200",
                      font=("Segoe UI", 13, "bold")).pack(fill="x", padx=18, pady=(20, 8))

        self.pdf_label = ctk.CTkLabel(sidebar, text="No PDF loaded", font=FONT_DIM,
                                       text_color=TEXT_DIM, wraplength=240, justify="left")
        self.pdf_label.pack(anchor="w", padx=18, pady=(0, 6))

        # Multi-PDF: additional documents loaded into the SAME session,
        # shown as a small removable list. Ask a question that spans all
        # of them -- see on_ask() and multi_pdf.py.
        self.docs_list_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        self.docs_list_frame.pack(fill="x", padx=18)

        self.add_pdf_btn = ctk.CTkButton(sidebar, text="+ Add Another PDF", command=self.on_add_pdf,
                                          fg_color="transparent", hover_color=SURFACE_2,
                                          text_color=TEXT_DIM, border_width=1, border_color=BORDER,
                                          font=FONT_DIM, height=30)
        self.add_pdf_btn.pack(fill="x", padx=18, pady=(6, 18))
        if not self.state["pdf_path"]:
            self.add_pdf_btn.configure(state="disabled")
        self._refresh_docs_display()

        ctk.CTkFrame(sidebar, height=1, fg_color=BORDER).pack(fill="x", padx=18, pady=(0, 16))
        ctk.CTkLabel(sidebar, text="SLIDES", font=("Segoe UI", 11, "bold"),
                     text_color=TEXT_DIM).pack(anchor="w", padx=18)

        settings = app_db.get_settings(self.app.current_user_id)

        ctk.CTkLabel(sidebar, text="Language", font=FONT_DIM, text_color=TEXT_DIM
                     ).pack(anchor="w", padx=18, pady=(10, 2))
        self.language_var = ctk.StringVar(value=settings["default_language"])
        ctk.CTkSegmentedButton(sidebar, values=["English", "Tamil"], variable=self.language_var,
                                fg_color=SURFACE_2, selected_color=SPARK,
                                selected_hover_color=SPARK_HOVER, unselected_color=SURFACE_2,
                                text_color=TEXT).pack(fill="x", padx=18)

        ctk.CTkLabel(sidebar, text="Theme", font=FONT_DIM, text_color=TEXT_DIM
                     ).pack(anchor="w", padx=18, pady=(14, 2))
        self.theme_var = ctk.StringVar(value=settings["default_theme"])
        ctk.CTkOptionMenu(sidebar, values=list(THEMES.keys()), variable=self.theme_var,
                          fg_color=SURFACE_2, button_color=SURFACE_2, button_hover_color=BORDER,
                          text_color=TEXT).pack(fill="x", padx=18)

        ctk.CTkLabel(sidebar, text="Slide count", font=FONT_DIM, text_color=TEXT_DIM
                     ).pack(anchor="w", padx=18, pady=(14, 2))
        self.slide_count_var = ctk.StringVar(value="12")
        ctk.CTkEntry(sidebar, textvariable=self.slide_count_var, fg_color=SURFACE_2,
                     border_color=BORDER, text_color=TEXT).pack(fill="x", padx=18)

        self.slides_btn = ctk.CTkButton(sidebar, text="Generate Slides",
                                         command=self.on_generate_slides,
                                         fg_color=SURFACE_2, hover_color=BORDER,
                                         border_width=1, border_color=SPARK, text_color=TEXT,
                                         font=("Segoe UI", 13, "bold"))
        self.slides_btn.pack(fill="x", padx=18, pady=(16, 8))

        self.slides_status = ctk.CTkLabel(sidebar, text="", font=FONT_DIM, text_color=TEXT_DIM,
                                           wraplength=240, justify="left")
        self.slides_status.pack(anchor="w", padx=18)

        if not self.app.client:
            self.slides_btn.configure(state="disabled")

    def _build_chat_area(self):
        main_area = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        main_area.grid(row=0, column=1, sticky="nswe")
        main_area.grid_rowconfigure(0, weight=1)
        main_area.grid_columnconfigure(0, weight=1)

        self.chat_scroll = ctk.CTkScrollableFrame(main_area, fg_color=BG)
        self.chat_scroll.grid(row=0, column=0, sticky="nswe", padx=16, pady=(16, 8))
        self.chat_scroll.grid_columnconfigure(0, weight=1)

        if not self.state["pdf_path"]:
            self._add_system_bubble("Open a PDF to get started. Ask it anything, or use "
                                     "Generate Slides any time -- no need to wait for chat "
                                     "to be ready first.")

        self.chat_status = ctk.CTkLabel(main_area, text="", font=FONT_DIM, text_color=TEXT_DIM,
                                         anchor="w")
        self.chat_status.grid(row=1, column=0, sticky="w", padx=20)

        input_row = ctk.CTkFrame(main_area, fg_color=SURFACE, corner_radius=10)
        input_row.grid(row=2, column=0, sticky="we", padx=16, pady=(4, 16))
        input_row.grid_columnconfigure(0, weight=1)

        self.question_entry = ctk.CTkEntry(input_row, placeholder_text="Ask something about the PDF...",
                                            fg_color=SURFACE, border_width=0, text_color=TEXT,
                                            font=FONT_BODY, height=44)
        self.question_entry.grid(row=0, column=0, sticky="we", padx=(12, 8), pady=8)
        self.question_entry.bind("<Return>", lambda e: self.on_ask())

        self.send_btn = ctk.CTkButton(input_row, text="Send", width=80, command=self.on_ask,
                                       fg_color=SPARK, hover_color=SPARK_HOVER,
                                       text_color="#1A1200", font=("Segoe UI", 13, "bold"))
        self.send_btn.grid(row=0, column=1, padx=(0, 8), pady=8)

        if not self.app.client:
            self.send_btn.configure(state="disabled")
            self._add_error_bubble("No Gemini API key set. Add one in Settings first.")

    def _replay_history(self):
        if not self.state["session_id"]:
            return
        for msg in app_db.get_session_messages(self.state["session_id"]):
            if msg["role"] == "user":
                self._add_user_bubble(msg["content"])
            else:
                self._add_ai_bubble(msg["content"], sources_str=msg["sources"])

    # ---------- bubbles ----------
    def _add_user_bubble(self, text):
        row = ctk.CTkFrame(self.chat_scroll, fg_color="transparent")
        row.grid(sticky="we", pady=6)
        row.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(row, text=text, font=FONT_BODY, text_color=TEXT, fg_color=BUBBLE_USER,
                     corner_radius=12, justify="left", wraplength=520, anchor="w", padx=14, pady=10
                     ).grid(sticky="e")
        self.chat_scroll._parent_canvas.yview_moveto(1.0)

    def _add_system_bubble(self, text):
        ctk.CTkLabel(self.chat_scroll, text=text, font=("Segoe UI", 12, "italic"),
                     text_color=TEXT_DIM, wraplength=560, justify="left").grid(sticky="w", pady=8)

    def _add_error_bubble(self, text):
        ctk.CTkLabel(self.chat_scroll, text=f"\u26a0 {text}", font=FONT_BODY, text_color=ERROR,
                     wraplength=560, justify="left").grid(sticky="w", pady=6)

    def _add_ai_bubble(self, text, sources=None, sources_str=None):
        row = ctk.CTkFrame(self.chat_scroll, fg_color="transparent")
        row.grid(sticky="we", pady=6)
        row.grid_columnconfigure(0, weight=1)

        box = ctk.CTkTextbox(row, fg_color=BUBBLE_AI, corner_radius=12, wrap="word",
                              font=FONT_BODY, text_color=TEXT, border_width=0,
                              activate_scrollbars=False)
        box.grid(sticky="we", padx=(0, 80), pady=(0, 2))

        tk_text = box._textbox
        tk_text.tag_configure("bold", font=("Segoe UI", 13, "bold"), foreground=SPARK)
        tk_text.tag_configure("normal", font=("Segoe UI", 13), foreground=TEXT)
        tk_text.tag_configure("bullet", lmargin1=22, lmargin2=38)

        for is_bullet, segments in parse_text(text):
            line_start = tk_text.index("end-1c")
            if is_bullet:
                tk_text.insert("end", "\u2022  ", "normal")
            for seg_text, is_bold in segments:
                if seg_text:
                    tk_text.insert("end", seg_text, "bold" if is_bold else "normal")
            tk_text.insert("end", "\n")
            if is_bullet:
                tk_text.tag_add("bullet", f"{line_start} linestart", f"{line_start} lineend +1c")

        box.configure(state="disabled")
        box.update_idletasks()
        try:
            display_lines = tk_text.count("1.0", "end", "displaylines")[0]
        except (TypeError, IndexError):
            display_lines = text.count("\n") + 1
        box.configure(height=max(36, display_lines * 21 + 20))

        pages_str = sources_str
        if pages_str is None and sources:
            pages_str = ", ".join(sorted(
                {str(p) for chunk, _ in sources for p in chunk["pages"]}, key=lambda x: int(x)))
        if pages_str:
            ctk.CTkLabel(row, text=f"Sources: p. {pages_str}", font=("Segoe UI", 10),
                         text_color=TEXT_DIM, anchor="w").grid(sticky="w", pady=(2, 0))

        self.chat_scroll._parent_canvas.yview_moveto(1.0)

    # ---------- open PDF (primary -- resets to a fresh session) ----------
    def on_open_pdf(self):
        path = filedialog.askopenfilename(title="Choose a PDF", filetypes=[("PDF files", "*.pdf")])
        if not path:
            return
        self.pdf_label.configure(text=f"Loading {os.path.basename(path)}...")

        def work():
            logs = []
            pages = chatpdf.open_pdf(path, log=lambda m, l="info": logs.append((l, m)))
            return path, pages, logs

        def done(result):
            path, pages, logs = result
            if pages is None:
                err = next((m for l, m in logs if l == "error"), "Couldn't open that PDF.")
                self.pdf_label.configure(text="No PDF loaded")
                self._add_error_bubble(err)
                return
            self.state.update(pdf_path=path, pages=pages, pdf_name=os.path.basename(path),
                               store=None, history=[], last_sources=[], extra_docs=[])
            self.state["session_id"] = app_db.create_session(self.app.current_user_id,
                                                               os.path.basename(path))
            self.pdf_label.configure(text=f"\u2713 {os.path.basename(path)}  ({len(pages)} pages)")
            self.add_pdf_btn.configure(state="normal")
            self._refresh_docs_display()
            for w in self.chat_scroll.winfo_children():
                w.destroy()
            self._add_system_bubble(f'Loaded "{os.path.basename(path)}". Ask a question, or '
                                     f"click Generate Slides -- both work independently. "
                                     f'Use "+ Add Another PDF" to chat across multiple documents.')

        self.main.run_in_background(work, done)

    # ---------- multi-PDF: add / remove extra documents ----------
    def on_add_pdf(self):
        path = filedialog.askopenfilename(title="Add another PDF", filetypes=[("PDF files", "*.pdf")])
        if not path:
            return
        name = os.path.basename(path)
        if name == self.state["pdf_name"] or any(d["name"] == name for d in self.state["extra_docs"]):
            self._add_error_bubble(f'"{name}" is already loaded in this session.')
            return

        def work():
            logs = []
            pages = chatpdf.open_pdf(path, log=lambda m, l="info": logs.append((l, m)))
            return name, pages, logs

        def done(result):
            name, pages, logs = result
            if pages is None:
                err = next((m for l, m in logs if l == "error"), "Couldn't open that PDF.")
                self._add_error_bubble(err)
                return
            self.state["extra_docs"].append({"name": name, "pages": pages})
            self.state["store"] = None  # combined index must rebuild to include the new doc
            self._refresh_docs_display()
            self._add_system_bubble(f'Added "{name}" -- questions can now draw from both '
                                     f"documents together.")

        self.main.run_in_background(work, done)

    def on_remove_extra_doc(self, index):
        del self.state["extra_docs"][index]
        self.state["store"] = None  # index must rebuild without the removed doc
        self._refresh_docs_display()

    def _refresh_docs_display(self):
        for w in self.docs_list_frame.winfo_children():
            w.destroy()
        for i, doc in enumerate(self.state["extra_docs"]):
            row = ctk.CTkFrame(self.docs_list_frame, fg_color=SURFACE_2, corner_radius=6)
            row.pack(fill="x", pady=2)
            ctk.CTkLabel(row, text=f'+ {doc["name"]}', font=("Segoe UI", 11), text_color=TEXT_DIM,
                        anchor="w").pack(side="left", padx=8, pady=4, fill="x", expand=True)
            ctk.CTkButton(row, text="\u2715", width=22, height=22, fg_color="transparent",
                         hover_color=BORDER, text_color=TEXT_DIM,
                         command=lambda idx=i: self.on_remove_extra_doc(idx)).pack(side="right", padx=4)

    # ---------- ask a question ----------
    def on_ask(self):
        question = self.question_entry.get().strip()
        if not question:
            return
        if not self.state["pdf_path"]:
            self._add_error_bubble("Open a PDF first.")
            return

        self.question_entry.delete(0, "end")
        self._add_user_bubble(question)
        self.send_btn.configure(state="disabled", text="...")
        self.chat_status.configure(text="Thinking...")
        app_db.add_message(self.state["session_id"], "user", question)

        is_multi = len(self.state["extra_docs"]) > 0

        def gui_log(msg, level="info"):
            self.main.app._queue.put(("done", lambda _: self.chat_status.configure(text=msg), None))

        def embed_progress(done_n, total_n):
            self.main.app._queue.put(("done", lambda _: self.chat_status.configure(
                text=f"Embedding for search: {done_n}/{total_n} chunks..."), None))

        def work():
            if is_multi:
                import multi_pdf
                store = self.state["store"]
                if store is None:
                    docs = [{"name": self.state["pdf_name"], "pages": self.state["pages"]}]
                    docs.extend(self.state["extra_docs"])
                    self.main.app._queue.put(("done", lambda _: self.chat_status.configure(
                        text=f"Building combined index across {len(docs)} documents..."), None))
                    store = multi_pdf.build_combined_index(self.app.client, docs,
                                                            progress_callback=embed_progress)
                    self.state["store"] = store
                answer = multi_pdf.answer_multi_question(self.app.client, store, question,
                                                          self.state["history"], self.state["last_sources"])
            else:
                store = chatpdf.ensure_chat_index(self.app.client, self.state["pdf_path"],
                                                   self.state["pages"], self.state["store"],
                                                   log=gui_log, progress_callback=embed_progress)
                self.state["store"] = store
                answer = chatpdf.answer_question(self.app.client, store, question,
                                                  self.state["history"], self.state["last_sources"])
            return answer, list(self.state["last_sources"])

        def done(result):
            answer, sources = result
            if is_multi:
                import multi_pdf
                pages_str = multi_pdf.format_sources(sources)
            else:
                pages_str = ", ".join(sorted(
                    {str(p) for chunk, _ in sources for p in chunk["pages"]}, key=lambda x: int(x)))
            self._add_ai_bubble(answer, sources_str=pages_str)
            app_db.add_message(self.state["session_id"], "assistant", answer, pages_str)
            self.send_btn.configure(state="normal", text="Send")
            self.chat_status.configure(text="")

        def error(exc):
            self._add_error_bubble(f"Something went wrong: {exc}")
            self.send_btn.configure(state="normal", text="Send")
            self.chat_status.configure(text="")

        self.main.run_in_background(work, done, error)

    # ---------- generate slides ----------
    def on_generate_slides(self):
        if not self.state["pdf_path"]:
            self._add_error_bubble("Open a PDF first.")
            return

        # Read every Tkinter variable HERE, on the main thread -- Tkinter
        # variables are not safe to read from a background thread (raises
        # "main thread is not in main loop"). The captured plain Python
        # values below are what the background thread actually uses.
        language_label = self.language_var.get()
        language = "ta" if language_label == "Tamil" else "en"
        theme = self.theme_var.get()
        try:
            count = max(3, min(30, int(self.slide_count_var.get())))
        except ValueError:
            count = 12

        app_db.save_settings(self.app.current_user_id, theme, language_label)

        self.slides_btn.configure(state="disabled", text="Generating...")
        self.slides_status.configure(text="Preparing...", text_color=TEXT_DIM)

        def on_progress(done, total):
            self.main.app._queue.put(("done", lambda _: self.slides_status.configure(
                text=f"Summarized {done}/{total} sections..."), None))

        def work():
            output_path = slide_export.generate_slides(
                self.app.client, self.state["pages"], self.state["pdf_path"],
                target_slides=count, language=language, theme=theme,
                progress_callback=on_progress,
            )
            with open(output_path, "rb") as f:
                pptx_bytes = f.read()
            filename = os.path.basename(output_path)
            os.remove(output_path)
            app_db.save_deck(self.app.current_user_id, filename, pptx_bytes,
                              self.state["pdf_name"], THEME_LABELS[theme],
                              language_label, count)
            return filename

        def done(filename):
            self.slides_status.configure(text=f"\u2713 Saved: {filename}", text_color=SUCCESS)
            self._add_system_bubble(f"Slides ready -- see it in the History tab: {filename}")
            self.slides_btn.configure(state="normal", text="Generate Slides")

        def error(exc):
            msg = "File is open elsewhere." if isinstance(exc, PermissionError) else str(exc)
            self.slides_status.configure(text=f"Failed: {msg}", text_color=ERROR)
            self.slides_btn.configure(state="normal", text="Generate Slides")

        self.main.run_in_background(work, done, error)


# =================================================================
# Quiz (generate from the currently-open PDF, take it, see results)
# =================================================================
class QuizPage(ctk.CTkFrame):
    def __init__(self, parent, main):
        super().__init__(parent, fg_color=BG)
        self.main = main
        self.app = main.app

        self.questions = []
        self.user_answers = {}   # question index -> selected letter
        self.current_index = 0
        self.radio_var = None

        self.root_pad = ctk.CTkFrame(self, fg_color=BG)
        self.root_pad.pack(fill="both", expand=True, padx=32, pady=28)
        self._build_setup_view()

    def _clear(self):
        for w in self.root_pad.winfo_children():
            w.destroy()

    # ---------- setup: choose question count + language, generate ----------
    def _build_setup_view(self):
        self._clear()
        ctk.CTkLabel(self.root_pad, text="Quiz", font=FONT_H1, text_color=TEXT).pack(anchor="w")

        pdf_name = self.main.pdf_state.get("pdf_name")
        if not pdf_name or not self.main.pdf_state.get("pages"):
            ctk.CTkLabel(self.root_pad, text="Open a PDF from the Chat page first, then come "
                                              "back here to generate a quiz from it.",
                        font=FONT_DIM, text_color=TEXT_DIM, wraplength=500
                        ).pack(anchor="w", pady=(8, 0))
            return

        ctk.CTkLabel(self.root_pad, text=f'Generate a quiz from "{pdf_name}"', font=FONT_DIM,
                     text_color=TEXT_DIM).pack(anchor="w", pady=(2, 26))

        card = ctk.CTkFrame(self.root_pad, fg_color=SURFACE, corner_radius=12)
        card.pack(fill="x")
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(padx=24, pady=24, fill="x")

        ctk.CTkLabel(inner, text="Number of questions", font=FONT_DIM, text_color=TEXT_DIM
                     ).pack(anchor="w", pady=(0, 4))
        self.count_var = ctk.StringVar(value="10")
        ctk.CTkEntry(inner, textvariable=self.count_var, width=120, fg_color=SURFACE_2,
                     border_color=BORDER, text_color=TEXT).pack(anchor="w", pady=(0, 16))

        ctk.CTkLabel(inner, text="Language", font=FONT_DIM, text_color=TEXT_DIM
                     ).pack(anchor="w", pady=(0, 4))
        self.language_var = ctk.StringVar(value="English")
        ctk.CTkSegmentedButton(inner, values=["English", "Tamil"], variable=self.language_var,
                               fg_color=SURFACE_2, selected_color=SPARK,
                               selected_hover_color=SPARK_HOVER, unselected_color=SURFACE_2,
                               text_color=TEXT).pack(anchor="w", pady=(0, 20))

        self.generate_btn = ctk.CTkButton(inner, text="Generate Quiz", command=self.on_generate,
                                          fg_color=SPARK, hover_color=SPARK_HOVER,
                                          text_color="#1A1200", font=("Segoe UI", 13, "bold"))
        self.generate_btn.pack(anchor="w")

        self.status_label = ctk.CTkLabel(self.root_pad, text="", font=FONT_DIM, text_color=TEXT_DIM)
        self.status_label.pack(anchor="w", pady=(12, 0))

    def on_generate(self):
        try:
            count = max(3, min(25, int(self.count_var.get())))
        except ValueError:
            count = 10
        language_label = self.language_var.get()
        language = "ta" if language_label == "Tamil" else "en"
        pages = self.main.pdf_state["pages"]
        pdf_name = self.main.pdf_state["pdf_name"]

        self.generate_btn.configure(state="disabled", text="Generating...")
        self.status_label.configure(text="Preparing...")

        def on_progress(done, total):
            self.main.app._queue.put(("done", lambda _: self.status_label.configure(
                text=f"Generated questions for {done}/{total} sections..."), None))

        def work():
            import quiz_generator
            questions = quiz_generator.generate_quiz(self.app.client, pages, num_questions=count,
                                                      language=language, progress_callback=on_progress)
            quiz_id = app_db.save_quiz(self.app.current_user_id, pdf_name, language_label, questions)
            return questions, quiz_id

        def done(result):
            questions, quiz_id = result
            self.questions = questions
            self.user_answers = {}
            self.current_index = 0
            self._build_question_view()

        def error(exc):
            self.generate_btn.configure(state="normal", text="Generate Quiz")
            self.status_label.configure(text=f"Failed: {exc}", text_color=ERROR)

        self.main.run_in_background(work, done, error)

    # ---------- taking the quiz, one question at a time ----------
    def _build_question_view(self):
        self._clear()
        q = self.questions[self.current_index]
        total = len(self.questions)

        ctk.CTkLabel(self.root_pad, text=f"Question {self.current_index + 1} of {total}",
                     font=FONT_DIM, text_color=TEXT_DIM).pack(anchor="w")

        card = ctk.CTkFrame(self.root_pad, fg_color=SURFACE, corner_radius=12)
        card.pack(fill="x", pady=(8, 0))
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(padx=28, pady=28, fill="x")

        ctk.CTkLabel(inner, text=q["question"], font=("Segoe UI", 16, "bold"), text_color=TEXT,
                     wraplength=560, justify="left").pack(anchor="w", pady=(0, 18))

        self.radio_var = ctk.StringVar(value=self.user_answers.get(self.current_index, ""))
        for letter in ("A", "B", "C", "D"):
            ctk.CTkRadioButton(inner, text=f"{letter}.  {q['options'][letter]}", value=letter,
                              variable=self.radio_var, font=FONT_BODY, text_color=TEXT,
                              fg_color=SPARK, hover_color=SPARK_HOVER, border_color=BORDER
                              ).pack(anchor="w", pady=6)

        nav = ctk.CTkFrame(self.root_pad, fg_color="transparent")
        nav.pack(fill="x", pady=(20, 0))
        if self.current_index > 0:
            ctk.CTkButton(nav, text="\u2190 Back", width=100, fg_color=SURFACE_2, hover_color=BORDER,
                         text_color=TEXT, command=self._go_back).pack(side="left")
        next_text = "Submit Quiz" if self.current_index == total - 1 else "Next \u2192"
        ctk.CTkButton(nav, text=next_text, width=140, fg_color=SPARK, hover_color=SPARK_HOVER,
                     text_color="#1A1200", font=("Segoe UI", 13, "bold"),
                     command=self._go_next).pack(side="right")

    def _go_back(self):
        self.user_answers[self.current_index] = self.radio_var.get()
        self.current_index -= 1
        self._build_question_view()

    def _go_next(self):
        self.user_answers[self.current_index] = self.radio_var.get()
        if self.current_index < len(self.questions) - 1:
            self.current_index += 1
            self._build_question_view()
        else:
            self._build_results_view()

    # ---------- results ----------
    def _build_results_view(self):
        self._clear()
        total = len(self.questions)
        correct_count = sum(1 for i, q in enumerate(self.questions)
                            if self.user_answers.get(i) == q["correct"])

        ctk.CTkLabel(self.root_pad, text=f"Score: {correct_count} / {total}", font=FONT_H1,
                     text_color=SPARK if correct_count >= total * 0.6 else TEXT
                     ).pack(anchor="w", pady=(0, 20))

        scroll = ctk.CTkScrollableFrame(self.root_pad, fg_color="transparent")
        scroll.pack(fill="both", expand=True)

        for i, q in enumerate(self.questions):
            user_ans = self.user_answers.get(i)
            is_correct = user_ans == q["correct"]
            card = ctk.CTkFrame(scroll, fg_color=SURFACE, corner_radius=10,
                               border_width=1, border_color=SUCCESS if is_correct else ERROR)
            card.pack(fill="x", pady=6)
            inner = ctk.CTkFrame(card, fg_color="transparent")
            inner.pack(padx=18, pady=14, fill="x")

            icon = "\u2713" if is_correct else "\u2717"
            ctk.CTkLabel(inner, text=f"{icon}  Q{i+1}. {q['question']}", font=("Segoe UI", 13, "bold"),
                        text_color=SUCCESS if is_correct else ERROR, wraplength=600, justify="left"
                        ).pack(anchor="w")
            your_ans_text = f"{user_ans}. {q['options'].get(user_ans, '(no answer)')}" if user_ans else "(skipped)"
            ctk.CTkLabel(inner, text=f"Your answer: {your_ans_text}", font=FONT_DIM,
                        text_color=TEXT_DIM, wraplength=600, justify="left").pack(anchor="w", pady=(4, 0))
            if not is_correct:
                ctk.CTkLabel(inner, text=f"Correct answer: {q['correct']}. {q['options'][q['correct']]}",
                            font=FONT_DIM, text_color=SUCCESS, wraplength=600, justify="left"
                            ).pack(anchor="w", pady=(2, 0))
            if q.get("explanation"):
                ctk.CTkLabel(inner, text=q["explanation"], font=("Segoe UI", 11, "italic"),
                            text_color=TEXT_DIM, wraplength=600, justify="left").pack(anchor="w", pady=(4, 0))

        ctk.CTkButton(self.root_pad, text="Generate Another Quiz", command=self._build_setup_view,
                     fg_color=SURFACE_2, hover_color=BORDER, text_color=TEXT
                     ).pack(anchor="w", pady=(16, 0))


# =================================================================
# History (persistent chat sessions + slide decks)
# =================================================================
class HistoryPage(ctk.CTkFrame):
    def __init__(self, parent, main):
        super().__init__(parent, fg_color=BG)
        self.main = main
        self.app = main.app

        pad = ctk.CTkFrame(self, fg_color=BG)
        pad.pack(fill="both", expand=True, padx=32, pady=28)

        ctk.CTkLabel(pad, text="History", font=FONT_H1, text_color=TEXT).pack(anchor="w")
        ctk.CTkLabel(pad, text="Everything here is saved on this PC -- still here next time "
                                "you log in.", font=FONT_DIM, text_color=TEXT_DIM
                     ).pack(anchor="w", pady=(2, 20))

        sessions = app_db.list_sessions(self.app.current_user_id)
        decks = app_db.list_decks(self.app.current_user_id)

        tabs = ctk.CTkTabview(pad, fg_color=SURFACE, segmented_button_selected_color=SPARK,
                              segmented_button_selected_hover_color=SPARK_HOVER)
        tabs.pack(fill="both", expand=True)
        tab_chats = tabs.add(f"\U0001F4AC Chat Sessions ({len(sessions)})")
        tab_decks = tabs.add(f"\U0001F4CA Slide Decks ({len(decks)})")

        self._build_sessions_tab(tab_chats, sessions)
        self._build_decks_tab(tab_decks, decks)

    def _search_box(self, parent, placeholder, on_change):
        entry = ctk.CTkEntry(parent, placeholder_text=placeholder, fg_color=SURFACE_2,
                             border_color=BORDER, text_color=TEXT)
        entry.pack(fill="x", padx=4, pady=(4, 10))
        entry.bind("<KeyRelease>", lambda e: on_change(entry.get().strip().lower()))
        return entry

    def _empty_state(self, parent, icon, text):
        box = ctk.CTkFrame(parent, fg_color="transparent")
        box.pack(fill="x", pady=40)
        ctk.CTkLabel(box, text=icon, font=("Segoe UI", 34)).pack()
        ctk.CTkLabel(box, text=text, font=FONT_DIM, text_color=TEXT_DIM).pack(pady=(6, 0))

    def _build_sessions_tab(self, parent, sessions):
        search_row = ctk.CTkFrame(parent, fg_color="transparent")
        search_row.pack(fill="x")
        scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        scroll.pack(fill="both", expand=True, padx=4, pady=4)

        if not sessions:
            self._empty_state(scroll, "\U0001F4AC", "No chat sessions yet -- open a PDF from "
                                                      "the Chat page to start one.")
            return

        def render(filter_text=""):
            for w in scroll.winfo_children():
                w.destroy()
            filtered = [s for s in sessions if filter_text in s["pdf_name"].lower()] if filter_text else sessions
            if not filtered:
                self._empty_state(scroll, "\U0001F50D", "No sessions match your search.")
                return
            for s in filtered:
                self._session_row(scroll, s)

        self._search_box(search_row, "Search by PDF name...", render)
        render()

    def _session_row(self, parent, s):
        row = ctk.CTkFrame(parent, fg_color=SURFACE_2, corner_radius=10)
        row.pack(fill="x", pady=4)
        info = ctk.CTkFrame(row, fg_color="transparent")
        info.pack(side="left", fill="x", expand=True, padx=14, pady=10)
        ctk.CTkLabel(info, text=f'\U0001F4C4  {s["pdf_name"]}', font=FONT_BODY,
                     text_color=TEXT, anchor="w").pack(anchor="w")
        ctk.CTkLabel(info, text=f'{s["msg_count"]} messages \u00b7 {s["created_at"]}',
                     font=FONT_DIM, text_color=TEXT_DIM, anchor="w").pack(anchor="w")
        ctk.CTkButton(row, text="Reopen", width=90, fg_color=SURFACE_3, hover_color=BORDER,
                     text_color=TEXT, command=lambda sid=s["id"], name=s["pdf_name"]:
                     self._reopen_session(sid, name)).pack(side="right", padx=8)
        ctk.CTkButton(row, text="Delete", width=70, fg_color="transparent",
                     hover_color=SURFACE_3, text_color=ERROR,
                     command=lambda sid=s["id"]: self._delete_session(sid)
                     ).pack(side="right", padx=4)

    def _reopen_session(self, session_id, pdf_name):
        # Reopening replays past messages, but re-embedding the original
        # PDF requires the file to be re-opened (its path isn't persisted
        # -- only its name and message history are). Practically: use this
        # to review past Q&A, and Open PDF again from Chat to continue it.
        self.main.pdf_state.update(session_id=session_id, pdf_name=pdf_name, pdf_path=None,
                                    pages=None, store=None, history=[], last_sources=[],
                                    extra_docs=[])
        self.main.show_page("chat")

    def _delete_session(self, session_id):
        app_db.delete_session(session_id)
        self.main.show_page("history")

    def _build_decks_tab(self, parent, decks):
        search_row = ctk.CTkFrame(parent, fg_color="transparent")
        search_row.pack(fill="x")
        scroll = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        scroll.pack(fill="both", expand=True, padx=4, pady=4)

        if not decks:
            self._empty_state(scroll, "\U0001F4CA", "No decks generated yet -- use Generate "
                                                      "Slides from the Chat page.")
            return

        def render(filter_text=""):
            for w in scroll.winfo_children():
                w.destroy()
            filtered = [d for d in decks if filter_text in d["filename"].lower()
                       or filter_text in d["source_pdf"].lower()] if filter_text else decks
            if not filtered:
                self._empty_state(scroll, "\U0001F50D", "No decks match your search.")
                return
            for d in filtered:
                self._deck_row(scroll, d)

        self._search_box(search_row, "Search by filename or source PDF...", render)
        render()

    def _deck_row(self, parent, d):
        row = ctk.CTkFrame(parent, fg_color=SURFACE_2, corner_radius=10)
        row.pack(fill="x", pady=4)
        info = ctk.CTkFrame(row, fg_color="transparent")
        info.pack(side="left", fill="x", expand=True, padx=14, pady=10)
        ctk.CTkLabel(info, text=f'\U0001F4CA  {d["filename"]}', font=FONT_BODY,
                     text_color=TEXT, anchor="w").pack(anchor="w")
        ctk.CTkLabel(info, text=f'{d["source_pdf"]} \u00b7 {d["theme"]} \u00b7 {d["language"]} '
                                 f'\u00b7 {d["slide_count"]} slides \u00b7 {d["created_at"]}',
                     font=FONT_DIM, text_color=TEXT_DIM, anchor="w").pack(anchor="w")
        ctk.CTkButton(row, text="Save As...", width=100, fg_color=SURFACE_3, hover_color=BORDER,
                     text_color=TEXT, command=lambda did=d["id"], fname=d["filename"]:
                     self._save_deck_as(did, fname)).pack(side="right", padx=8)
        ctk.CTkButton(row, text="Delete", width=70, fg_color="transparent",
                     hover_color=SURFACE_3, text_color=ERROR,
                     command=lambda did=d["id"]: self._delete_deck(did)
                     ).pack(side="right", padx=4)

    def _save_deck_as(self, deck_id, filename):
        path = filedialog.asksaveasfilename(defaultextension=".pptx", initialfile=filename,
                                            filetypes=[("PowerPoint files", "*.pptx")])
        if not path:
            return
        pptx_bytes = app_db.get_deck_bytes(deck_id)
        with open(path, "wb") as f:
            f.write(pptx_bytes)

    def _delete_deck(self, deck_id):
        app_db.delete_deck(deck_id)
        self.main.show_page("history")


# =================================================================
# Settings
# =================================================================
class SettingsPage(ctk.CTkFrame):
    def __init__(self, parent, main):
        super().__init__(parent, fg_color=BG)
        self.main = main
        self.app = main.app

        pad = ctk.CTkFrame(self, fg_color=BG)
        pad.pack(fill="both", expand=True, padx=32, pady=28)

        ctk.CTkLabel(pad, text="Settings", font=FONT_H1, text_color=TEXT).pack(anchor="w", pady=(0, 20))

        card = ctk.CTkFrame(pad, fg_color=SURFACE, corner_radius=12)
        card.pack(fill="x", pady=(0, 16))
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=20, pady=18)

        ctk.CTkLabel(inner, text="Gemini API key", font=FONT_H2, text_color=TEXT
                     ).pack(anchor="w")
        status = "A key is currently loaded." if self.app.client else "No key set."
        ctk.CTkLabel(inner, text=status, font=FONT_DIM,
                     text_color=SUCCESS if self.app.client else ERROR).pack(anchor="w", pady=(2, 10))

        self.key_entry = ctk.CTkEntry(inner, placeholder_text="Paste a new Gemini API key here",
                                      show="*", width=400, fg_color=SURFACE_2, border_color=BORDER)
        self.key_entry.pack(anchor="w", pady=(0, 8))
        ctk.CTkButton(inner, text="Save key", fg_color=SPARK, hover_color=SPARK_HOVER,
                     text_color="#1A1200", command=self.on_save_key).pack(anchor="w")
        self.key_status = ctk.CTkLabel(inner, text="", font=FONT_DIM, text_color=SUCCESS)
        self.key_status.pack(anchor="w", pady=(6, 0))

        card2 = ctk.CTkFrame(pad, fg_color=SURFACE, corner_radius=12)
        card2.pack(fill="x", pady=(0, 16))
        inner2 = ctk.CTkFrame(card2, fg_color="transparent")
        inner2.pack(fill="x", padx=20, pady=18)

        ctk.CTkLabel(inner2, text="Defaults for new decks", font=FONT_H2, text_color=TEXT
                     ).pack(anchor="w", pady=(0, 10))
        settings = app_db.get_settings(self.app.current_user_id)

        ctk.CTkLabel(inner2, text="Language", font=FONT_DIM, text_color=TEXT_DIM).pack(anchor="w")
        self.language_var = ctk.StringVar(value=settings["default_language"])
        ctk.CTkSegmentedButton(inner2, values=["English", "Tamil"], variable=self.language_var,
                               fg_color=SURFACE_2, selected_color=SPARK,
                               selected_hover_color=SPARK_HOVER, unselected_color=SURFACE_2,
                               text_color=TEXT).pack(anchor="w", pady=(2, 10))

        ctk.CTkLabel(inner2, text="Theme", font=FONT_DIM, text_color=TEXT_DIM).pack(anchor="w")
        self.theme_var = ctk.StringVar(value=settings["default_theme"])
        ctk.CTkOptionMenu(inner2, values=list(THEMES.keys()), variable=self.theme_var,
                          fg_color=SURFACE_2, button_color=SURFACE_2, button_hover_color=BORDER,
                          text_color=TEXT).pack(anchor="w", pady=(2, 10))

        ctk.CTkButton(inner2, text="Save defaults", fg_color=SURFACE_2, hover_color=BORDER,
                     text_color=TEXT, command=self.on_save_defaults).pack(anchor="w")

        card3 = ctk.CTkFrame(pad, fg_color=SURFACE, corner_radius=12)
        card3.pack(fill="x")
        inner3 = ctk.CTkFrame(card3, fg_color="transparent")
        inner3.pack(fill="x", padx=20, pady=18)
        ctk.CTkLabel(inner3, text="About", font=FONT_H2, text_color=TEXT).pack(anchor="w", pady=(0, 6))
        ctk.CTkLabel(inner3, text="PDF Chat Toolkit -- chat + AI slide generation, powered by "
                                   "the Gemini API. All history is stored locally on this PC.",
                     font=FONT_DIM, text_color=TEXT_DIM, wraplength=440, justify="left"
                     ).pack(anchor="w")

    def on_save_key(self):
        key = self.key_entry.get().strip()
        if not key:
            return
        self.app.set_api_key(key)
        self.key_status.configure(text="Saved. New chats/slides will use this key.")

    def on_save_defaults(self):
        app_db.save_settings(self.app.current_user_id, self.theme_var.get(), self.language_var.get())
        self.key_status.configure(text="")  # no-op visual reset if reused


if __name__ == "__main__":
    app = App()
    app.mainloop()
