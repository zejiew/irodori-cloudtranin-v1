"""The dialog that collects the texts of a batch generation: a file or pasted lines."""

from __future__ import annotations

from pathlib import Path

from qfluentwidgets import SubtitleLabel, TextEdit

from irodori_tts.desktop.messages import BusinessError, fmt, t

from . import batch_input
from .i18n import bind, clear_text, set_text, translated_widget
from .widgets import Dialog, Table, error_label, ghost_button, label, open_file, row, smooth


class BatchDialog(Dialog):
    def __init__(self, parent, settings: dict):
        super().__init__(parent)
        self.settings = settings
        self.items: list[dict] = []
        layout = self.viewLayout
        layout.setSpacing(10)
        layout.addWidget(translated_widget(SubtitleLabel, t("batch.dialog_title"), self))
        layout.addWidget(label(t("batch.hint"), "muted"))

        self.source = label("", "muted", wrap=False)
        layout.addWidget(
            row(ghost_button(t("batch.import_file"), self.import_file), (self.source, 1))
        )
        self.paste = smooth(TextEdit())
        bind(self.paste, t("batch.paste_placeholder"), "setPlaceholderText")
        bind(self.paste, t("batch.paste_placeholder"), "setAccessibleName")
        self.paste.setFixedHeight(96)
        self.paste.textChanged.connect(self.pasted)
        layout.addWidget(self.paste)

        self.table = Table(
            [
                ("number", "#", 56),
                ("text", t("batch.column_text"), 0),
                ("caption", t("batch.column_caption"), 150),
                ("file_name", t("batch.column_file_name"), 140),
                ("problem", t("batch.column_problem"), 170),
            ],
            height=220,
            stretch=1,
            main_minimum=200,
        )
        layout.addWidget(self.table)
        self.summary = label("", "muted")
        self.error = error_label(wrap=True)
        layout.addWidget(self.summary)
        layout.addWidget(self.error)
        layout.addWidget(label(t("batch.uses_page_settings"), "muted"))
        set_text(self.yesButton, t("batch.start"))
        set_text(self.cancelButton, t("app.cancel"))
        self.widget.setMinimumWidth(760)
        self.show_items([])

    def import_file(self):
        path = open_file(self, self.settings, t("batch.import_file"), t("batch.file_filter"))
        if not path:
            return
        try:
            items = batch_input.read_batch_file(Path(path))
        except BusinessError as exc:
            set_text(self.error, exc.message)
            return
        self.paste.blockSignals(True)
        self.paste.clear()
        self.paste.blockSignals(False)
        set_text(self.source, t("batch.imported_from", name=fmt(Path(path).name, "", -1)))
        self.show_items(items)

    def pasted(self):
        set_text(self.source, "")
        self.show_items(batch_input.parse_lines(self.paste.toPlainText()))

    def show_items(self, items: list[dict]):
        self.items = items
        problems = batch_input.validate_items(items)
        clear_text(self.error)
        self.table.update_rows(
            [
                {
                    "id": str(index),
                    "number": str(index + 1),
                    "text": entry["text"],
                    "caption": entry["caption"] or "",
                    "file_name": entry["file_name"] or "",
                    "problem": problem or "",
                }
                for index, (entry, problem) in enumerate(zip(items, problems, strict=True))
            ]
        )
        failed = sum(1 for problem in problems if problem)
        if failed:
            set_text(self.summary, t("batch.summary_problems", count=len(items), problems=failed))
        else:
            set_text(self.summary, t("batch.summary", count=len(items)))
        self.yesButton.setEnabled(bool(items) and not failed)

    def values(self) -> list[dict]:
        return [
            {"text": entry["text"], "caption": entry["caption"], "file_name": entry["file_name"]}
            for entry in self.items
        ]


def ask_batch(parent, settings: dict) -> list[dict] | None:
    dialog = BatchDialog(parent.window(), settings)
    return dialog.values() if dialog.exec() else None
