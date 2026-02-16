import os
import re
import sys
from dataclasses import dataclass
from typing import List, Tuple, Optional

from PySide6.QtCore import QObject, Qt, QThread, Signal, QUrl
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QProgressBar,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import PyPDF2
import docx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------
# Core logic (matches your script)
# --------------------------

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9+# ]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text



def read_pdf(file_path: str) -> str:
    text = ""
    with open(file_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            t = page.extract_text() if page else None
            if t:
                text += t + "\n"
    return text


def read_docx(file_path: str) -> str:
    d = docx.Document(file_path)
    parts = []
    for para in d.paragraphs:
        if para.text:
            parts.append(para.text)
    return "\n".join(parts)


def detect_ext(path: str) -> str:
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    return ext or "unknown"


def extract_text(path: str) -> str:
    ext = detect_ext(path)
    if ext == "pdf":
        return read_pdf(path)
    if ext == "docx":
        return read_docx(path)
    raise ValueError(f"Unsupported file type: .{ext} (supported: .pdf, .docx)")


def compute_top_terms(vectorizer: TfidfVectorizer, jd_vec, resume_vec, limit: int = 25) -> List[Tuple[str, float]]:
    # Element-wise product shows which terms contribute to the dot product.
    # For L2-normalized TF-IDF, dot product == cosine similarity.
    contrib = jd_vec.multiply(resume_vec)
    if contrib.nnz == 0:
        return []
    terms = vectorizer.get_feature_names_out()
    # contrib is 1xN sparse
    idx = contrib.indices
    data = contrib.data
    pairs = list(zip(idx, data))
    pairs.sort(key=lambda x: x[1], reverse=True)
    out: List[Tuple[str, float]] = []
    for i, v in pairs[:limit]:
        out.append((str(terms[i]), float(v)))
    return out


# --------------------------
# UI data model
# --------------------------


@dataclass
class ResumeResult:
    path: str
    name: str
    ext: str
    words: int
    score: float
    status: str
    text: str
    top_terms: List[Tuple[str, float]]


# --------------------------
# Background worker
# --------------------------


class ShortlistWorker(QObject):
    progress = Signal(int, int, str)  # done, total, current filename
    finished = Signal(list)  # List[ResumeResult]
    failed = Signal(str)

    def __init__(self, jd_text: str, resume_paths: List[str], threshold: float):
        super().__init__()
        self.jd_text = jd_text
        self.resume_paths = resume_paths
        self.threshold = threshold

    def run(self):
        try:
            jd_clean = clean_text(self.jd_text)
            if not jd_clean.strip():
                raise ValueError("Job description/requirements is empty after cleaning.")

            extracted: List[Tuple[str, str, str, int]] = []
            # (path, name, cleaned, words) + keep raw text later
            raw_texts: List[str] = []

            total = len(self.resume_paths)
            for i, path in enumerate(self.resume_paths, start=1):
                name = os.path.basename(path)
                self.progress.emit(i - 1, total, name)
                raw = extract_text(path)
                raw_texts.append(raw)
                cleaned = clean_text(raw)
                words = len(raw.split()) if raw else 0
                extracted.append((path, name, cleaned, words))
                self.progress.emit(i, total, name)

            documents = [jd_clean] + [c for (_, _, c, _) in extracted]

            vectorizer = TfidfVectorizer()
            tfidf_matrix = vectorizer.fit_transform(documents)

            sims = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

            results: List[ResumeResult] = []
            jd_vec = tfidf_matrix[0]
            for idx, sim in enumerate(sims):
                path, name, _, words = extracted[idx]
                score = round(float(sim) * 100.0, 2)
                status = "Shortlisted" if score >= float(self.threshold) else "Rejected"
                resume_vec = tfidf_matrix[idx + 1]
                top_terms = compute_top_terms(vectorizer, jd_vec, resume_vec, limit=30)
                results.append(
                    ResumeResult(
                        path=path,
                        name=name,
                        ext=detect_ext(path).upper(),
                        words=words,
                        score=score,
                        status=status,
                        text=raw_texts[idx],
                        top_terms=top_terms,
                    )
                )

            # sort descending by score
            results.sort(key=lambda r: r.score, reverse=True)
            self.finished.emit(results)
        except Exception as e:
            self.failed.emit(str(e))


# --------------------------
# Styling
# --------------------------


APP_QSS = """
QWidget {
  color: #f4f4f5;
  font-size: 12px;
}

QMainWindow, QWidget#Root {
  background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
    stop:0 #060607, stop:0.55 #0b0c0f, stop:1 #0a0a0b);
}

QFrame#Card {
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 16px;
}

QLabel#Title {
  font-size: 18px;
  font-weight: 600;
}

QLabel#Muted {
  color: rgba(244, 244, 245, 0.65);
}

QPushButton {
  background: rgba(255, 255, 255, 0.10);
  border: 1px solid rgba(255, 255, 255, 0.12);
  padding: 8px 12px;
  border-radius: 12px;
}
QPushButton:hover { background: rgba(255, 255, 255, 0.14); }
QPushButton:disabled { color: rgba(244,244,245,0.35); background: rgba(255,255,255,0.06); }

QPlainTextEdit, QLineEdit {
  background: rgba(0, 0, 0, 0.35);
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 12px;
  padding: 10px;
  selection-background-color: rgba(255,255,255,0.18);
}

QComboBox, QDoubleSpinBox {
  background: rgba(0, 0, 0, 0.35);
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 12px;
  padding: 6px 10px;
}

QProgressBar {
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 10px;
  text-align: center;
}
QProgressBar::chunk {
  border-radius: 10px;
  background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
    stop:0 rgba(228,228,231,0.65), stop:1 rgba(255,255,255,0.55));
}

QTableWidget {
  background: rgba(0, 0, 0, 0.25);
  border: 1px solid rgba(255, 255, 255, 0.10);
  border-radius: 12px;
  gridline-color: rgba(255,255,255,0.08);
}
QHeaderView::section {
  background: rgba(255,255,255,0.06);
  color: rgba(244,244,245,0.85);
  border: 0px;
  padding: 6px;
}

QListWidget {
  background: rgba(0, 0, 0, 0.25);
  border: 1px solid rgba(255, 255, 255, 0.10);
  border-radius: 12px;
  padding: 6px;
}
"""


# --------------------------
# Main window
# --------------------------


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Resume Shortlister (PySide6)")
        self.resize(1200, 720)

        self.resume_paths: List[str] = []
        self.all_results: List[ResumeResult] = []
        self.worker_thread: Optional[QThread] = None
        self.worker: Optional[ShortlistWorker] = None

        root = QWidget(objectName="Root")
        self.setCentralWidget(root)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)

        # Header
        header = QHBoxLayout()
        title_box = QVBoxLayout()

        title = QLabel("Resume Shortlister", objectName="Title")
        subtitle = QLabel(
            "Load a requirements .txt + resumes (.pdf/.docx), then score with TF‑IDF + cosine similarity.",
            objectName="Muted",
        )
        subtitle.setWordWrap(True)
        title_box.addWidget(title)
        title_box.addWidget(subtitle)

        header.addLayout(title_box, 1)

        self.run_btn = QPushButton("Run shortlist")
        self.run_btn.clicked.connect(self.run_shortlist)

        self.open_btn = QPushButton("Open selected")
        self.open_btn.clicked.connect(self.open_selected)
        self.open_btn.setDisabled(True)

        self.clear_btn = QPushButton("Reset")
        self.clear_btn.clicked.connect(self.reset_all)

        header.addWidget(self.run_btn)
        header.addWidget(self.open_btn)
        header.addWidget(self.clear_btn)

        outer.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(12)
        outer.addLayout(body, 1)

        # Left control column
        left = QVBoxLayout()
        left.setSpacing(12)
        body.addLayout(left, 0)

        # Requirements card
        req_card = self.card()
        req_layout = QVBoxLayout(req_card)
        req_layout.setContentsMargins(14, 14, 14, 14)
        req_layout.setSpacing(8)

        req_header = QHBoxLayout()
        req_header.addWidget(QLabel("Requirements (.txt)"))
        req_header.addStretch(1)
        self.req_path = QLineEdit()
        self.req_path.setPlaceholderText("No file selected")
        self.req_path.setReadOnly(True)

        req_layout.addLayout(req_header)

        pick_req_row = QHBoxLayout()
        self.pick_req_btn = QPushButton("Load requirements")
        self.pick_req_btn.clicked.connect(self.pick_requirements)
        pick_req_row.addWidget(self.pick_req_btn)
        pick_req_row.addWidget(self.req_path, 1)
        req_layout.addLayout(pick_req_row)

        self.req_edit = QPlainTextEdit()
        self.req_edit.setPlaceholderText("Paste requirements / job description here…")
        self.req_edit.setMaximumHeight(170)
        req_layout.addWidget(self.req_edit)

        hint = QLabel("Cleaning matches your script: lowercase + keep letters/spaces only.", objectName="Muted")
        hint.setWordWrap(True)
        req_layout.addWidget(hint)

        left.addWidget(req_card)

        # Resumes card
        res_card = self.card()
        res_layout = QVBoxLayout(res_card)
        res_layout.setContentsMargins(14, 14, 14, 14)
        res_layout.setSpacing(8)

        res_layout.addWidget(QLabel("Resumes (.pdf / .docx)"))

        add_row = QHBoxLayout()
        self.add_res_btn = QPushButton("Add resumes")
        self.add_res_btn.clicked.connect(self.pick_resumes)
        self.add_folder_btn = QPushButton("Add folder")
        self.add_folder_btn.clicked.connect(self.pick_folder)
        add_row.addWidget(self.add_res_btn)
        add_row.addWidget(self.add_folder_btn)
        res_layout.addLayout(add_row)

        self.resume_count = QLabel("0 file(s) selected", objectName="Muted")
        res_layout.addWidget(self.resume_count)

        self.resume_list = QListWidget()
        self.resume_list.setMaximumHeight(220)
        res_layout.addWidget(self.resume_list)

        rm_row = QHBoxLayout()
        self.remove_sel_btn = QPushButton("Remove selected")
        self.remove_sel_btn.clicked.connect(self.remove_selected_resume)
        self.clear_res_btn = QPushButton("Clear resumes")
        self.clear_res_btn.clicked.connect(self.clear_resumes)
        rm_row.addWidget(self.remove_sel_btn)
        rm_row.addWidget(self.clear_res_btn)
        res_layout.addLayout(rm_row)

        left.addWidget(res_card)

        # Settings card
        settings_card = self.card()
        s_layout = QVBoxLayout(settings_card)
        s_layout.setContentsMargins(14, 14, 14, 14)
        s_layout.setSpacing(10)

        s_layout.addWidget(QLabel("Scoring / display"))

        thr_row = QHBoxLayout()
        thr_row.addWidget(QLabel("Shortlist threshold (%)", objectName="Muted"))
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0, 100)
        self.threshold.setSingleStep(1)
        self.threshold.setDecimals(0)
        self.threshold.setValue(50)
        thr_row.addStretch(1)
        thr_row.addWidget(self.threshold)
        s_layout.addLayout(thr_row)

        min_row = QHBoxLayout()
        min_row.addWidget(QLabel("Min score filter (%)", objectName="Muted"))
        self.min_score = QDoubleSpinBox()
        self.min_score.setRange(0, 100)
        self.min_score.setSingleStep(1)
        self.min_score.setDecimals(0)
        self.min_score.setValue(0)
        self.min_score.valueChanged.connect(self.refresh_table)
        min_row.addStretch(1)
        min_row.addWidget(self.min_score)
        s_layout.addLayout(min_row)

        sort_row = QHBoxLayout()
        sort_row.addWidget(QLabel("Sort", objectName="Muted"))
        self.sort_combo = QComboBox()
        self.sort_combo.addItems(["Match % (desc)", "Match % (asc)", "Name (A→Z)", "Word count (desc)"])
        self.sort_combo.currentIndexChanged.connect(self.refresh_table)
        sort_row.addStretch(1)
        sort_row.addWidget(self.sort_combo)
        s_layout.addLayout(sort_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("Idle")
        s_layout.addWidget(self.progress)

        left.addWidget(settings_card)
        left.addStretch(1)

        # Right panel (results + preview)
        right_split = QSplitter(Qt.Vertical)
        body.addWidget(right_split, 1)

        # Results card
        results_card = self.card()
        rc_layout = QVBoxLayout(results_card)
        rc_layout.setContentsMargins(14, 14, 14, 14)
        rc_layout.setSpacing(10)

        results_header = QHBoxLayout()
        results_header.addWidget(QLabel("Results"))
        results_header.addStretch(1)
        self.results_meta = QLabel("0 shown", objectName="Muted")
        results_header.addWidget(self.results_meta)
        rc_layout.addLayout(results_header)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Resume", "Match %", "Status", "Type", "Words"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self.on_selection_changed)
        self.table.itemDoubleClicked.connect(lambda *_: self.open_selected())
        self.table.setSortingEnabled(False)
        rc_layout.addWidget(self.table)

        right_split.addWidget(results_card)

        # Preview card
        preview_card = self.card()
        pc_layout = QVBoxLayout(preview_card)
        pc_layout.setContentsMargins(14, 14, 14, 14)
        pc_layout.setSpacing(10)

        prev_header = QHBoxLayout()
        prev_header.addWidget(QLabel("Preview"))
        prev_header.addStretch(1)
        self.preview_meta = QLabel("No selection", objectName="Muted")
        prev_header.addWidget(self.preview_meta)
        pc_layout.addLayout(prev_header)

        preview_split = QSplitter(Qt.Horizontal)
        pc_layout.addWidget(preview_split, 1)

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setPlaceholderText("Select a resume to preview extracted text…")
        self.preview.setFont(QFont("System", 10))

        right_side = QWidget()
        rs_layout = QVBoxLayout(right_side)
        rs_layout.setContentsMargins(0, 0, 0, 0)
        rs_layout.setSpacing(8)

        rs_layout.addWidget(QLabel("Top matching terms (TF‑IDF)", objectName="Muted"))
        self.terms = QListWidget()
        rs_layout.addWidget(self.terms, 1)

        preview_split.addWidget(self.preview)
        preview_split.addWidget(right_side)
        preview_split.setStretchFactor(0, 3)
        preview_split.setStretchFactor(1, 1)

        right_split.addWidget(preview_card)
        right_split.setStretchFactor(0, 3)
        right_split.setStretchFactor(1, 2)

    def card(self) -> QFrame:
        f = QFrame(objectName="Card")
        return f

    # --------------------------
    # File picking
    # --------------------------

    def pick_requirements(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select requirements text file", "", "Text files (*.txt);;All files (*)")
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                txt = f.read()
            self.req_path.setText(path)
            self.req_edit.setPlainText(txt)
        except Exception as e:
            self.show_error(f"Could not read requirements file:\n{e}")

    def pick_resumes(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select resumes",
            "",
            "Resumes (*.pdf *.docx);;PDF (*.pdf);;Word (.docx) (*.docx);;All files (*)",
        )
        if not paths:
            return
        self.add_resume_paths(paths)

    def pick_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select resume folder")
        if not folder:
            return
        paths: List[str] = []
        try:
            for name in os.listdir(folder):
                p = os.path.join(folder, name)
                if not os.path.isfile(p):
                    continue
                ext = detect_ext(p)
                if ext in ("pdf", "docx"):
                    paths.append(p)
        except Exception as e:
            self.show_error(f"Could not read folder:\n{e}")
            return
        if not paths:
            QMessageBox.information(self, "No resumes found", "No .pdf or .docx files found in that folder.")
            return
        self.add_resume_paths(paths)

    def add_resume_paths(self, paths: List[str]):
        # de-duplicate while preserving order
        existing = set(self.resume_paths)
        added = 0
        for p in paths:
            p = os.path.abspath(p)
            ext = detect_ext(p)
            if ext not in ("pdf", "docx"):
                continue
            if p in existing:
                continue
            existing.add(p)
            self.resume_paths.append(p)
            self.resume_list.addItem(p)
            added += 1

        self.resume_count.setText(f"{len(self.resume_paths)} file(s) selected")
        if added == 0 and paths:
            QMessageBox.information(self, "Nothing added", "No new supported files were added (supported: .pdf, .docx).")

    def remove_selected_resume(self):
        row = self.resume_list.currentRow()
        if row < 0:
            return
        item = self.resume_list.takeItem(row)
        if item:
            p = item.text()
            self.resume_paths = [x for x in self.resume_paths if x != p]
        self.resume_count.setText(f"{len(self.resume_paths)} file(s) selected")

    def clear_resumes(self):
        self.resume_paths = []
        self.resume_list.clear()
        self.resume_count.setText("0 file(s) selected")

    # --------------------------
    # Run / results
    # --------------------------

    def set_busy(self, busy: bool):
        for w in [self.run_btn, self.pick_req_btn, self.add_res_btn, self.add_folder_btn, self.clear_btn,
                  self.remove_sel_btn, self.clear_res_btn, self.threshold, self.min_score, self.sort_combo]:
            w.setDisabled(busy)
        self.open_btn.setDisabled(busy or self.get_selected_result() is None)

    def run_shortlist(self):
        if self.worker_thread is not None:
            return

        jd = self.req_edit.toPlainText().strip()
        if not jd:
            self.show_error("Add requirements text (load a .txt or paste it).")
            return
        if not self.resume_paths:
            self.show_error("Add at least one resume (.pdf/.docx).")
            return

        self.set_busy(True)
        self.progress.setValue(0)
        self.progress.setFormat("Starting…")
        self.all_results = []
        self.table.setRowCount(0)
        self.preview.clear()
        self.terms.clear()
        self.preview_meta.setText("No selection")
        self.open_btn.setDisabled(True)

        self.worker_thread = QThread()
        self.worker = ShortlistWorker(jd_text=jd, resume_paths=list(self.resume_paths), threshold=float(self.threshold.value()))
        self.worker.moveToThread(self.worker_thread)

        self.worker_thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)

        # cleanup
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.failed.connect(self.worker_thread.quit)
        self.worker_thread.finished.connect(self.on_thread_finished)

        self.worker_thread.start()

    def on_progress(self, done: int, total: int, name: str):
        if total <= 0:
            self.progress.setValue(0)
            self.progress.setFormat("Working…")
            return
        pct = int((done / total) * 100)
        self.progress.setValue(pct)
        self.progress.setFormat(f"Processing {done}/{total}: {name}")

    def on_finished(self, results: list):
        self.all_results = list(results)
        self.progress.setValue(100)
        self.progress.setFormat(f"Done • {len(self.all_results)} resume(s)")
        self.refresh_table()
        # auto-select first
        if self.table.rowCount() > 0:
            self.table.selectRow(0)

    def on_failed(self, message: str):
        self.progress.setValue(0)
        self.progress.setFormat("Failed")
        self.show_error(message)

    def on_thread_finished(self):
        if self.worker_thread:
            self.worker_thread.deleteLater()
        if self.worker:
            self.worker.deleteLater()
        self.worker_thread = None
        self.worker = None
        self.set_busy(False)

    def refresh_table(self):
        if not self.all_results:
            self.table.setRowCount(0)
            self.results_meta.setText("0 shown")
            return

        min_score = float(self.min_score.value())
        filtered = [r for r in self.all_results if r.score >= min_score]

        mode = self.sort_combo.currentText()
        if mode == "Match % (asc)":
            filtered.sort(key=lambda r: r.score)
        elif mode == "Name (A→Z)":
            filtered.sort(key=lambda r: r.name.lower())
        elif mode == "Word count (desc)":
            filtered.sort(key=lambda r: r.words, reverse=True)
        else:
            filtered.sort(key=lambda r: r.score, reverse=True)

        self.table.setRowCount(len(filtered))
        self.table.setColumnWidth(0, 420)
        self.table.setColumnWidth(1, 90)
        self.table.setColumnWidth(2, 120)
        self.table.setColumnWidth(3, 60)
        self.table.setColumnWidth(4, 90)

        for row, r in enumerate(filtered):
            it_name = QTableWidgetItem(r.name)
            it_name.setData(Qt.UserRole, r)

            it_score = QTableWidgetItem(f"{r.score:.2f}")
            it_score.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

            it_status = QTableWidgetItem(r.status)
            it_type = QTableWidgetItem(r.ext)
            it_words = QTableWidgetItem(str(r.words))
            it_words.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

            # subtle highlighting
            if r.status == "Shortlisted":
                for it in (it_name, it_score, it_status, it_type, it_words):
                    it.setBackground(Qt.transparent)
                    it.setForeground(Qt.white)
                it_status.setForeground(Qt.green)
            else:
                it_status.setForeground(Qt.lightGray)

            self.table.setItem(row, 0, it_name)
            self.table.setItem(row, 1, it_score)
            self.table.setItem(row, 2, it_status)
            self.table.setItem(row, 3, it_type)
            self.table.setItem(row, 4, it_words)

        self.results_meta.setText(f"{len(filtered)} shown")

    def get_selected_result(self) -> Optional[ResumeResult]:
        row = self.table.currentRow()
        if row < 0:
            return None
        item = self.table.item(row, 0)
        if not item:
            return None
        r = item.data(Qt.UserRole)
        return r if isinstance(r, ResumeResult) else None

    def on_selection_changed(self):
        r = self.get_selected_result()
        if not r:
            self.preview_meta.setText("No selection")
            self.preview.clear()
            self.terms.clear()
            self.open_btn.setDisabled(True)
            return

        self.open_btn.setDisabled(False)
        self.preview_meta.setText(f"{r.name} • {r.score:.2f}% • {r.status}")
        self.preview.setPlainText(r.text or "(No text extracted. If this is a scanned PDF, it may need OCR.)")

        self.terms.clear()
        if not r.top_terms:
            self.terms.addItem("(No overlapping terms after cleaning)")
        else:
            for term, val in r.top_terms:
                item = QListWidgetItem(f"{term}   {val:.4f}")
                self.terms.addItem(item)

    def open_selected(self):
        r = self.get_selected_result()
        if not r:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(r.path))

    def reset_all(self):
        # if worker running, ignore
        if self.worker_thread is not None:
            return
        self.req_path.clear()
        self.req_edit.clear()
        self.clear_resumes()
        self.all_results = []
        self.table.setRowCount(0)
        self.preview.clear()
        self.terms.clear()
        self.results_meta.setText("0 shown")
        self.preview_meta.setText("No selection")
        self.progress.setValue(0)
        self.progress.setFormat("Idle")
        self.open_btn.setDisabled(True)
        self.threshold.setValue(50)
        self.min_score.setValue(0)
        self.sort_combo.setCurrentIndex(0)

    def show_error(self, message: str):
        QMessageBox.critical(self, "Error", message)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(APP_QSS)

    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
