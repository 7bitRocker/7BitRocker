"""Tab 6: SHOUT OUTS — Credits, community tools, source materials & license citations."""

from __future__ import annotations

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...runtime.sfx import SoundEffects
from ..theme import Colors


class ShoutOutsTab(QWidget):
    """Retro SNES Tab 6 honoring the charting book, creators, tools, and licenses."""

    def __init__(self, sfx: SoundEffects, parent=None) -> None:
        super().__init__(parent)
        self._sfx = sfx
        self.entry_count = 0

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)

        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(14)

        # ---- Intro Banner ----
        intro_lbl = QLabel(
            "7-Bit Rocker stands on the shoulders of the rhythm-gaming community, charting pioneers, "
            "and open-source audio/MIDI engineers. Thank you to everyone below!"
        )
        intro_lbl.setWordWrap(True)
        intro_lbl.setStyleSheet(f"color: {Colors.TEXT_SECONDARY}; padding: 0 2px;")
        layout.addWidget(intro_lbl)

        # ---- Card 1: The Charting Bible & Authoring Pioneers ----
        c1, c1_lay = self._make_card("THE CHARTING BIBLE & AUTHORING PIONEERS")
        self._add_entry(
            c1_lay,
            title="Michael Lane — The Rock Band 3 Customs Book (v1.0.07)",
            description=(
                "The primary authoring reference behind 7-Bit Rocker's tempo-map rules, "
                "3.50s+ first-gem clearance, 3-Way Pro Cymbals & Pro Toms, Disco Flip, "
                "EMHX difficulty reductions, sustain gaps, chord voicings, and vocal phrasing."
            ),
            citation=(
                "Referenced as educational domain documentation for RB3/C3 authoring standards; "
                "original book © Michael Lane / C3 community."
            ),
        )
        self._add_entry(
            c1_lay,
            title="Harmonix Music Systems & Rock Band Network (RBN 2.0) Docs",
            description=(
                "Established the 480-PPQN MIDI charting grammar, Pro Drums, 25-Key Pro Keys, "
                "and 3-part Vocal Harmonies that shaped the entire genre."
            ),
            citation=(
                "RBN 2.0 MIDI specification reference. Rock Band™ is a trademark of Harmonix "
                "Music Systems, Inc.; 7-Bit Rocker is an independent, unofficial tool."
            ),
        )
        self._add_entry(
            c1_lay,
            title="Customs Creators Collective (C3), CAT, CARV / Joule, Onyx & Magma",
            description=(
                "Huge thanks to the C3 community, C3 Automation Tools (CAT), CARV / Joule "
                "validators, Onyx Music Game Toolkit (Michael Tolly), and Magma: C3 Roks Edition "
                "for setting the gold standard for playable customs."
            ),
            citation=(
                "Community specifications & tools referenced for strict authoring compliance; "
                "all trademarks and tools remain property of their respective authors."
            ),
        )
        layout.addWidget(c1)

        # ---- Card 2: Rhythm Games & Community Authoring Tools ----
        c2, c2_lay = self._make_card("RHYTHM GAMES & COMMUNITY AUTHORING TOOLS")
        self._add_entry(
            c2_lay,
            title="YARG (Yet Another Rhythm Game)",
            description=(
                "Modern open-source full-band rhythm game supporting Pro Drums, Pro Keys, "
                "Vocal Harmonies, and single-file .sng packages."
            ),
            citation="Open-source rhythm game by YARC Official.",
            url="https://yarg.in",
        )
        self._add_entry(
            c2_lay,
            title="Clone Hero & Moonscraper Chart Editor (FireFox2000000)",
            description=(
                'Keeping custom plastic-instrument gaming alive and giving charters Moonscraper '
                'to polish "the last bit" of every song.'
            ),
            citation=(
                "Moonscraper Chart Editor: BSD-3-Clause; SNGPKG v1 (.sng) format by the "
                "YARG & Clone Hero community."
            ),
            url="https://github.com/FireFox2000000/Moonscraper-Chart-Editor",
        )
        self._add_entry(
            c2_lay,
            title="REAPER (Cockos Incorporated)",
            description=(
                "The go-to DAW for Rock Band 3 / RBN authoring and final multi-track MIDI finishing."
            ),
            citation="Proprietary DAW © Cockos Incorporated.",
            url="https://www.reaper.fm",
        )
        layout.addWidget(c2)

        # ---- Card 3: Audio Separation, Lyrics & Optional Helpers (Unbundled) ----
        c3, c3_lay = self._make_card("AUDIO SEPARATION, LYRICS & OPTIONAL HELPERS (UNBUNDLED)")
        unbundled_note = QLabel(
            "7-Bit Rocker's core charting engine is 100% deterministic pure DSP and bundles zero "
            "neural weights. Optional helpers below run separately under each upstream author's license."
        )
        unbundled_note.setWordWrap(True)
        unbundled_note.setProperty("role", "muted")
        c3_lay.addWidget(unbundled_note)

        self._add_entry(
            c3_lay,
            title="Demucs (htdemucs_6s / htdemucs_ft) — Meta Research / Alexandre Défossez",
            description="Powers optional offline 6-stem audio separation.",
            citation="MIT license (code); upstream weights subject to Meta Research terms; unbundled.",
            url="https://github.com/facebookresearch/demucs",
        )
        self._add_entry(
            c3_lay,
            title="DeFormer (12-Stem Latent Music Source Separation) — Meta FAIR / Or Tal & Yossi Adi",
            description=(
                "Powers optional 12-stem separation (electric vs. acoustic guitar, piano vs. synth, "
                "brass, strings, sfx) in the BYO Modal H100 and LAN GPU workflows."
            ),
            citation=(
                "Meta FAIR DeFormer weights: CC-BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/) "
                "for personal, non-commercial use; gated behind Meta's access form at "
                "https://huggingface.co/facebook/DeFormer. Unbundled."
            ),
            url="https://github.com/facebookresearch/DeFormer",
        )
        self._add_entry(
            c3_lay,
            title="python-audio-separator & BS-Roformer-SW — Nomad Karaoke (Andrew Beveridge) & Researchers",
            description=(
                "Powers optional studio-grade 6-stem separation in the Google Colab, BYO Modal, "
                "and local GPU workflows."
            ),
            citation=(
                "python-audio-separator: MIT license; community checkpoints (BS-Roformer-SW) "
                "intended for personal, non-commercial use; unbundled."
            ),
            url="https://github.com/nomadkaraoke/python-audio-separator",
        )
        self._add_entry(
            c3_lay,
            title="Meta AI MMS_FA (torchaudio) & faster-whisper (SYSTRAN / OpenAI Whisper)",
            description="Optional CTC forced lyric alignment and speech transcription for Stage 5 vocals.",
            citation="torchaudio: BSD-2-Clause; MMS_FA weights: CC-BY-NC 4.0; faster-whisper: MIT; unbundled.",
        )
        self._add_entry(
            c3_lay,
            title="LRCLIB, MusicBrainz & iTunes Search API",
            description="Community synced .lrc lyrics and open music metadata lookups.",
            citation="LRCLIB open community lyrics database; MusicBrainz CC0 / open metadata.",
            url="https://lrclib.net",
        )
        self._add_entry(
            c3_lay,
            title="Optional Local Symbolic Helpers (ADTOF-PyTorch, DrumScript, Transkun)",
            description=(
                "Strictly optional unbundled external pre-transcribers when installed locally by power users."
            ),
            citation="ADTOF derivative weights: CC-BY-NC-SA 4.0; external tools remain under their respective upstream licenses.",
        )
        layout.addWidget(c3)

        # ---- Card 4: Core Open-Source DSP, MIDI, UI, Fonts & Packaging ----
        c4, c4_lay = self._make_card("CORE OPEN-SOURCE DSP, MIDI, UI, FONTS & PACKAGING")
        self._add_entry(
            c4_lay,
            title="Scientific Python & Audio DSP (NumPy, SciPy, librosa, soundfile, soxr, Pyphen)",
            description="Signal processing, spectral/CQT analysis, audio I/O, and lyric syllable hyphenation.",
            citation="BSD / MIT / ISC core libraries; dynamic LGPL-2.1 (libsndfile, soxr) & LGPL/MPL (Pyphen) dependencies.",
        )
        self._add_entry(
            c4_lay,
            title="Symbolic MIDI Engines — PyTakt (Satoshi Nishimura) & Mido",
            description="High-precision 480-PPQN Standard MIDI File parsing, construction, and timing.",
            citation="Permissive open-source licenses (BSD / MIT).",
        )
        self._add_entry(
            c4_lay,
            title="Desktop Shell, CLI Tools & Cloud Runtimes (PySide6, FFmpeg, PyInstaller, Inno Setup 6, Modal, Colab)",
            description=(
                "Qt6 retro UI, external audio transcoding, standalone Windows packaging, one-click "
                "Setup installer, and opt-in cloud GPU separation."
            ),
            citation=(
                "PySide6 dynamically linked under GNU LGPLv3; FFmpeg external CLI (GPL/LGPL per build); "
                "PyInstaller GPLv2 w/ bootloader exception; Inno Setup License."
            ),
        )
        self._add_entry(
            c4_lay,
            title='Retro 16-Bit Pixel Fonts — Press Start 2P (Cody "CodeMan38" Boisclair) & VT323 (Peter Hull)',
            description="Arcade headers and crisp retro CRT terminal typography throughout the UI.",
            citation="Bundled under the SIL Open Font License (OFL) 1.1 (full texts in assets/fonts/).",
        )
        layout.addWidget(c4)

        # ---- Bottom License Footer Strip ----
        lic_footer = QLabel(
            "7-Bit Rocker © 2026 Second Chance Audio LLC (GNU AGPLv3). "
            "Full license, attribution & trademark notices ship in LICENSE, NOTICE, and THIRD_PARTY_NOTICES.txt."
        )
        lic_footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lic_footer.setWordWrap(True)
        lic_footer.setProperty("role", "muted")
        layout.addWidget(lic_footer)

        layout.addStretch(1)
        scroll.setWidget(body)

    def _make_card(self, heading: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setProperty("panelStyle", "cartridge")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 16)
        lay.setSpacing(10)

        hdr = QLabel(heading)
        hdr.setProperty("role", "sectionTitle")
        hdr.setWordWrap(True)
        lay.addWidget(hdr)
        return card, lay

    def _add_entry(
        self,
        parent_layout: QVBoxLayout,
        title: str,
        description: str,
        citation: str,
        url: str | None = None,
    ) -> None:
        box = QFrame()
        box.setProperty("panelStyle", "sunken")
        box_lay = QVBoxLayout(box)
        box_lay.setContentsMargins(12, 9, 12, 9)
        box_lay.setSpacing(4)

        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        title_lbl = QLabel(title)
        title_lbl.setWordWrap(True)
        title_lbl.setStyleSheet(f"border: none; color: {Colors.ACCENT_GOLD};")
        top_row.addWidget(title_lbl, stretch=1)

        if url:
            open_btn = QPushButton("OPEN ↗")
            open_btn.setProperty("btnVariant", "compact")
            open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            open_btn.setToolTip(url)
            open_btn.clicked.connect(lambda _checked=False, u=url: self._open_url(u))
            top_row.addWidget(open_btn, alignment=Qt.AlignmentFlag.AlignTop)

        box_lay.addLayout(top_row)

        desc_lbl = QLabel(description)
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet(f"border: none; color: {Colors.TEXT_PRIMARY};")
        box_lay.addWidget(desc_lbl)

        cit_lbl = QLabel(citation)
        cit_lbl.setWordWrap(True)
        cit_lbl.setProperty("role", "muted")
        cit_lbl.setStyleSheet(f"border: none; color: {Colors.TEXT_MUTED};")
        box_lay.addWidget(cit_lbl)

        parent_layout.addWidget(box)
        self.entry_count += 1

    def _open_url(self, url: str) -> None:
        self._sfx.play("button_blip")
        QDesktopServices.openUrl(QUrl(url))
