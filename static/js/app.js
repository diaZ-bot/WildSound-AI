/* WildSound AI — Theme Engine (Dark/Light/System), Collapsible Sidebar, Toasts, Modal, Audio Studio */

window.WildSound = (() => {
    const THEME_KEY = "wildsound_theme";
    const SIDEBAR_KEY = "wildsound_sidebar_collapsed";
    const mediaQuery = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

    function resolveTheme(mode) {
        if (mode === "light") return "light";
        if (mode === "dark") return "dark";
        return mediaQuery && mediaQuery.matches ? "dark" : "light";
    }

    function applyTheme(mode, persist = true) {
        const selected = ["dark", "light", "system"].includes(mode) ? mode : "light";
        const effective = resolveTheme(selected);
        document.documentElement.setAttribute("data-theme", effective);
        document.documentElement.setAttribute("data-theme-mode", selected);
        if (persist) {
            try { localStorage.setItem(THEME_KEY, selected); } catch {}
        }
        document.querySelectorAll("[data-theme-option]").forEach((btn) => {
            btn.classList.toggle("active", btn.dataset.themeOption === selected);
            btn.setAttribute("aria-pressed", btn.dataset.themeOption === selected ? "true" : "false");
        });
        window.dispatchEvent(new CustomEvent("wildsound:themechange", { detail: { mode: selected, theme: effective } }));
    }

    function getThemeMode() {
        try {
            return localStorage.getItem(THEME_KEY) || "light";
        } catch {
            return "light";
        }
    }

    function showToast(message, type = "success") {
        const container = document.getElementById("toast-container");
        if (!container) return;
        const toast = document.createElement("div");
        toast.className = `toast ${type === "error" ? "error" : ""}`;
        toast.textContent = message;
        container.appendChild(toast);
        setTimeout(() => {
            toast.style.opacity = "0";
            toast.style.transition = "opacity 200ms ease";
            setTimeout(() => toast.remove(), 220);
        }, 4200);
    }

    function confirmDialog({ title, message, confirmText = "Confirm", danger = false }) {
        return new Promise((resolve) => {
            const backdrop = document.getElementById("confirm-modal");
            const titleEl = document.getElementById("confirm-modal-title");
            const msgEl = document.getElementById("confirm-modal-msg");
            const okBtn = document.getElementById("confirm-modal-ok");
            const cancelBtn = document.getElementById("confirm-modal-cancel");

            titleEl.textContent = title || "Confirm Action";
            msgEl.textContent = message || "Are you sure you want to proceed?";
            okBtn.textContent = confirmText;
            okBtn.className = `btn ${danger ? "btn-danger" : "btn-primary"}`;

            const cleanup = (result) => {
                backdrop.classList.remove("open");
                okBtn.onclick = null;
                cancelBtn.onclick = null;
                backdrop.onclick = null;
                resolve(result);
            };

            okBtn.onclick = () => cleanup(true);
            cancelBtn.onclick = () => cleanup(false);
            backdrop.onclick = (e) => {
                if (e.target === backdrop) cleanup(false);
            };

            backdrop.classList.add("open");
        });
    }

    function formatDuration(seconds) {
        const s = Math.max(0, Number(seconds || 0));
        const mins = Math.floor(s / 60);
        const rem = (s % 60).toFixed(1).padStart(4, "0");
        return `${String(mins).padStart(2, "0")}:${rem}`;
    }

    function initAudioPlayer(rootEl, onTimeUpdate, onSegmentState) {
        if (!rootEl) return null;
        const audio = rootEl.querySelector("audio");
        const playBtn = rootEl.querySelector("[data-audio-play]");
        const backBtn = rootEl.querySelector("[data-audio-back]");
        const fwdBtn = rootEl.querySelector("[data-audio-fwd]");
        const muteBtn = rootEl.querySelector("[data-audio-mute]");
        const slider = rootEl.querySelector("[data-audio-seek]");
        const timeEl = rootEl.querySelector("[data-audio-time]");
        const speedSelect = rootEl.querySelector("[data-audio-speed]");
        const filterSelect = rootEl.querySelector("[data-audio-filter]");
        const loopBtn = rootEl.querySelector("[data-audio-loop]");
        const segBadge = rootEl.querySelector("[data-audio-segment-badge]");
        if (!audio || !playBtn || !slider || !timeEl) return null;

        let segmentStartSec = 0;
        let segmentEndSec = null;
        let loopEnabled = false;
        let webAudioReady = false;
        let audioCtx = null;
        let hpFilter = null;
        let lpFilter = null;

        const setupWebAudioFilter = () => {
            if (webAudioReady || (!window.AudioContext && !window.webkitAudioContext)) return;
            try {
                const AudioCtx = window.AudioContext || window.webkitAudioContext;
                audioCtx = new AudioCtx();
                const srcNode = audioCtx.createMediaElementSource(audio);
                hpFilter = audioCtx.createBiquadFilter();
                lpFilter = audioCtx.createBiquadFilter();
                hpFilter.type = "highpass";
                lpFilter.type = "lowpass";
                srcNode.connect(hpFilter);
                hpFilter.connect(lpFilter);
                lpFilter.connect(audioCtx.destination);
                webAudioReady = true;
            } catch {
                webAudioReady = false;
            }
        };

        const applyAcousticFilter = (mode) => {
            if (mode === "all" && !webAudioReady) return;
            setupWebAudioFilter();
            if (!webAudioReady || !hpFilter || !lpFilter) return;
            if (audioCtx && audioCtx.state === "suspended") {
                audioCtx.resume().catch(() => {});
            }
            if (mode === "avian") {
                hpFilter.frequency.value = 1000;
                lpFilter.frequency.value = 8000;
            } else if (mode === "wind_cut") {
                hpFilter.frequency.value = 600;
                lpFilter.frequency.value = 20000;
            } else {
                hpFilter.frequency.value = 20;
                lpFilter.frequency.value = 22000;
            }
        };

        filterSelect?.addEventListener("change", () => {
            applyAcousticFilter(filterSelect.value || "all");
        });

        loopBtn?.addEventListener("click", () => {
            loopEnabled = !loopEnabled;
            loopBtn.classList.toggle("btn-primary", loopEnabled);
            loopBtn.classList.toggle("btn-secondary", !loopEnabled);
            loopBtn.setAttribute("aria-pressed", loopEnabled ? "true" : "false");
            loopBtn.textContent = loopEnabled ? "Loop: On" : "Loop: Off";
        });

        const notifySegment = (label) => {
            if (segBadge) {
                if (label) {
                    segBadge.textContent = label;
                    segBadge.style.display = "inline-flex";
                } else {
                    segBadge.style.display = "none";
                    segBadge.textContent = "";
                }
            }
            if (typeof onSegmentState === "function") {
                onSegmentState(label);
            }
        };

        const setPlayLabel = (isPlaying) => {
            playBtn.innerHTML = isPlaying
                ? `<svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg> Pause`
                : `<svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg> Play`;
        };

        const updateLabel = () => {
            const cur = formatDuration(audio.currentTime);
            const total = audio.duration || Number(audio.dataset.duration || 0);
            const dur = formatDuration(total);
            timeEl.textContent = `${cur} / ${dur}`;
            if (total > 0) {
                slider.value = ((audio.currentTime / total) * 100).toFixed(2);
            }
            if (typeof onTimeUpdate === "function") {
                onTimeUpdate(audio.currentTime, total);
            }
        };

        const seekImmediateOrOnReady = (sec, onReady) => {
            const target = Math.max(0, Number(sec || 0));
            const applySeek = () => {
                const maxDur = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : target;
                audio.currentTime = Math.min(target, maxDur);
                updateLabel();
                if (typeof onReady === "function") onReady();
            };
            if (audio.readyState >= 1) {
                applySeek();
            } else {
                const handler = () => {
                    audio.removeEventListener("loadedmetadata", handler);
                    applySeek();
                };
                audio.addEventListener("loadedmetadata", handler);
                audio.load();
            }
        };

        playBtn.addEventListener("click", () => {
            if (audioCtx && audioCtx.state === "suspended") {
                audioCtx.resume().catch(() => {});
            }
            segmentEndSec = null;
            notifySegment("");
            if (audio.paused) {
                audio.play().catch(() => showToast("Audio playback could not start.", "error"));
            } else {
                audio.pause();
            }
        });

        backBtn?.addEventListener("click", () => {
            segmentEndSec = null;
            notifySegment("");
            audio.currentTime = Math.max(0, audio.currentTime - 3);
            updateLabel();
        });

        fwdBtn?.addEventListener("click", () => {
            segmentEndSec = null;
            notifySegment("");
            const total = audio.duration || Number(audio.dataset.duration || 0);
            audio.currentTime = Math.min(total || audio.currentTime + 3, audio.currentTime + 3);
            updateLabel();
        });

        muteBtn?.addEventListener("click", () => {
            audio.muted = !audio.muted;
            muteBtn.textContent = audio.muted ? "Muted" : "Audio";
        });

        speedSelect?.addEventListener("change", () => {
            audio.playbackRate = Number(speedSelect.value || 1.0);
        });

        audio.addEventListener("play", () => setPlayLabel(true));
        audio.addEventListener("pause", () => setPlayLabel(false));
        audio.addEventListener("ended", () => {
            segmentEndSec = null;
            notifySegment("");
            setPlayLabel(false);
            updateLabel();
        });
        audio.addEventListener("loadedmetadata", updateLabel);
        audio.addEventListener("timeupdate", () => {
            if (segmentEndSec !== null && audio.currentTime >= segmentEndSec) {
                if (loopEnabled) {
                    audio.currentTime = segmentStartSec;
                } else {
                    const stopAt = segmentEndSec;
                    segmentEndSec = null;
                    notifySegment("");
                    audio.pause();
                    audio.currentTime = stopAt;
                }
            }
            updateLabel();
        });

        slider.addEventListener("input", () => {
            segmentEndSec = null;
            notifySegment("");
            const total = audio.duration || Number(audio.dataset.duration || 0);
            if (total > 0) {
                audio.currentTime = (Number(slider.value) / 100) * total;
                updateLabel();
            }
        });

        // Spacebar play/pause when not typing in a form field
        document.addEventListener("keydown", (e) => {
            if (e.code !== "Space") return;
            const tag = (e.target?.tagName || "").toLowerCase();
            if (["input", "textarea", "select", "button", "a"].includes(tag)) return;
            e.preventDefault();
            playBtn.click();
        });

        setPlayLabel(false);
        updateLabel();
        return {
            audio,
            seekToSeconds(sec, autoPlay = false) {
                segmentEndSec = null;
                notifySegment("");
                seekImmediateOrOnReady(sec, () => {
                    if (autoPlay && audio.paused) {
                        audio.play().catch(() => showToast("Audio playback could not start.", "error"));
                    }
                });
            },
            playSegment(startSec, endSec, label = "") {
                if (audioCtx && audioCtx.state === "suspended") {
                    audioCtx.resume().catch(() => {});
                }
                const s = Math.max(0, Number(startSec || 0));
                const e = Number(endSec || 0);
                segmentStartSec = s;
                segmentEndSec = e > s ? e : null;
                notifySegment(label || `Segment ${formatDuration(s)}–${formatDuration(e)}`);
                seekImmediateOrOnReady(s, () => {
                    audio.play().catch(() => showToast("Audio playback could not start.", "error"));
                });
            },
        };
    }

    async function refreshNavCounts() {
        try {
            const res = await fetch("/api/dashboard");
            if (!res.ok) return;
            const data = await res.json();
            const totalEl = document.getElementById("nav-count-total");
            const pendingEl = document.getElementById("nav-count-pending");
            if (totalEl && data.total_recordings != null) {
                const tot = Number(data.total_recordings);
                totalEl.textContent = String(tot);
                totalEl.title = `${tot} total recordings in SQLite`;
                totalEl.setAttribute("aria-label", `${tot} total recordings`);
            }
            if (pendingEl && data.pending_recordings != null) {
                const pend = Number(data.pending_recordings);
                pendingEl.textContent = String(pend);
                pendingEl.title = `${pend} recordings pending human validation`;
                pendingEl.setAttribute("aria-label", `${pend} pending validation`);
                pendingEl.style.display = pend > 0 ? "" : "none";
            }
        } catch {
            // Keep existing SSR nav counts if network request fails
        }
    }

    document.addEventListener("DOMContentLoaded", () => {
        applyTheme(getThemeMode(), false);

        document.querySelectorAll("[data-theme-option]").forEach((btn) => {
            btn.addEventListener("click", () => applyTheme(btn.dataset.themeOption, true));
        });

        if (mediaQuery && mediaQuery.addEventListener) {
            mediaQuery.addEventListener("change", () => {
                if (getThemeMode() === "system") applyTheme("system", false);
            });
        }

        // Collapsible Sidebar
        const collapseBtn = document.getElementById("sidebar-collapse-btn");
        const syncCollapseAria = () => {
            if (!collapseBtn) return;
            const isCollapsed = document.body.classList.contains("sidebar-collapsed");
            collapseBtn.setAttribute("aria-expanded", isCollapsed ? "false" : "true");
        };
        try {
            if (localStorage.getItem(SIDEBAR_KEY) === "1" && window.innerWidth > 860) {
                document.body.classList.add("sidebar-collapsed");
            }
        } catch {}
        syncCollapseAria();

        collapseBtn?.addEventListener("click", () => {
            const collapsed = document.body.classList.toggle("sidebar-collapsed");
            try { localStorage.setItem(SIDEBAR_KEY, collapsed ? "1" : "0"); } catch {}
            syncCollapseAria();
            setTimeout(() => window.dispatchEvent(new Event("resize")), 200);
        });

        // Mobile Sidebar Drawer + Backdrop
        const menuBtn = document.getElementById("mobile-menu-btn");
        const sidebar = document.getElementById("sidebar");
        const backdrop = document.getElementById("sidebar-backdrop");
        const setMobileDrawer = (open) => {
            if (!sidebar) return;
            sidebar.classList.toggle("open", open);
            backdrop?.classList.toggle("open", open);
            menuBtn?.setAttribute("aria-expanded", open ? "true" : "false");
        };

        if (menuBtn && sidebar) {
            menuBtn.addEventListener("click", () => setMobileDrawer(!sidebar.classList.contains("open")));
            backdrop?.addEventListener("click", () => setMobileDrawer(false));
            sidebar.querySelectorAll(".nav-link").forEach((link) => {
                link.addEventListener("click", () => {
                    if (window.innerWidth <= 860) setMobileDrawer(false);
                });
            });
            document.addEventListener("keydown", (e) => {
                if (e.key === "Escape" && sidebar.classList.contains("open")) {
                    setMobileDrawer(false);
                }
            });
            window.addEventListener("resize", () => {
                if (window.innerWidth > 860 && sidebar.classList.contains("open")) {
                    setMobileDrawer(false);
                }
            });
        }
    });

    return {
        applyTheme,
        getThemeMode,
        showToast,
        confirmDialog,
        formatDuration,
        initAudioPlayer,
        refreshNavCounts,
    };
})();
