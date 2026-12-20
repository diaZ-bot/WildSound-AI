/* WildSound AI — Landing Motion Engine, IntersectionObserver, Parallax & Smooth Dashboard Transition */

(() => {
    const reducedMotion = Boolean(
        window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
    const finePointer = Boolean(
        window.matchMedia && window.matchMedia("(pointer: fine) and (hover: hover)").matches
    );

    const body = document.body;
    const curtain = document.getElementById("ws-transition-curtain");
    const nav = document.getElementById("landing-nav");
    const mobileBtn = document.getElementById("landing-mobile-btn");
    const navLinks = document.getElementById("landing-nav-links");
    const heroSection = document.getElementById("section-hero");

    // Clear transition state cleanly on bfcache Browser Back navigation
    const resetTransitionState = () => {
        body.classList.remove("is-leaving");
        curtain?.classList.remove("active");
    };
    window.addEventListener("pageshow", resetTransitionState);
    resetTransitionState();

    // Smooth Dashboard transition
    document.querySelectorAll(".explore-transition-link").forEach((link) => {
        link.addEventListener("click", (e) => {
            if (reducedMotion || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
            e.preventDefault();
            const dest = link.getAttribute("href");
            body.classList.add("is-leaving");
            curtain?.classList.add("active");
            setTimeout(() => {
                window.location.href = dest;
            }, 250);
        });
    });

    // Mobile nav toggle
    mobileBtn?.addEventListener("click", () => {
        const open = navLinks.classList.toggle("open");
        mobileBtn.setAttribute("aria-expanded", open ? "true" : "false");
    });
    navLinks?.querySelectorAll("a").forEach((a) => {
        a.addEventListener("click", () => {
            if (navLinks.classList.contains("open")) {
                navLinks.classList.remove("open");
                mobileBtn?.setAttribute("aria-expanded", "false");
            }
        });
    });

    // Scroll progress indicator + sticky nav state (passive, lightweight)
    let scrollTicking = false;
    const updateScroll = () => {
        scrollTicking = false;
        const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
        const pct = Math.max(0, Math.min(1, window.scrollY / maxScroll));
        document.documentElement.style.setProperty("--scroll-progress", pct.toFixed(4));
        nav?.classList.toggle("scrolled", window.scrollY > 36);
    };
    window.addEventListener(
        "scroll",
        () => {
            if (!scrollTicking) {
                scrollTicking = true;
                requestAnimationFrame(updateScroll);
            }
        },
        { passive: true }
    );
    updateScroll();

    // Pointer parallax ONLY on fine-pointer desktop & when motion is allowed
    if (finePointer && !reducedMotion && heroSection) {
        let pxTarget = 0;
        let pyTarget = 0;
        let pointerRaf = false;
        heroSection.addEventListener(
            "pointermove",
            (e) => {
                const rect = heroSection.getBoundingClientRect();
                const nx = (e.clientX - rect.left) / Math.max(1, rect.width) - 0.5;
                const ny = (e.clientY - rect.top) / Math.max(1, rect.height) - 0.5;
                pxTarget = (nx * 24).toFixed(2);
                pyTarget = (ny * 18).toFixed(2);
                if (!pointerRaf) {
                    pointerRaf = true;
                    requestAnimationFrame(() => {
                        pointerRaf = false;
                        document.documentElement.style.setProperty("--px", `${pxTarget}px`);
                        document.documentElement.style.setProperty("--py", `${pyTarget}px`);
                    });
                }
            },
            { passive: true }
        );
    }

    // IntersectionObserver for scroll reveals & active chapter rail
    const revealEls = document.querySelectorAll("[data-reveal]");
    if ("IntersectionObserver" in window && !reducedMotion) {
        const revObserver = new IntersectionObserver(
            (entries, obs) => {
                entries.forEach((entry) => {
                    if (entry.isIntersecting) {
                        entry.target.classList.add("revealed");
                        obs.unobserve(entry.target);
                    }
                });
            },
            { threshold: 0.14, rootMargin: "0px 0px -30px 0px" }
        );
        revealEls.forEach((el) => revObserver.observe(el));
    } else {
        revealEls.forEach((el) => el.classList.add("revealed"));
    }

    const railDots = Array.from(document.querySelectorAll("[data-rail-target]"));
    const sections = railDots
        .map((d) => document.getElementById(d.dataset.railTarget))
        .filter(Boolean);
    if ("IntersectionObserver" in window && sections.length > 0) {
        const secObserver = new IntersectionObserver(
            (entries) => {
                entries.forEach((entry) => {
                    if (entry.isIntersecting) {
                        const id = entry.target.id;
                        railDots.forEach((d) => d.classList.toggle("active", d.dataset.railTarget === id));
                    }
                });
            },
            { threshold: 0.45 }
        );
        sections.forEach((sec) => secObserver.observe(sec));
    }

    // Hero waveform canvas (pauses automatically when scrolled out of view!)
    const heroCanvas = document.getElementById("hero-waveform-canvas");
    if (heroCanvas) {
        const ctx = heroCanvas.getContext("2d");
        let heroVisible = true;
        let phase = 0;
        let rafId = null;

        const resizeHeroCanvas = () => {
            const dpr = window.devicePixelRatio || 1;
            const w = heroCanvas.clientWidth || window.innerWidth;
            const h = heroCanvas.clientHeight || 120;
            heroCanvas.width = w * dpr;
            heroCanvas.height = h * dpr;
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        };

        const renderHeroWave = () => {
            const w = heroCanvas.clientWidth || window.innerWidth;
            const h = heroCanvas.clientHeight || 120;
            ctx.clearRect(0, 0, w, h);

            const waves = [
                { amp: 18, freq: 0.0085, speed: 1.0, color: "rgba(243, 242, 234, 0.46)", width: 1.7, yOff: 0.56 },
                { amp: 13, freq: 0.0135, speed: -0.7, color: "rgba(216, 222, 208, 0.34)", width: 1.4, yOff: 0.62 },
                { amp: 8,  freq: 0.0210, speed: 1.2, color: "rgba(135, 148, 125, 0.30)", width: 1.1, yOff: 0.68 },
            ];
            waves.forEach((wv) => {
                ctx.beginPath();
                ctx.strokeStyle = wv.color;
                ctx.lineWidth = wv.width;
                for (let x = 0; x <= w; x += 6) {
                    const env = Math.sin((x / w) * Math.PI);
                    const harmonic = Math.sin(x * wv.freq + phase * wv.speed) + 0.4 * Math.sin(x * wv.freq * 2.1 - phase);
                    const y = h * wv.yOff + harmonic * wv.amp * env;
                    if (x === 0) ctx.moveTo(x, y);
                    else ctx.lineTo(x, y);
                }
                ctx.stroke();
            });

            if (!reducedMotion && heroVisible) {
                phase += 0.025;
                rafId = requestAnimationFrame(renderHeroWave);
            } else {
                rafId = null;
            }
        };

        resizeHeroCanvas();
        window.addEventListener("resize", () => {
            resizeHeroCanvas();
            renderHeroWave();
        });

        if ("IntersectionObserver" in window && heroSection) {
            const heroObs = new IntersectionObserver(
                (entries) => {
                    heroVisible = entries[0].isIntersecting;
                    heroSection.classList.toggle("is-paused", !heroVisible);
                    if (heroVisible && !reducedMotion && rafId === null) {
                        rafId = requestAnimationFrame(renderHeroWave);
                    }
                },
                { threshold: 0.05 }
            );
            heroObs.observe(heroSection);
        }
        renderHeroWave();
    }

    // Section A: Interactive Frequency Band Visualizer (pauses when off-screen!)
    const soundSection = document.getElementById("section-sound");
    const soundBars = Array.from(document.querySelectorAll(".ws-sound-bar"));
    const presetButtons = Array.from(document.querySelectorAll("[data-sound-preset]"));
    const presetLabelEl = document.getElementById("sound-preset-readout");
    const PRESETS = {
        chorus: { label: "Dawn Chorus · 1.4 – 4.8 kHz · Multi-species peak", baseFreq: 0.35, mod: 0.85 },
        thrush: { label: "Himalayan Songbird · 2.4 – 4.1 kHz · Harmonic whistle", baseFreq: 0.22, mod: 0.95 },
        waterfowl: { label: "Wetland Call · 0.9 – 2.2 kHz · Low nasal resonance", baseFreq: 0.52, mod: 0.68 },
    };
    let activePreset = PRESETS.chorus;
    let soundTimer = null;
    let soundTick = 0;

    const updateSoundBars = () => {
        soundBars.forEach((bar, idx) => {
            const norm = idx / Math.max(1, soundBars.length - 1);
            const bell = Math.sin(norm * Math.PI);
            const wave = Math.abs(Math.sin(idx * activePreset.baseFreq + soundTick * 0.45));
            const val = Math.max(0.14, Math.min(1.0, (0.18 + 0.82 * wave * bell * activePreset.mod)));
            bar.style.setProperty("--bar-h", val.toFixed(3));
        });
        soundTick += 1;
    };

    presetButtons.forEach((btn) => {
        btn.addEventListener("click", () => {
            presetButtons.forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            activePreset = PRESETS[btn.dataset.soundPreset] || PRESETS.chorus;
            if (presetLabelEl) presetLabelEl.textContent = activePreset.label;
            updateSoundBars();
        });
    });

    if (soundSection && soundBars.length > 0 && "IntersectionObserver" in window && !reducedMotion) {
        const sndObs = new IntersectionObserver(
            (entries) => {
                if (entries[0].isIntersecting) {
                    if (!soundTimer) soundTimer = setInterval(updateSoundBars, 260);
                } else if (soundTimer) {
                    clearInterval(soundTimer);
                    soundTimer = null;
                }
            },
            { threshold: 0.15 }
        );
        sndObs.observe(soundSection);
    }
    updateSoundBars();

    // Section B: Interactive 5-Stage Science Pipeline Detail
    const stageCards = Array.from(document.querySelectorAll("[data-pipeline-stage]"));
    const stageTitleEl = document.getElementById("pipeline-detail-title");
    const stageDescEl = document.getElementById("pipeline-detail-desc");
    stageCards.forEach((card) => {
        card.addEventListener("click", () => {
            stageCards.forEach((c) => c.classList.remove("active"));
            card.classList.add("active");
            if (stageTitleEl) stageTitleEl.textContent = card.dataset.stageTitle || "";
            if (stageDescEl) stageDescEl.textContent = card.dataset.stageDesc || "";
        });
    });

    // Section C: Interactive Research Showcase Tabs
    const resTabs = Array.from(document.querySelectorAll("[data-research-tab]"));
    const resPanels = Array.from(document.querySelectorAll("[data-research-panel]"));
    resTabs.forEach((tab) => {
        tab.addEventListener("click", () => {
            const target = tab.dataset.researchTab;
            resTabs.forEach((t) => t.classList.toggle("active", t === tab));
            resPanels.forEach((p) => p.classList.toggle("active", p.dataset.researchPanel === target));
        });
    });
})();
