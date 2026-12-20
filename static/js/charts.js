/* WildSound AI — Theme-Reactive Chart.js & Acoustic Canvas Visualizers */

window.WildSoundCharts = (() => {
    const _registry = new Map();

    function _getTokens() {
        const isLight = document.documentElement.getAttribute("data-theme") === "light";
        return isLight
            ? {
                  accent: "#465747",
                  accentFill: "rgba(70, 87, 71, 0.14)",
                  grid: "#D8DED0",
                  tick: "#465747",
                  muted: "#657360",
                  surface: "#FFFFFF",
                  tooltipBg: "#FFFFFF",
                  tooltipBorder: "#D8DED0",
                  tooltipTitle: "#202C25",
                  tooltipBody: "#465747",
                  waveUnplayed: "#D8DED0",
                  wavePlayed: "#465747",
                  waveRmsUnplayed: "#87947D",
                  waveRmsPlayed: "#202C25",
                  zeroLine: "#D8DED0",
                  playhead: "#A67C37",
                  palette: ["#465747", "#87947D", "#4C6E81", "#B89348", "#202C25", "#6B7C6A", "#9E6444", "#7D847B"],
              }
            : {
                  accent: "#87947D",
                  accentFill: "rgba(135, 148, 125, 0.18)",
                  grid: "rgba(216, 222, 208, 0.12)",
                  tick: "#D8DED0",
                  muted: "#98A590",
                  surface: "#25332B",
                  tooltipBg: "#202C25",
                  tooltipBorder: "#465747",
                  tooltipTitle: "#F3F2EA",
                  tooltipBody: "#D8DED0",
                  waveUnplayed: "rgba(216, 222, 208, 0.30)",
                  wavePlayed: "#D8DED0",
                  waveRmsUnplayed: "rgba(135, 148, 125, 0.58)",
                  waveRmsPlayed: "#F3F2EA",
                  zeroLine: "rgba(216, 222, 208, 0.18)",
                  playhead: "#D4A34A",
                  palette: ["#87947D", "#D8DED0", "#729BB2", "#D4A34A", "#687E6B", "#B88C68", "#465747", "#B8BFB1"],
              };
    }

    function _tooltipConfig(t, extra = {}) {
        return {
            backgroundColor: t.tooltipBg,
            borderColor: t.tooltipBorder,
            borderWidth: 1,
            titleColor: t.tooltipTitle,
            bodyColor: t.tooltipBody,
            padding: 10,
            cornerRadius: 8,
            displayColors: true,
            boxPadding: 5,
            ...extra,
        };
    }

    function _mountChart(canvasId, buildConfig) {
        const el = document.getElementById(canvasId);
        if (!el || typeof Chart === "undefined") return null;
        if (_registry.has(canvasId)) {
            _registry.get(canvasId).chart.destroy();
        }
        const chart = new Chart(el, buildConfig(_getTokens()));
        _registry.set(canvasId, { chart, buildConfig });
        return chart;
    }

    window.addEventListener("wildsound:themechange", () => {
        _registry.forEach((entry, canvasId) => {
            const el = document.getElementById(canvasId);
            if (!el) return;
            entry.chart.destroy();
            entry.chart = new Chart(el, entry.buildConfig(_getTokens()));
        });
    });

    function renderBarChart(canvasId, labels, values, labelText, horizontal = false) {
        return _mountChart(canvasId, (t) => ({
            type: "bar",
            data: {
                labels,
                datasets: [
                    {
                        label: labelText,
                        data: values,
                        backgroundColor: labels.map((_, idx) => t.palette[idx % t.palette.length]),
                        borderRadius: 5,
                        borderSkipped: false,
                        maxBarThickness: horizontal ? 22 : 38,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                indexAxis: horizontal ? "y" : "x",
                interaction: { mode: horizontal ? "y" : "x", intersect: false },
                layout: { padding: { top: 4, right: 12, bottom: 2, left: 2 } },
                plugins: {
                    legend: { display: false },
                    tooltip: _tooltipConfig(t, {
                        callbacks: {
                            title: (items) => (items.length ? labels[items[0].dataIndex] : ""),
                            label: (ctx) => {
                                const total = values.reduce((acc, v) => acc + Number(v || 0), 0);
                                const val = Number(ctx.raw || 0);
                                const pct = total > 0 ? ` (${((val / total) * 100).toFixed(1)}%)` : "";
                                return ` ${labelText}: ${val}${pct}`;
                            },
                        },
                    }),
                },
                scales: {
                    x: {
                        beginAtZero: true,
                        grid: { display: horizontal, color: t.grid },
                        ticks: {
                            color: t.tick,
                            precision: 0,
                            font: { size: 11.5 },
                        },
                    },
                    y: {
                        beginAtZero: true,
                        grid: { display: !horizontal, color: t.grid },
                        ticks: {
                            precision: 0,
                            autoSkip: !horizontal,
                            color: t.tick,
                            font: { size: 11.5, weight: horizontal ? "500" : "400" },
                            callback: horizontal
                                ? function (val) {
                                      const raw = this.getLabelForValue(val) || "";
                                      return raw.length > 26 ? `${raw.slice(0, 24)}…` : raw;
                                  }
                                : undefined,
                        },
                    },
                },
            },
        }));
    }

    function renderLineChart(canvasId, labels, values, labelText) {
        return _mountChart(canvasId, (t) => ({
            type: "line",
            data: {
                labels,
                datasets: [
                    {
                        label: labelText,
                        data: values,
                        borderColor: t.accent,
                        backgroundColor: t.accentFill,
                        fill: true,
                        tension: 0.28,
                        borderWidth: 2,
                        pointRadius: labels.length > 35 ? 1.5 : 3.5,
                        pointHoverRadius: 6,
                        pointBackgroundColor: t.accent,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: { mode: "index", intersect: false },
                layout: { padding: { top: 4, right: 10, bottom: 2, left: 2 } },
                plugins: {
                    legend: { display: false },
                    tooltip: _tooltipConfig(t, {
                        callbacks: {
                            title: (items) => (items.length ? `Date: ${items[0].label}` : ""),
                            label: (ctx) => ` ${labelText}: ${ctx.raw}`,
                        },
                    }),
                },
                scales: {
                    x: {
                        grid: { display: false },
                        ticks: {
                            color: t.tick,
                            maxTicksLimit: 9,
                            autoSkipPadding: 18,
                            maxRotation: 0,
                            font: { size: 11.5 },
                        },
                    },
                    y: {
                        beginAtZero: true,
                        ticks: { precision: 0, color: t.tick, font: { size: 11.5 } },
                        grid: { color: t.grid },
                    },
                },
            },
        }));
    }

    function renderDoughnutChart(canvasId, labels, values, colors) {
        return _mountChart(canvasId, (t) => ({
            type: "doughnut",
            data: {
                labels,
                datasets: [
                    {
                        data: values,
                        backgroundColor: colors || t.palette,
                        borderWidth: 2,
                        borderColor: t.surface,
                        hoverOffset: 6,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: "62%",
                plugins: {
                    legend: {
                        position: "right",
                        labels: { boxWidth: 11, padding: 12, color: t.tick, font: { size: 12 } },
                    },
                    tooltip: _tooltipConfig(t, {
                        callbacks: {
                            label: (ctx) => {
                                const total = values.reduce((acc, v) => acc + Number(v || 0), 0);
                                const val = Number(ctx.raw || 0);
                                const pct = total > 0 ? ((val / total) * 100).toFixed(1) : "0.0";
                                return ` ${ctx.label}: ${val} (${pct}%)`;
                            },
                        },
                    }),
                },
            },
        }));
    }

    function renderFrequencySpectrum(canvasId, freqsHz, magDb) {
        return _mountChart(canvasId, (t) => ({
            type: "line",
            data: {
                labels: freqsHz.map((f) => `${Math.round(f)} Hz`),
                datasets: [
                    {
                        label: "Mean Magnitude (dB)",
                        data: magDb,
                        borderColor: t.accent,
                        backgroundColor: t.accentFill,
                        fill: true,
                        pointRadius: 0,
                        borderWidth: 2,
                        tension: 0.22,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: {
                        ticks: { maxTicksLimit: 9, color: t.tick },
                        grid: { display: false },
                    },
                    y: {
                        min: -80,
                        max: 0,
                        ticks: { color: t.tick },
                        grid: { color: t.grid },
                        title: { display: true, text: "Relative Level (dB)", color: t.muted },
                    },
                },
            },
        }));
    }

    function drawWaveform(canvas, waveform, durationSec, progressRatio = 0, detections = []) {
        if (!canvas || !waveform) return null;
        const t = _getTokens();
        const dpr = window.devicePixelRatio || 1;
        const width = canvas.clientWidth || 720;
        const height = 190;
        canvas.width = width * dpr;
        canvas.height = height * dpr;

        const ctx = canvas.getContext("2d");
        ctx.scale(dpr, dpr);
        ctx.clearRect(0, 0, width, height);

        const padLeft = 44;
        const padRight = 12;
        const padTop = 14;
        const padBot = 24;
        const plotW = width - padLeft - padRight;
        const plotH = height - padTop - padBot;
        const midY = padTop + plotH / 2;

        // Highlight BirdNET detection intervals softly
        if (durationSec > 0 && Array.isArray(detections)) {
            detections.forEach((det) => {
                const s = Math.max(0, Number(det.start_time_sec || 0)) / durationSec;
                const e = Math.min(durationSec, Number(det.end_time_sec || 0)) / durationSec;
                if (e > s) {
                    ctx.fillStyle = t.accentFill;
                    ctx.fillRect(padLeft + s * plotW, padTop, (e - s) * plotW, plotH);
                }
            });
        }

        // Subtle horizontal gridlines
        ctx.strokeStyle = t.zeroLine;
        ctx.lineWidth = 1;
        [padTop, midY, padTop + plotH].forEach((yPos) => {
            ctx.beginPath();
            ctx.moveTo(padLeft, yPos);
            ctx.lineTo(padLeft + plotW, yPos);
            ctx.stroke();
        });

        // Amplitude envelope + RMS core
        const n = waveform.max.length;
        const step = plotW / Math.max(1, n);
        for (let i = 0; i < n; i++) {
            const x = padLeft + i * step;
            const yTop = midY - waveform.max[i] * (plotH / 2);
            const yBot = midY - waveform.min[i] * (plotH / 2);
            const played = i / n <= progressRatio;
            ctx.fillStyle = played ? t.wavePlayed : t.waveUnplayed;
            ctx.fillRect(x, yTop, Math.max(1.5, step - 0.8), Math.max(1.5, yBot - yTop));

            const rms = waveform.rms[i] * (plotH / 2);
            ctx.fillStyle = played ? t.waveRmsPlayed : t.waveRmsUnplayed;
            ctx.fillRect(x, midY - rms, Math.max(1.5, step - 0.8), Math.max(1, rms * 2));
        }

        // Y-axis & X-axis labels
        ctx.fillStyle = t.muted;
        ctx.font = "11px monospace";
        ctx.textAlign = "right";
        ctx.fillText("+1.0", padLeft - 7, padTop + 9);
        ctx.fillText("0.0", padLeft - 7, midY + 4);
        ctx.fillText("-1.0", padLeft - 7, padTop + plotH);

        ctx.textAlign = "center";
        for (let tick = 0; tick <= 4; tick++) {
            const frac = tick / 4;
            const x = padLeft + frac * plotW;
            ctx.fillText(`${(frac * durationSec).toFixed(1)}s`, x, height - 6);
        }

        if (progressRatio > 0 && progressRatio <= 1) {
            const px = padLeft + progressRatio * plotW;
            ctx.strokeStyle = t.playhead;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(px, padTop);
            ctx.lineTo(px, padTop + plotH);
            ctx.stroke();
        }

        return { padLeft, padRight, padTop, padBot, plotW, plotH, width, height };
    }

    function _dbToRgb(db, minDb, maxDb) {
        const norm = Math.max(0, Math.min(1, (db - minDb) / (maxDb - minDb)));
        const stops = [
            [0.0, [32, 44, 37]],
            [0.28, [70, 87, 71]],
            [0.58, [135, 148, 125]],
            [0.82, [199, 164, 89]],
            [1.0, [243, 242, 234]],
        ];
        for (let i = 1; i < stops.length; i++) {
            if (norm <= stops[i][0]) {
                const [p0, c0] = stops[i - 1];
                const [p1, c1] = stops[i];
                const f = (norm - p0) / (p1 - p0);
                return [
                    Math.round(c0[0] + (c1[0] - c0[0]) * f),
                    Math.round(c0[1] + (c1[1] - c0[1]) * f),
                    Math.round(c0[2] + (c1[2] - c0[2]) * f),
                ];
            }
        }
        return [243, 242, 234];
    }

    function drawSpectrogram(canvas, spec, progressRatio = 0) {
        if (!canvas || !spec || !spec.matrix) return null;
        const t = _getTokens();
        const dpr = window.devicePixelRatio || 1;
        const width = canvas.clientWidth || 720;
        const height = 270;
        canvas.width = width * dpr;
        canvas.height = height * dpr;

        const ctx = canvas.getContext("2d");
        ctx.scale(dpr, dpr);
        ctx.clearRect(0, 0, width, height);

        const padLeft = 58;
        const padRight = 14;
        const padTop = 10;
        const padBot = 24;
        const plotW = Math.floor(width - padLeft - padRight);
        const plotH = Math.floor(height - padTop - padBot);

        const rows = spec.rows;
        const cols = spec.cols;
        const off = document.createElement("canvas");
        off.width = cols;
        off.height = rows;
        const offCtx = off.getContext("2d");
        const img = offCtx.createImageData(cols, rows);

        for (let r = 0; r < rows; r++) {
            const matrixRow = spec.matrix[rows - 1 - r];
            for (let c = 0; c < cols; c++) {
                const [red, green, blue] = _dbToRgb(matrixRow[c], spec.min_db, spec.max_db);
                const idx = (r * cols + c) * 4;
                img.data[idx] = red;
                img.data[idx + 1] = green;
                img.data[idx + 2] = blue;
                img.data[idx + 3] = 255;
            }
        }
        offCtx.putImageData(img, 0, 0);
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(off, padLeft, padTop, plotW, plotH);

        ctx.fillStyle = t.tick;
        ctx.font = "11px monospace";
        ctx.textAlign = "right";
        const maxKhz = spec.max_freq_hz / 1000;
        for (let fTick = 0; fTick <= 4; fTick++) {
            const frac = fTick / 4;
            const y = padTop + (1 - frac) * plotH;
            ctx.fillText(`${(frac * maxKhz).toFixed(1)}kHz`, padLeft - 7, y + 4);
        }

        ctx.textAlign = "center";
        for (let tTick = 0; tTick <= 4; tTick++) {
            const frac = tTick / 4;
            const x = padLeft + frac * plotW;
            ctx.fillText(`${(frac * spec.duration_seconds).toFixed(1)}s`, x, height - 6);
        }

        if (progressRatio > 0 && progressRatio <= 1) {
            const px = padLeft + progressRatio * plotW;
            ctx.strokeStyle = "#F3F2EA";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(px, padTop);
            ctx.lineTo(px, padTop + plotH);
            ctx.stroke();
        }

        return { padLeft, padRight, padTop, padBot, plotW, plotH, width, height };
    }

    return {
        renderBarChart,
        renderLineChart,
        renderDoughnutChart,
        renderFrequencySpectrum,
        drawWaveform,
        drawSpectrogram,
    };
})();
