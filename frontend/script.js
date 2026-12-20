document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('predictionForm');
    const submitBtn = document.getElementById('submitBtn');
    const sampleDataBtn = document.getElementById('sampleDataBtn');

    const initialState = document.getElementById('initialState');
    const loadingState = document.getElementById('loadingState');
    const resultContent = document.getElementById('resultContent');

    const gaugeCircle = document.getElementById('gaugeCircle');
    const gaugePercentage = document.getElementById('gaugePercentage');
    const riskBadge = document.getElementById('riskBadge');
    const resultTitle = document.getElementById('resultTitle');
    const reportDecision = document.getElementById('reportDecision');
    const reportModel = document.getElementById('reportModel');
    const riskFactorsList = document.getElementById('riskFactorsList');

    const engineNameBadge = document.getElementById('engineNameBadge');
    const engineAucBadge = document.getElementById('engineAucBadge');
    const engineAccBadge = document.getElementById('engineAccBadge');
    const toastContainer = document.getElementById('toastContainer');

    // Telemetry elements
    const ecgCanvas = document.getElementById('ecgCanvas');
    const telemetryPreset = document.getElementById('telemetryPreset');
    const toggleTelemetryBtn = document.getElementById('toggleTelemetryBtn');
    const syncVitalsBtn = document.getElementById('syncVitalsBtn');
    const telemetryLiveDot = document.getElementById('telemetryLiveDot');
    const liveBpmEl = document.getElementById('liveBpm');
    const liveBpEl = document.getElementById('liveBp');
    const liveSpo2El = document.getElementById('liveSpo2');
    const bpmStatusEl = document.getElementById('bpmStatus');
    const bpStatusEl = document.getElementById('bpStatus');
    const spo2StatusEl = document.getElementById('spo2Status');

    // History elements
    const historyList = document.getElementById('historyList');
    const exportHistoryBtn = document.getElementById('exportHistoryBtn');
    const clearHistoryBtn = document.getElementById('clearHistoryBtn');

    const CIRCUMFERENCE = 408.4;
    const HISTORY_KEY = 'cardiovision_history_v1';

    let telemetryRunning = true;
    let currentVitals = { bpm: 74, bp: 122, spo2: 98 };

    function showToast(message, type = 'success') {
        const toast = document.createElement('div');
        toast.className = `toast toast-${type}`;
        toast.textContent = message;
        toastContainer.appendChild(toast);
        setTimeout(() => toast.remove(), 3500);
    }

    // Load live model metadata into header badges
    async function loadModelInfo() {
        try {
            const res = await fetch('/api/model-info');
            if (!res.ok) return;
            const info = await res.json();
            if (info.selected_model) {
                engineNameBadge.textContent = `${info.selected_model} (Calibrated)`;
            }
            if (info.test_metrics) {
                engineAucBadge.textContent = `${(info.test_metrics.roc_auc * 100).toFixed(1)}%`;
                engineAccBadge.textContent = `${(info.test_metrics.accuracy * 100).toFixed(1)}%`;
            }
        } catch {
            // Keep default badge text if offline
        }
    }

    // Virtual Vitals Telemetry Simulator & ECG Waveform
    const PRESETS = {
        normal: { bpm: [68, 78], bp: [116, 126], spo2: [97, 99] },
        exercise: { bpm: [132, 152], bp: [136, 148], spo2: [95, 98] },
        highrisk: { bpm: [108, 124], bp: [152, 174], spo2: [92, 95] }
    };

    function randBetween(min, max) {
        return Math.round(min + Math.random() * (max - min));
    }

    function updateTelemetryVitals() {
        if (!telemetryRunning) return;
        const range = PRESETS[telemetryPreset.value] || PRESETS.normal;
        currentVitals = {
            bpm: randBetween(range.bpm[0], range.bpm[1]),
            bp: randBetween(range.bp[0], range.bp[1]),
            spo2: randBetween(range.spo2[0], range.spo2[1]),
        };

        liveBpmEl.innerHTML = `${currentVitals.bpm} <small>bpm</small>`;
        liveBpEl.innerHTML = `${currentVitals.bp} <small>mmHg</small>`;
        liveSpo2El.innerHTML = `${currentVitals.spo2} <small>%</small>`;

        bpmStatusEl.textContent = currentVitals.bpm > 100 ? 'Elevated / Stress' : 'Normal Sinus';
        bpmStatusEl.className = `vital-status ${currentVitals.bpm > 100 ? 'status-warn' : 'status-ok'}`;

        bpStatusEl.textContent = currentVitals.bp >= 140 ? 'Hypertensive' : (currentVitals.bp >= 130 ? 'Elevated' : 'Optimal');
        bpStatusEl.className = `vital-status ${currentVitals.bp >= 140 ? 'status-crit' : (currentVitals.bp >= 130 ? 'status-warn' : 'status-ok')}`;

        spo2StatusEl.textContent = currentVitals.spo2 < 95 ? 'Mild Hypoxia' : 'Normal';
        spo2StatusEl.className = `vital-status ${currentVitals.spo2 < 95 ? 'status-warn' : 'status-ok'}`;
    }

    function startEcgWaveform() {
        if (!ecgCanvas) return;
        const ctx = ecgCanvas.getContext('2d');
        const width = ecgCanvas.width;
        const height = ecgCanvas.height;
        const midY = height / 2 + 4;
        const points = new Array(width).fill(midY);
        let phase = 0;

        function ecgSample(p) {
            // Synthetic P-QRS-T cardiac cycle in [0, 1)
            const t = p % 1;
            if (t > 0.10 && t < 0.18) return -6 * Math.sin(((t - 0.10) / 0.08) * Math.PI);
            if (t >= 0.24 && t < 0.27) return 7 * ((t - 0.24) / 0.03);
            if (t >= 0.27 && t < 0.30) return -34 * Math.sin(((t - 0.27) / 0.03) * Math.PI);
            if (t >= 0.30 && t < 0.33) return 11 * Math.sin(((t - 0.30) / 0.03) * Math.PI);
            if (t >= 0.44 && t < 0.58) return -9 * Math.sin(((t - 0.44) / 0.14) * Math.PI);
            return (Math.random() - 0.5) * 1.2;
        }

        function draw() {
            if (telemetryRunning) {
                const step = (currentVitals.bpm / 60) * 0.022;
                for (let i = 0; i < 3; i++) {
                    phase += step;
                    points.shift();
                    points.push(midY + ecgSample(phase));
                }
            }

            ctx.clearRect(0, 0, width, height);

            // Subtle clinical oscilloscope gridlines
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
            ctx.lineWidth = 1;
            for (let gx = 0; gx < width; gx += 32) {
                ctx.beginPath();
                ctx.moveTo(gx, 0);
                ctx.lineTo(gx, height);
                ctx.stroke();
            }
            for (let gy = 0; gy < height; gy += 24) {
                ctx.beginPath();
                ctx.moveTo(0, gy);
                ctx.lineTo(width, gy);
                ctx.stroke();
            }

            ctx.strokeStyle = '#34d399';
            ctx.lineWidth = 2;
            ctx.beginPath();
            for (let x = 0; x < points.length; x++) {
                if (x === 0) ctx.moveTo(x, points[x]);
                else ctx.lineTo(x, points[x]);
            }
            ctx.stroke();
            requestAnimationFrame(draw);
        }
        requestAnimationFrame(draw);
    }

    toggleTelemetryBtn.addEventListener('click', () => {
        telemetryRunning = !telemetryRunning;
        toggleTelemetryBtn.textContent = telemetryRunning ? 'Pause Stream' : 'Resume Stream';
        telemetryLiveDot.classList.toggle('paused', !telemetryRunning);
    });

    telemetryPreset.addEventListener('change', updateTelemetryVitals);

    syncVitalsBtn.addEventListener('click', () => {
        document.getElementById('RestingBP').value = currentVitals.bp;
        document.getElementById('MaxHR').value = currentVitals.bpm;
        showToast(`Synced RestingBP (${currentVitals.bp} mmHg) & MaxHR (${currentVitals.bpm} bpm) to form.`);
    });

    // Demo Profile Loader
    sampleDataBtn.addEventListener('click', () => {
        const sampleProfiles = [
            {
                Age: 58, Sex: 'M', FastingBS: '1', RestingBP: 145,
                Cholesterol: 260, MaxHR: 110, ChestPainType: 'ASY',
                RestingECG: 'ST', ExerciseAngina: 'Y', Oldpeak: 2.5, ST_Slope: 'Flat'
            },
            {
                Age: 42, Sex: 'F', FastingBS: '0', RestingBP: 120,
                Cholesterol: 210, MaxHR: 170, ChestPainType: 'ATA',
                RestingECG: 'Normal', ExerciseAngina: 'N', Oldpeak: 0.0, ST_Slope: 'Up'
            }
        ];
        const sample = sampleProfiles[Math.floor(Math.random() * sampleProfiles.length)];
        Object.keys(sample).forEach((key) => {
            const input = document.getElementById(key);
            if (input) {
                input.value = sample[key];
                input.classList.remove('input-invalid');
            }
        });
        showToast('Loaded sample clinical profile.');
    });

    // Assessment History helpers
    function getHistory() {
        try {
            return JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]');
        } catch {
            return [];
        }
    }

    function saveAssessment(payload, data) {
        const history = getHistory();
        history.unshift({
            timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
            age: payload.Age,
            sex: payload.Sex,
            risk_level: data.risk_level,
            probability: data.probability,
            prediction: data.prediction,
        });
        localStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(0, 8)));
        renderHistory();
    }

    function renderHistory() {
        const history = getHistory();
        if (!history.length) {
            historyList.innerHTML = '<p class="history-empty">No assessments recorded yet. Run a diagnostic prediction to log it here.</p>';
            return;
        }
        historyList.innerHTML = history.map((item) => {
            const pct = Math.round(item.probability * 100);
            const cls = item.probability >= 0.7 ? 'status-crit' : (item.probability >= 0.4 ? 'status-warn' : 'status-ok');
            return `
                <div class="history-item">
                    <div class="history-item-top">
                        <span>Age ${item.age} • ${item.sex}</span>
                        <span>${item.timestamp}</span>
                    </div>
                    <div class="history-item-main">
                        <span class="${cls}">${item.risk_level}</span>
                        <span>${pct}%</span>
                    </div>
                </div>
            `;
        }).join('');
    }

    exportHistoryBtn.addEventListener('click', () => {
        const history = getHistory();
        if (!history.length) {
            showToast('No assessment history to export.', 'error');
            return;
        }
        const blob = new Blob([JSON.stringify(history, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'cardiovision_assessments.json';
        a.click();
        URL.revokeObjectURL(url);
        showToast('Exported assessment history JSON.');
    });

    clearHistoryBtn.addEventListener('click', () => {
        localStorage.removeItem(HISTORY_KEY);
        renderHistory();
        showToast('Cleared session assessment history.');
    });

    // Form Submit & Inline Validation
    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        const requiredInputs = form.querySelectorAll('input[required], select[required]');
        let hasMissing = false;
        requiredInputs.forEach((el) => {
            const empty = String(el.value).trim() === '';
            el.classList.toggle('input-invalid', empty);
            if (empty) hasMissing = true;
        });
        if (hasMissing) {
            showToast('Please fill in all required clinical fields.', 'error');
            return;
        }

        const formData = new FormData(form);
        const payload = {};
        formData.forEach((value, key) => { payload[key] = value; });

        initialState.classList.add('hidden');
        resultContent.classList.add('hidden');
        loadingState.classList.remove('hidden');
        submitBtn.disabled = true;

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const data = await response.json();
            if (!response.ok || data.status !== 'success') {
                throw new Error(data.errors ? data.errors.join(' | ') : (data.message || 'Prediction failed'));
            }

            renderResult(data);
            saveAssessment(payload, data);
        } catch (error) {
            showToast(`Diagnostic Error: ${error.message}`, 'error');
            initialState.classList.remove('hidden');
        } finally {
            loadingState.classList.add('hidden');
            submitBtn.disabled = false;
        }
    });

    function renderResult(data) {
        const prob = data.probability;
        const probPct = Math.round(prob * 100);
        const riskLevel = data.risk_level;

        gaugeCircle.style.strokeDashoffset = CIRCUMFERENCE;
        setTimeout(() => {
            gaugeCircle.style.strokeDashoffset = CIRCUMFERENCE - (prob * CIRCUMFERENCE);
        }, 100);

        riskBadge.className = 'ambient-badge';
        if (data.prediction === 1 || prob >= 0.5) {
            if (prob >= 0.7) {
                riskBadge.classList.add('badge-high');
                gaugeCircle.style.stroke = 'var(--risk-high)';
                resultTitle.textContent = 'High Cardiac Risk Detected';
            } else {
                riskBadge.classList.add('badge-mod');
                gaugeCircle.style.stroke = 'var(--risk-mod)';
                resultTitle.textContent = 'Moderate Cardiac Risk Detected';
            }
            reportDecision.textContent = 'Positive (Elevated Cardiac Risk)';
            reportDecision.style.color = prob >= 0.7 ? 'var(--risk-high)' : 'var(--risk-mod)';
        } else {
            riskBadge.classList.add('badge-low');
            gaugeCircle.style.stroke = 'var(--risk-low)';
            resultTitle.textContent = 'Low Cardiac Risk Detected';
            reportDecision.textContent = 'Negative (Normal Biomarkers)';
            reportDecision.style.color = 'var(--risk-low)';
        }

        riskBadge.textContent = riskLevel;
        gaugePercentage.textContent = `${probPct}%`;
        reportModel.textContent = data.model_used || 'Calibrated ML Pipeline';

        // Render Top Risk Factor Contributions
        const factors = data.risk_factors || [];
        const maxImpact = Math.max(...factors.map((f) => Math.abs(f.impact)), 1);
        riskFactorsList.innerHTML = factors.map((f) => {
            const isPos = f.impact >= 0;
            const sign = isPos ? '+' : '';
            const widthPct = Math.min(100, Math.round((Math.abs(f.impact) / maxImpact) * 100));
            return `
                <div class="factor-row">
                    <div class="factor-meta">
                        <span class="factor-name">${f.label} <small>(${f.value})</small></span>
                        <span class="factor-impact ${isPos ? 'pos' : 'neg'}">${sign}${f.impact}%</span>
                    </div>
                    <div class="factor-bar-bg">
                        <div class="factor-bar-fill ${isPos ? 'pos' : 'neg'}" style="width: ${widthPct}%"></div>
                    </div>
                </div>
            `;
        }).join('');

        resultContent.classList.remove('hidden');
    }

    // Initialize
    loadModelInfo();
    renderHistory();
    updateTelemetryVitals();
    setInterval(updateTelemetryVitals, 2000);
    startEcgWaveform();
});
