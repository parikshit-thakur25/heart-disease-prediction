document.addEventListener('DOMContentLoaded', () => {
    const htmlEl = document.documentElement;
    const themeToggleBtn = document.getElementById('themeToggleBtn');
    const themeIconSun = document.getElementById('themeIconSun');
    const themeIconMoon = document.getElementById('themeIconMoon');
    const themeLabel = document.getElementById('themeLabel');

    const landingView = document.getElementById('landingView');
    const consoleView = document.getElementById('consoleView');
    const navOverviewBtn = document.getElementById('navOverviewBtn');
    const brandHomeLink = document.getElementById('brandHomeLink');
    const launchConsoleBtn = document.getElementById('launchConsoleBtn');

    const form = document.getElementById('predictionForm');
    const submitBtn = document.getElementById('submitBtn');
    const submitSpinner = document.getElementById('submitSpinner');
    const submitBtnText = document.getElementById('submitBtnText');
    const lowRiskSampleBtn = document.getElementById('lowRiskSampleBtn');
    const highRiskSampleBtn = document.getElementById('highRiskSampleBtn');
    const resetFormBtn = document.getElementById('resetFormBtn');

    // Mutually Exclusive Diagnostic Output States
    const stateIdle = document.getElementById('stateIdle');
    const stateLoading = document.getElementById('stateLoading');
    const stateError = document.getElementById('stateError');
    const stateSuccess = document.getElementById('stateSuccess');

    const loadingSubtext = document.getElementById('loadingSubtext');
    const errorCardMessage = document.getElementById('errorCardMessage');
    const retryAssessmentBtn = document.getElementById('retryAssessmentBtn');

    const scoreBarFill = document.getElementById('scoreBarFill');
    const gaugePercentage = document.getElementById('gaugePercentage');
    const riskBadge = document.getElementById('riskBadge');
    const driversSub = document.getElementById('driversSub');
    const riskFactorsList = document.getElementById('riskFactorsList');

    const engineAucBadge = document.getElementById('engineAucBadge');
    const engineAccBadge = document.getElementById('engineAccBadge');
    const engineRecallBadge = document.getElementById('engineRecallBadge');
    const toastContainer = document.getElementById('toastContainer');

    const THEME_KEY = 'cardiovision_theme';

    const NUMERIC_RULES = {
        Age: { min: 18, max: 120, integer: true, label: 'Age' },
        RestingBP: { min: 60, max: 250, integer: false, label: 'Resting BP' },
        Cholesterol: { min: 80, max: 600, integer: false, label: 'Cholesterol' },
        MaxHR: { min: 50, max: 220, integer: true, label: 'Maximum Heart Rate' },
        Oldpeak: { min: -2.0, max: 10.0, integer: false, label: 'ST Depression (Oldpeak)' },
    };

    const PRESETS = {
        low: {
            Age: 42, Sex: 'F', FastingBS: '0', RestingBP: 118,
            Cholesterol: 195, MaxHR: 172, ChestPainType: 'ATA',
            RestingECG: 'Normal', ExerciseAngina: 'N', Oldpeak: 0.0, ST_Slope: 'Up'
        },
        high: {
            Age: 58, Sex: 'M', FastingBS: '1', RestingBP: 145,
            Cholesterol: 260, MaxHR: 110, ChestPainType: 'ASY',
            RestingECG: 'ST', ExerciseAngina: 'Y', Oldpeak: 2.5, ST_Slope: 'Flat'
        }
    };

    let coldStartTimer = null;

    function showToast(message, type = 'success') {
        const toast = document.createElement('div');
        toast.className = `toast toast-${type}`;
        toast.textContent = message;
        toastContainer.appendChild(toast);
        setTimeout(() => toast.remove(), 3500);
    }

    // Mutually Exclusive State Machine: idle | loading | success | error
    function setDiagnosticState(state, detail = '') {
        if (coldStartTimer) {
            clearTimeout(coldStartTimer);
            coldStartTimer = null;
        }

        stateIdle.classList.toggle('hidden', state !== 'idle');
        stateLoading.classList.toggle('hidden', state !== 'loading');
        stateError.classList.toggle('hidden', state !== 'error');
        stateSuccess.classList.toggle('hidden', state !== 'success');

        if (state === 'loading') {
            loadingSubtext.textContent = 'Running calibrated model inference...';
            coldStartTimer = setTimeout(() => {
                loadingSubtext.textContent = 'Waking up inference server on Render (~20–30s on first request)...';
            }, 4000);
        } else if (state === 'error') {
            errorCardMessage.textContent = detail || 'Unable to complete assessment. Please check your inputs and try again.';
        }
    }

    // Theme Management (Light / Dark)
    function applyTheme(theme) {
        htmlEl.setAttribute('data-theme', theme);
        localStorage.setItem(THEME_KEY, theme);
        const isDark = theme === 'dark';
        themeIconSun.classList.toggle('hidden', !isDark);
        themeIconMoon.classList.toggle('hidden', isDark);
        themeLabel.textContent = isDark ? 'Light' : 'Dark';
    }

    const savedTheme = localStorage.getItem(THEME_KEY) || 'dark';
    applyTheme(savedTheme);

    themeToggleBtn.addEventListener('click', () => {
        const next = htmlEl.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
        applyTheme(next);
    });

    // View Switching (Overview <-> Diagnostic Console)
    function showView(view) {
        const isConsole = view === 'console';
        landingView.classList.toggle('hidden', isConsole);
        consoleView.classList.toggle('hidden', !isConsole);
        navOverviewBtn.classList.toggle('active', !isConsole);
        window.scrollTo({ top: 0, behavior: 'smooth' });
    }

    navOverviewBtn.addEventListener('click', () => showView('landing'));
    brandHomeLink.addEventListener('click', (e) => {
        e.preventDefault();
        showView('landing');
    });
    launchConsoleBtn.addEventListener('click', () => showView('console'));

    // Real-Time Field-Level Validation
    function validateField(input) {
        const rule = NUMERIC_RULES[input.name];
        const errEl = document.getElementById(`err-${input.name}`);
        const raw = String(input.value).trim();

        if (raw === '') {
            input.classList.add('input-invalid');
            if (errEl) errEl.textContent = `${rule ? rule.label : input.name} is required.`;
            return false;
        }

        if (rule) {
            const num = Number(raw);
            if (!Number.isFinite(num)) {
                input.classList.add('input-invalid');
                if (errEl) errEl.textContent = `Enter a valid number.`;
                return false;
            }
            if (rule.integer && !Number.isInteger(num)) {
                input.classList.add('input-invalid');
                if (errEl) errEl.textContent = `Must be a whole number.`;
                return false;
            }
            if (num < rule.min || num > rule.max) {
                input.classList.add('input-invalid');
                if (errEl) errEl.textContent = `Must be between ${rule.min} and ${rule.max}.`;
                return false;
            }
        }

        input.classList.remove('input-invalid');
        if (errEl) errEl.textContent = '';
        return true;
    }

    function clearAllFieldErrors() {
        form.querySelectorAll('.input-invalid').forEach((el) => el.classList.remove('input-invalid'));
        form.querySelectorAll('.field-error').forEach((el) => { el.textContent = ''; });
    }

    Object.keys(NUMERIC_RULES).forEach((name) => {
        const input = document.getElementById(name);
        if (!input) return;
        input.addEventListener('input', () => validateField(input));
        input.addEventListener('blur', () => validateField(input));
    });

    // Two-Tier Sample Presets
    function applyPreset(presetKey, label) {
        const sample = PRESETS[presetKey];
        Object.keys(sample).forEach((key) => {
            const input = document.getElementById(key);
            if (input) input.value = sample[key];
        });
        clearAllFieldErrors();
        setDiagnosticState('idle');
        showToast(`Loaded ${label} profile.`);
    }

    lowRiskSampleBtn.addEventListener('click', () => applyPreset('low', 'Low-Risk Sample'));
    highRiskSampleBtn.addEventListener('click', () => applyPreset('high', 'High-Risk Sample'));

    resetFormBtn.addEventListener('click', () => {
        form.reset();
        clearAllFieldErrors();
        setDiagnosticState('idle');
        showToast('Form cleared.');
    });

    // Pre-warm Render container & load live model metrics
    async function warmupAndLoadModelInfo() {
        fetch('/health').catch(() => {});
        try {
            const res = await fetch('/api/model-info');
            if (!res.ok) return;
            const info = await res.json();
            if (info.test_metrics) {
                engineAccBadge.textContent = `${(info.test_metrics.accuracy * 100).toFixed(1)}%`;
                engineAucBadge.textContent = `${(info.test_metrics.roc_auc * 100).toFixed(1)}%`;
                engineRecallBadge.textContent = `${(info.test_metrics.recall * 100).toFixed(1)}%`;
            }
        } catch {
            // Keep static defaults if offline
        }
    }

    async function runPrediction() {
        let allValid = true;
        Object.keys(NUMERIC_RULES).forEach((name) => {
            const input = document.getElementById(name);
            if (input && !validateField(input)) allValid = false;
        });

        if (!allValid) {
            setDiagnosticState('error', 'Please fix the highlighted fields before running the assessment.');
            return;
        }

        const formData = new FormData(form);
        const payload = {};
        formData.forEach((value, key) => { payload[key] = value; });

        setDiagnosticState('loading');
        submitBtn.disabled = true;
        submitSpinner.classList.remove('hidden');
        submitBtnText.textContent = 'Running Assessment...';

        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 35000);

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
                signal: controller.signal
            });

            const data = await response.json();
            if (!response.ok || data.status !== 'success') {
                if (data.fields) {
                    Object.entries(data.fields).forEach(([field, reason]) => {
                        const input = document.getElementById(field);
                        const errEl = document.getElementById(`err-${field}`);
                        if (input) input.classList.add('input-invalid');
                        if (errEl) errEl.textContent = reason;
                    });
                    throw new Error(Object.values(data.fields).join(' '));
                }
                throw new Error(data.message || data.error || 'Prediction failed.');
            }

            renderResult(data);
        } catch (error) {
            const msg = error.name === 'AbortError'
                ? 'Request timed out after 35s while waiting for the server. Please retry.'
                : error.message;
            setDiagnosticState('error', msg);
        } finally {
            clearTimeout(timeoutId);
            submitBtn.disabled = false;
            submitSpinner.classList.add('hidden');
            submitBtnText.textContent = 'Run Diagnostic Assessment';
        }
    }

    form.addEventListener('submit', (e) => {
        e.preventDefault();
        runPrediction();
    });

    retryAssessmentBtn.addEventListener('click', runPrediction);

    function renderResult(data) {
        const prob = data.probability;
        const probPct = Math.round(prob * 100);

        setDiagnosticState('success');

        scoreBarFill.style.width = '0%';
        setTimeout(() => {
            scoreBarFill.style.width = `${probPct}%`;
        }, 50);

        riskBadge.className = 'risk-pill';
        if (prob >= 0.7) {
            riskBadge.classList.add('badge-high');
            scoreBarFill.style.backgroundColor = 'var(--risk-high)';
        } else if (prob >= 0.3) {
            riskBadge.classList.add('badge-mod');
            scoreBarFill.style.backgroundColor = 'var(--risk-mod)';
        } else {
            riskBadge.classList.add('badge-low');
            scoreBarFill.style.backgroundColor = 'var(--risk-low)';
        }

        riskBadge.textContent = data.risk_level;
        gaugePercentage.textContent = `${probPct}%`;
        if (driversSub && data.baseline_percentage != null) {
            driversSub.textContent = `vs. ${data.baseline_percentage}% baseline`;
        }

        const factors = (data.risk_factors || []).slice(0, 5);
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
    }

    function initNetworkBackground() {
        const canvas = document.getElementById('bgNetworkCanvas');
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        let width = 0;
        let height = 0;
        const NODE_COUNT = 52;
        const MAX_DIST = 145;
        const nodes = [];

        function resize() {
            width = canvas.width = window.innerWidth;
            height = canvas.height = window.innerHeight;
        }
        resize();
        window.addEventListener('resize', resize);

        for (let i = 0; i < NODE_COUNT; i++) {
            nodes.push({
                x: Math.random() * width,
                y: Math.random() * height,
                vx: (Math.random() - 0.5) * 0.45,
                vy: (Math.random() - 0.5) * 0.45,
                r: 1.4 + Math.random() * 1.4,
            });
        }

        function tick() {
            const isDark = htmlEl.getAttribute('data-theme') === 'dark';
            ctx.clearRect(0, 0, width, height);

            for (let i = 0; i < nodes.length; i++) {
                const a = nodes[i];
                a.x += a.vx;
                a.y += a.vy;
                if (a.x < 0 || a.x > width) a.vx *= -1;
                if (a.y < 0 || a.y > height) a.vy *= -1;

                ctx.fillStyle = isDark ? 'rgba(167, 139, 250, 0.55)' : 'rgba(67, 56, 202, 0.55)';
                ctx.beginPath();
                ctx.arc(a.x, a.y, a.r, 0, Math.PI * 2);
                ctx.fill();

                for (let j = i + 1; j < nodes.length; j++) {
                    const b = nodes[j];
                    const dx = a.x - b.x;
                    const dy = a.y - b.y;
                    const dist = Math.hypot(dx, dy);
                    if (dist < MAX_DIST) {
                        const alpha = (1 - dist / MAX_DIST) * (isDark ? 0.28 : 0.32);
                        ctx.strokeStyle = isDark
                            ? `rgba(167, 139, 250, ${alpha.toFixed(3)})`
                            : `rgba(67, 56, 202, ${alpha.toFixed(3)})`;
                        ctx.lineWidth = isDark ? 1 : 1.15;
                        ctx.beginPath();
                        ctx.moveTo(a.x, a.y);
                        ctx.lineTo(b.x, b.y);
                        ctx.stroke();
                    }
                }
            }
            requestAnimationFrame(tick);
        }
        requestAnimationFrame(tick);
    }

    setDiagnosticState('idle');
    warmupAndLoadModelInfo();
    initNetworkBackground();
});
