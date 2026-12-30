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
        MaxHR: { min: 50, max: 220, integer: true, label: 'Maximum heart rate' },
        Oldpeak: { min: -2.0, max: 10.0, integer: false, label: 'ST depression (Oldpeak)' },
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

    function showToast(message) {
        const toast = document.createElement('div');
        toast.className = 'toast';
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
                if (errEl) errEl.textContent = 'Enter a valid number.';
                return false;
            }
            if (rule.integer && !Number.isInteger(num)) {
                input.classList.add('input-invalid');
                if (errEl) errEl.textContent = 'Must be a whole number.';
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
    function applyPreset(presetKey) {
        const sample = PRESETS[presetKey];
        Object.keys(sample).forEach((key) => {
            const input = document.getElementById(key);
            if (input) input.value = sample[key];
        });
        clearAllFieldErrors();
        setDiagnosticState('idle');
    }

    lowRiskSampleBtn.addEventListener('click', () => applyPreset('low'));
    highRiskSampleBtn.addEventListener('click', () => applyPreset('high'));

    resetFormBtn.addEventListener('click', () => {
        form.reset();
        clearAllFieldErrors();
        setDiagnosticState('idle');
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

        scoreBarFill.style.transform = 'scaleX(0)';
        setTimeout(() => {
            scoreBarFill.style.transform = `scaleX(${Math.max(0, Math.min(1, prob))})`;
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
        riskFactorsList.replaceChildren();
        factors.forEach((f) => {
            const isPos = f.impact >= 0;
            const sign = isPos ? '+' : '';
            const scale = Math.min(1, Math.abs(f.impact) / maxImpact);

            const row = document.createElement('div');
            row.className = 'factor-row';

            const meta = document.createElement('div');
            meta.className = 'factor-meta';

            const nameSpan = document.createElement('span');
            nameSpan.className = 'factor-name';
            nameSpan.textContent = `${f.label} `;

            const valSpan = document.createElement('span');
            valSpan.className = 'factor-val';
            valSpan.textContent = String(f.value ?? '');
            nameSpan.appendChild(valSpan);

            const impactSpan = document.createElement('span');
            impactSpan.className = `factor-impact ${isPos ? 'pos' : 'neg'}`;
            impactSpan.textContent = `${sign}${f.impact} pp`;

            meta.appendChild(nameSpan);
            meta.appendChild(impactSpan);

            const barBg = document.createElement('div');
            barBg.className = 'factor-bar-bg';

            const barFill = document.createElement('div');
            barFill.className = `factor-bar-fill ${isPos ? 'pos' : 'neg'}`;
            barFill.style.transform = `scaleX(${scale.toFixed(3)})`;
            barBg.appendChild(barFill);

            row.appendChild(meta);
            row.appendChild(barBg);
            riskFactorsList.appendChild(row);
        });
    }

    setDiagnosticState('idle');
    warmupAndLoadModelInfo();
});
