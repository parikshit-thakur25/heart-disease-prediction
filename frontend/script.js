document.addEventListener('DOMContentLoaded', () => {
    const htmlEl = document.documentElement;
    const themeToggleBtn = document.getElementById('themeToggleBtn');
    const themeIconSun = document.getElementById('themeIconSun');
    const themeIconMoon = document.getElementById('themeIconMoon');
    const themeLabel = document.getElementById('themeLabel');

    const landingView = document.getElementById('landingView');
    const consoleView = document.getElementById('consoleView');
    const navOverviewBtn = document.getElementById('navOverviewBtn');
    const navConsoleBtn = document.getElementById('navConsoleBtn');
    const brandHomeLink = document.getElementById('brandHomeLink');
    const launchConsoleBtn = document.getElementById('launchConsoleBtn');
    const launchSampleBtn = document.getElementById('launchSampleBtn');

    const form = document.getElementById('predictionForm');
    const submitBtn = document.getElementById('submitBtn');
    const submitSpinner = document.getElementById('submitSpinner');
    const submitBtnText = document.getElementById('submitBtnText');
    const sampleDataBtn = document.getElementById('sampleDataBtn');
    const resetFormBtn = document.getElementById('resetFormBtn');
    const formErrorBanner = document.getElementById('formErrorBanner');

    const initialState = document.getElementById('initialState');
    const loadingState = document.getElementById('loadingState');
    const resultContent = document.getElementById('resultContent');

    const scoreBarFill = document.getElementById('scoreBarFill');
    const gaugePercentage = document.getElementById('gaugePercentage');
    const riskBadge = document.getElementById('riskBadge');
    const driversSub = document.getElementById('driversSub');
    const riskFactorsList = document.getElementById('riskFactorsList');

    const engineNameBadge = document.getElementById('engineNameBadge');
    const engineAucBadge = document.getElementById('engineAucBadge');
    const engineAccBadge = document.getElementById('engineAccBadge');
    const engineRecallBadge = document.getElementById('engineRecallBadge');
    const toastContainer = document.getElementById('toastContainer');

    const CIRCUMFERENCE = 408.4;
    const THEME_KEY = 'cardiovision_theme';

    function showToast(message, type = 'success') {
        const toast = document.createElement('div');
        toast.className = `toast toast-${type}`;
        toast.textContent = message;
        toastContainer.appendChild(toast);
        setTimeout(() => toast.remove(), 3500);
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

    // View Switching (Overview Landing <-> Diagnostic Console)
    function showView(view) {
        const isConsole = view === 'console';
        landingView.classList.toggle('hidden', isConsole);
        consoleView.classList.toggle('hidden', !isConsole);
        navOverviewBtn.classList.toggle('active', !isConsole);
        if (navConsoleBtn) navConsoleBtn.classList.toggle('active', isConsole);
        window.scrollTo({ top: 0, behavior: 'smooth' });
    }

    navOverviewBtn.addEventListener('click', () => showView('landing'));
    brandHomeLink.addEventListener('click', (e) => {
        e.preventDefault();
        showView('landing');
    });
    if (navConsoleBtn) navConsoleBtn.addEventListener('click', () => showView('console'));
    launchConsoleBtn.addEventListener('click', () => showView('console'));

    function loadSampleProfile() {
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
    }

    function showFormError(msg) {
        if (!formErrorBanner) return;
        formErrorBanner.textContent = msg;
        formErrorBanner.classList.remove('hidden');
    }

    function clearFormError() {
        if (!formErrorBanner) return;
        formErrorBanner.textContent = '';
        formErrorBanner.classList.add('hidden');
    }

    sampleDataBtn.addEventListener('click', () => {
        clearFormError();
        loadSampleProfile();
    });

    if (resetFormBtn) {
        resetFormBtn.addEventListener('click', () => {
            form.reset();
            clearFormError();
            form.querySelectorAll('.input-invalid').forEach((el) => el.classList.remove('input-invalid'));
            resultContent.classList.add('hidden');
            loadingState.classList.add('hidden');
            initialState.classList.remove('hidden');
            showToast('Form cleared.');
        });
    }

    if (launchSampleBtn) {
        launchSampleBtn.addEventListener('click', () => {
            showView('console');
            loadSampleProfile();
        });
    }

    // Load live model metadata
    async function loadModelInfo() {
        try {
            const res = await fetch('/api/model-info');
            if (!res.ok) return;
            const info = await res.json();
            if (info.selected_model && engineNameBadge) {
                engineNameBadge.textContent = `Calibrated ${info.selected_model} Engine`;
            }
            if (info.test_metrics) {
                engineAccBadge.textContent = `${(info.test_metrics.accuracy * 100).toFixed(1)}%`;
                engineAucBadge.textContent = `${(info.test_metrics.roc_auc * 100).toFixed(1)}%`;
                engineRecallBadge.textContent = `${(info.test_metrics.recall * 100).toFixed(1)}%`;
            }
        } catch {
            // Keep defaults if offline
        }
    }

    // Form Submission with strict numeric bounds & timeout handling
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        clearFormError();

        const requiredInputs = form.querySelectorAll('input[required], select[required]');
        const errors = [];

        requiredInputs.forEach((el) => {
            const raw = String(el.value).trim();
            let invalid = raw === '';
            if (!invalid && el.type === 'number') {
                const num = Number(raw);
                const min = el.min !== '' ? Number(el.min) : -Infinity;
                const max = el.max !== '' ? Number(el.max) : Infinity;
                if (Number.isNaN(num) || num < min || num > max) {
                    invalid = true;
                    const label = form.querySelector(`label[for="${el.id}"]`)?.textContent || el.name;
                    errors.push(`${label} (${min}–${max})`);
                }
            } else if (invalid) {
                const label = form.querySelector(`label[for="${el.id}"]`)?.textContent || el.name;
                errors.push(`${label} is required`);
            }
            el.classList.toggle('input-invalid', invalid);
        });

        if (errors.length > 0) {
            showFormError(`Please check: ${errors.join(', ')}.`);
            return;
        }

        const formData = new FormData(form);
        const payload = {};
        formData.forEach((value, key) => { payload[key] = value; });

        initialState.classList.add('hidden');
        resultContent.classList.add('hidden');
        loadingState.classList.remove('hidden');
        submitBtn.disabled = true;
        if (submitSpinner) submitSpinner.classList.remove('hidden');
        if (submitBtnText) submitBtnText.textContent = 'Running Assessment...';

        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 30000);

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
                signal: controller.signal
            });

            const data = await response.json();
            if (!response.ok || data.status !== 'success') {
                throw new Error(data.errors ? data.errors.join(' | ') : (data.message || 'Prediction failed'));
            }

            renderResult(data);
        } catch (error) {
            const msg = error.name === 'AbortError'
                ? 'Request timed out (server may be waking up). Please try again.'
                : error.message;
            showFormError(`Diagnostic Error: ${msg}`);
            showToast(`Diagnostic Error: ${msg}`, 'error');
            initialState.classList.remove('hidden');
        } finally {
            clearTimeout(timeoutId);
            loadingState.classList.add('hidden');
            submitBtn.disabled = false;
            if (submitSpinner) submitSpinner.classList.add('hidden');
            if (submitBtnText) submitBtnText.textContent = 'Run Diagnostic Assessment';
        }
    });

    function renderResult(data) {
        const prob = data.probability;
        const probPct = Math.round(prob * 100);
        const riskLevel = data.risk_level;

        scoreBarFill.style.width = '0%';
        setTimeout(() => {
            scoreBarFill.style.width = `${probPct}%`;
        }, 60);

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

        riskBadge.textContent = riskLevel;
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

        resultContent.classList.remove('hidden');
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

    loadModelInfo();
    initNetworkBackground();
});
