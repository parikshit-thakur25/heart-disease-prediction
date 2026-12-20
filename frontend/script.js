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

    sampleDataBtn.addEventListener('click', loadSampleProfile);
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

    // Form Submission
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
