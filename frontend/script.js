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

    // Circular SVG Circumference (2 * PI * 65) = ~408.4
    const CIRCUMFERENCE = 408.4;

    // Load Demo Profile Button
    sampleDataBtn.addEventListener('click', () => {
        const sampleProfiles = [
            {
                Age: 58, Sex: "M", FastingBS: "1", RestingBP: 145,
                Cholesterol: 260, MaxHR: 110, ChestPainType: "ASY",
                RestingECG: "ST", ExerciseAngina: "Y", Oldpeak: 2.5, ST_Slope: "Flat"
            },
            {
                Age: 42, Sex: "F", FastingBS: "0", RestingBP: 120,
                Cholesterol: 210, MaxHR: 170, ChestPainType: "ATA",
                RestingECG: "Normal", ExerciseAngina: "N", Oldpeak: 0.0, ST_Slope: "Up"
            }
        ];
        
        const sample = sampleProfiles[Math.floor(Math.random() * sampleProfiles.length)];
        Object.keys(sample).forEach(key => {
            const input = document.getElementById(key);
            if (input) input.value = sample[key];
        });
    });

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const formData = new FormData(form);
        const payload = {};
        formData.forEach((value, key) => { payload[key] = value; });

        // Switch to Loading State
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
                throw new Error(data.message || (data.errors ? data.errors.join(', ') : 'Prediction failed'));
            }

            // Render Results
            renderResult(data);

        } catch (error) {
            alert(`Diagnostic Error: ${error.message}`);
            initialState.classList.remove('hidden');
        } finally {
            loadingState.classList.add('hidden');
            submitBtn.disabled = false;
        }
    });

    function renderResult(data) {
        const prob = data.probability; // e.g. 0.9542
        const probPct = Math.round(prob * 100);
        const riskLevel = data.risk_level;

        // Reset Gauge
        gaugeCircle.style.strokeDashoffset = CIRCUMFERENCE;

        // Animate SVG Gauge Arc
        setTimeout(() => {
            const offset = CIRCUMFERENCE - (prob * CIRCUMFERENCE);
            gaugeCircle.style.strokeDashoffset = offset;
        }, 100);

        // Update Gauge Stroke & Badge Color Ambiance
        riskBadge.className = 'ambient-badge';
        
        if (data.prediction === 1) {
            if (prob >= 0.7) {
                riskBadge.classList.add('badge-high');
                gaugeCircle.style.stroke = 'var(--risk-high)';
            } else {
                riskBadge.classList.add('badge-mod');
                gaugeCircle.style.stroke = 'var(--risk-mod)';
            }
            resultTitle.textContent = 'High Cardiac Risk Detected';
            reportDecision.textContent = 'Positive (Heart Disease Risk)';
            reportDecision.style.color = 'var(--risk-high)';
        } else {
            riskBadge.classList.add('badge-low');
            gaugeCircle.style.stroke = 'var(--risk-low)';
            resultTitle.textContent = 'Low Cardiac Risk Detected';
            reportDecision.textContent = 'Negative (Normal Biomarkers)';
            reportDecision.style.color = 'var(--risk-low)';
        }

        riskBadge.textContent = riskLevel;
        gaugePercentage.textContent = `${probPct}%`;

        resultContent.classList.remove('hidden');
    }
});
