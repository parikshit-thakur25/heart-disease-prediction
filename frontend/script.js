document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('predictionForm');
    const submitBtn = document.getElementById('submitBtn');
    const sampleDataBtn = document.getElementById('sampleDataBtn');
    
    const initialState = document.getElementById('initialState');
    const loadingState = document.getElementById('loadingState');
    const resultContent = document.getElementById('resultContent');
    
    const riskBadge = document.getElementById('riskBadge');
    const resultTitle = document.getElementById('resultTitle');
    const confidenceFill = document.getElementById('confidenceFill');
    const confidenceScore = document.getElementById('confidenceScore');
    const riskCategoryText = document.getElementById('riskCategoryText');

    // Demo Sample Data Generator (Typical High/Low Risk Profile)
    sampleDataBtn.addEventListener('click', () => {
        const sampleProfiles = [
            {
                Age: 58, Sex: "M", FastingBS: "1", RestingBP: 145,
                Cholesterol: 260, MaxHR: 110, ChestPainType: "ASY",
                RestingECG: "ST", ExerciseAngina: "Y", Oldpeak: 2.5, ST_Slope: "Flat"
            },
            {
                Age: 41, Sex: "F", FastingBS: "0", RestingBP: 120,
                Cholesterol: 210, MaxHR: 170, ChestPainType: "ATA",
                RestingECG: "Normal", ExerciseAngina: "N", Oldpeak: 0.0, ST_Slope: "Up"
            }
        ];
        
        // Pick random profile
        const sample = sampleProfiles[Math.floor(Math.random() * sampleProfiles.length)];
        
        Object.keys(sample).forEach(key => {
            const input = document.getElementById(key);
            if (input) input.value = sample[key];
        });
    });

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // Collect form data
        const formData = new FormData(form);
        const payload = {};
        formData.forEach((value, key) => {
            payload[key] = value;
        });

        // UI State: Loading
        initialState.classList.add('hidden');
        resultContent.classList.add('hidden');
        loadingState.classList.remove('hidden');
        submitBtn.disabled = true;

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(payload)
            });

            const data = await response.json();

            if (!response.ok || data.status !== 'success') {
                throw new Error(data.message || (data.errors ? data.errors.join(', ') : 'Prediction failed'));
            }

            // Update Results Card UI
            renderResult(data);

        } catch (error) {
            alert(`Error: ${error.message}`);
            initialState.classList.remove('hidden');
        } finally {
            loadingState.classList.add('hidden');
            submitBtn.disabled = false;
        }
    });

    function renderResult(data) {
        const prob = data.probability;
        const probPct = data.confidence_percentage;
        const riskLevel = data.risk_level; // "High Risk", "Moderate Risk", "Low Risk"

        // Set Badges & Colors
        riskBadge.className = 'risk-badge';
        confidenceFill.className = 'confidence-fill';

        if (data.prediction === 1) {
            riskBadge.classList.add('risk-high');
            confidenceFill.style.background = 'var(--risk-high)';
            resultTitle.textContent = 'High Probability of Heart Disease';
        } else {
            riskBadge.classList.add('risk-low');
            confidenceFill.style.background = 'var(--risk-low)';
            resultTitle.textContent = 'No Heart Disease Detected';
        }

        riskBadge.textContent = riskLevel;
        confidenceScore.textContent = probPct;
        confidenceFill.style.width = probPct;
        riskCategoryText.textContent = `${riskLevel} (${probPct} estimated probability)`;

        resultContent.classList.remove('hidden');
    }
});
