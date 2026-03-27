/**
 * Audio Doppler Analysis — Frontend Controller
 * Handles file upload, mic recording, API call, Web Audio real-time visualizer, and results.
 * Updated for YAMNet vehicle classification + Doppler pipeline.
 */
(function () {
    'use strict';

    // ── DOM refs ─────────────────────────────────────────────────────────
    const fileInput      = document.getElementById('audio-file-input');
    const fileName       = document.getElementById('audio-file-name');
    const btnProcess     = document.getElementById('btn-process-audio');
    const btnMic         = document.getElementById('btn-mic-audio');
    const canvas         = document.getElementById('audio-visualizer');
    const ctx            = canvas.getContext('2d');
    const placeholder    = document.getElementById('audio-viz-placeholder');
    const processing     = document.getElementById('audio-processing');
    const alertBanner    = document.getElementById('audio-alert');
    const alertText      = document.getElementById('audio-alert-text');
    const elVehicle      = document.getElementById('audio-vehicle');
    const elConfidence   = document.getElementById('audio-confidence');
    const elConfBar      = document.getElementById('audio-confidence-bar');
    const elStatus       = document.getElementById('audio-status');
    const elVelocity     = document.getElementById('audio-velocity');
    const elRisk         = document.getElementById('audio-risk');
    const vehicleCard    = document.getElementById('audio-vehicle-card');
    const statusCard     = document.getElementById('audio-status-card');
    const riskCard       = document.getElementById('audio-risk-card');

    let selectedFile = null;
    let animationId = null;

    // Web Audio
    let audioCtx = null;
    let analyser = null;
    let gainNode = null;

    // Playback
    let audioElement = null;
    let mediaSource = null;
    let currentBlobUrl = null;

    // Microphone
    let micStream     = null;
    let micSource     = null;
    let mediaRecorder = null;
    let micChunks     = [];
    let isRecording   = false;

    const BAR_COUNT = 48;

    // ── Lazy Audio Context ──────────────────────────────────────────────
    function ensureAudioCtx() {
        if (!audioCtx) {
            audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            analyser = audioCtx.createAnalyser();
            analyser.fftSize = 128;
            analyser.smoothingTimeConstant = 0.5;
            gainNode = audioCtx.createGain();
            gainNode.gain.value = 1;
            // Permanent chain: analyser → gain → speakers
            analyser.connect(gainNode);
            gainNode.connect(audioCtx.destination);
        }
        if (audioCtx.state === 'suspended') {
            audioCtx.resume();
        }
    }

    // ── Cleanup helpers ─────────────────────────────────────────────────
    function killPlayback() {
        if (audioElement) {
            audioElement.pause();
            audioElement.removeAttribute('src');
            audioElement.load();
            audioElement = null;
        }
        if (mediaSource) {
            try { mediaSource.disconnect(); } catch (_) {}
            mediaSource = null;
        }
        if (currentBlobUrl) {
            URL.revokeObjectURL(currentBlobUrl);
            currentBlobUrl = null;
        }
    }

    function killMic() {
        if (micSource) {
            try { micSource.disconnect(); } catch (_) {}
            micSource = null;
        }
        if (micStream) {
            micStream.getTracks().forEach(t => t.stop());
            micStream = null;
        }
    }

    function stopViz() {
        if (animationId) {
            cancelAnimationFrame(animationId);
            animationId = null;
        }
    }

    function fullStop() {
        killPlayback();
        killMic();
        stopViz();
    }

    // ── File Selection ──────────────────────────────────────────────────
    fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) {
            selectedFile = fileInput.files[0];
            fileName.textContent = selectedFile.name;
            btnProcess.disabled = false;
        }
    });

    // ── Microphone Recording ────────────────────────────────────────────
    btnMic.addEventListener('click', async () => {
        if (isRecording) {
            if (mediaRecorder && mediaRecorder.state !== 'inactive') {
                mediaRecorder.stop();
            }
            isRecording = false;
            btnMic.classList.remove('recording');
            btnMic.innerHTML = micBtnHTML;
            return;
        }

        try {
            fullStop();
            ensureAudioCtx();

            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            micStream = stream;

            micSource = audioCtx.createMediaStreamSource(stream);
            gainNode.gain.value = 0; // mute to prevent feedback
            micSource.connect(analyser);

            mediaRecorder = new MediaRecorder(stream);
            micChunks = [];

            mediaRecorder.ondataavailable = (e) => {
                if (e.data.size > 0) micChunks.push(e.data);
            };

            mediaRecorder.onstop = () => {
                killMic();
                gainNode.gain.value = 1;
                stopViz();

                if (micChunks.length === 0) return;

                const blob = new Blob(micChunks, { type: 'audio/webm' });
                selectedFile = new File([blob], 'mic_recording.webm', { type: 'audio/webm' });
                fileName.textContent = 'Mic Recording';
                btnProcess.disabled = false;

                processAudio();
            };

            showCanvas();
            startVisualizer({ r: 100, g: 140, b: 200 });

            mediaRecorder.start();
            isRecording = true;
            btnMic.classList.add('recording');
            btnMic.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"></rect></svg> Stop`;

            resetResults();
            alertBanner.classList.add('hidden');

        } catch (err) {
            console.error('Mic access error:', err);
            alert('Microphone access denied or not available.');
        }
    });

    const micBtnHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg> Record Mic`;

    // ── Process Button ──────────────────────────────────────────────────
    btnProcess.addEventListener('click', () => processAudio());

    async function processAudio() {
        if (!selectedFile) return;

        fullStop();

        processing.classList.remove('hidden');
        btnProcess.disabled = true;
        alertBanner.classList.add('hidden');
        resetResults();

        try {
            const formData = new FormData();
            formData.append('file', selectedFile);

            // 35s timeout — backend has its own 30s timeout
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 35000);

            const resp = await fetch('/api/analyze-audio', {
                method: 'POST',
                body: formData,
                signal: controller.signal,
            });
            clearTimeout(timeoutId);

            if (!resp.ok) throw new Error('Server error: ' + resp.status);

            const data = await resp.json();
            console.log('[Audio] API response:', data);

            if (data.error) {
                elStatus.textContent = 'Error';
                elVelocity.textContent = data.error;
                return;
            }

            displayResults(data);

        } catch (err) {
            console.error('Audio processing error:', err);
            elStatus.textContent = 'Error';
            elVelocity.textContent = String(err.message || err);
        } finally {
            processing.classList.add('hidden');
            btnProcess.disabled = false;
        }
    }

    // ── Display Results ─────────────────────────────────────────────────
    function displayResults(data) {
        // ─ Vehicle Detection ─
        vehicleCard.className = 'audio-result-card glass-panel';
        if (data.vehicle_detected) {
            elVehicle.textContent = 'Yes';
            vehicleCard.classList.add('audio-vehicle-yes');
            if (data.vehicle_class) {
                elVehicle.textContent = 'Yes — ' + data.vehicle_class;
            }
        } else {
            elVehicle.textContent = 'No';
            vehicleCard.classList.add('audio-vehicle-no');
        }

        // ─ Confidence ─
        const confPct = Math.round((data.confidence || 0) * 100);
        elConfidence.textContent = confPct + '%';
        elConfBar.style.width = confPct + '%';
        if (confPct >= 60)      elConfBar.style.background = 'var(--risk-low)';
        else if (confPct >= 30) elConfBar.style.background = 'var(--risk-medium)';
        else                    elConfBar.style.background = 'var(--text-muted)';

        // ─ No vehicle → grey out Doppler cards ─
        if (data.status === 'no_vehicle_detected' || !data.vehicle_detected) {
            elStatus.textContent = 'No Vehicle';
            statusCard.className = 'audio-result-card glass-panel audio-greyed';
            elVelocity.textContent = '—';
            elRisk.textContent = '—';
            riskCard.className = 'audio-result-card glass-panel audio-greyed';
            alertBanner.classList.add('hidden');

            // Still play original audio + show visualizer
            playOriginalFile('stationary', 'NONE');
            return;
        }

        // ─ Status ─
        const label = data.status.charAt(0).toUpperCase() + data.status.slice(1);
        elStatus.textContent = label;
        statusCard.className = 'audio-result-card glass-panel';
        if (data.status === 'approaching') statusCard.classList.add('audio-approaching');
        else if (data.status === 'receding') statusCard.classList.add('audio-receding');

        // ─ Velocity ─
        elVelocity.textContent = '~' + data.velocity + ' m/s';

        // ─ Risk ─
        elRisk.textContent = data.risk;
        riskCard.className = 'audio-result-card glass-panel';
        riskCard.classList.add('audio-risk-' + data.risk.toLowerCase());

        // ─ Alert (only when approaching) ─
        if (data.status === 'approaching' && data.risk === 'HIGH') {
            alertBanner.classList.remove('hidden');
            alertBanner.className = 'audio-alert audio-alert-high';
            alertText.textContent = 'COLLISION RISK — Vehicle Approaching';
        } else if (data.status === 'approaching' && data.risk === 'MEDIUM') {
            alertBanner.classList.remove('hidden');
            alertBanner.className = 'audio-alert audio-alert-medium';
            alertText.textContent = 'Vehicle Approaching';
        } else {
            alertBanner.classList.add('hidden');
        }

        // ─ Play original audio + visualizer ─
        playOriginalFile(data.status, data.risk);
    }

    function resetResults() {
        elVehicle.textContent = '—';
        elConfidence.textContent = '—';
        elConfBar.style.width = '0%';
        elStatus.textContent = '—';
        elVelocity.textContent = '—';
        elRisk.textContent = '—';
        vehicleCard.className = 'audio-result-card glass-panel';
        statusCard.className = 'audio-result-card glass-panel';
        riskCard.className = 'audio-result-card glass-panel';
    }

    // ── Play the original uploaded file with visualizer ──────────────────
    function playOriginalFile(status, risk) {
        ensureAudioCtx();
        killPlayback();
        stopViz();

        gainNode.gain.value = 1;

        // Create a Blob URL directly from the selected file — no base64 needed
        currentBlobUrl = URL.createObjectURL(selectedFile);

        audioElement = new Audio();
        audioElement.src = currentBlobUrl;

        // Pipe through Web Audio analyser for visualizer
        mediaSource = audioCtx.createMediaElementSource(audioElement);
        mediaSource.connect(analyser);

        // Pick bar color
        let color = { r: 100, g: 120, b: 160 }; // neutral
        if (status === 'approaching') {
            if (risk === 'HIGH')        color = { r: 239, g: 68, b: 68 };
            else if (risk === 'MEDIUM') color = { r: 245, g: 158, b: 11 };
            else                        color = { r: 34, g: 197, b: 94 };
        }

        showCanvas();
        startVisualizer(color);

        audioElement.play()
            .then(() => console.log('[Audio] Playback started'))
            .catch(err => console.error('[Audio] Playback failed:', err));

        audioElement.addEventListener('ended', () => {
            stopViz();
        });
    }

    function showCanvas() {
        placeholder.style.display = 'none';
        canvas.style.display = 'block';
    }

    // ── Visualizer ──────────────────────────────────────────────────────
    function startVisualizer(barColor) {
        stopViz();

        const dpr = window.devicePixelRatio || 1;
        const rect = canvas.parentElement.getBoundingClientRect();
        const W = rect.width;
        const H = 200;

        canvas.width  = W * dpr;
        canvas.height = H * dpr;
        canvas.style.width  = W + 'px';
        canvas.style.height = H + 'px';
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        const gap  = 4;
        const barW = Math.max(2, (W - gap * (BAR_COUNT - 1)) / BAR_COUNT);
        const totalW = BAR_COUNT * barW + (BAR_COUNT - 1) * gap;
        const offsetX = (W - totalW) / 2;

        const dataArray = new Uint8Array(analyser.frequencyBinCount);

        function frame() {
            ctx.clearRect(0, 0, W, H);
            analyser.getByteFrequencyData(dataArray);

            for (let i = 0; i < BAR_COUNT; i++) {
                const val = dataArray[i] / 255.0;
                let barH = val * (H - 10);
                if (barH < 2) barH = 2;

                const x = offsetX + i * (barW + gap);
                const y = H - barH;

                const grad = ctx.createLinearGradient(x, y, x, H);
                grad.addColorStop(0, `rgba(${barColor.r}, ${barColor.g}, ${barColor.b}, 0.95)`);
                grad.addColorStop(1, `rgba(${barColor.r}, ${barColor.g}, ${barColor.b}, 0.1)`);
                ctx.fillStyle = grad;

                ctx.beginPath();
                ctx.roundRect(x, y, barW, barH, [3, 3, 0, 0]);
                ctx.fill();
            }

            animationId = requestAnimationFrame(frame);
        }

        frame();
    }

})();
