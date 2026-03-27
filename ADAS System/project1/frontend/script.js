/* ─────────────────────────────────────────────────────────────
   ADAS Perception System — Frontend Script
   WebSocket client + canvas rendering for detections
   ───────────────────────────────────────────────────────────── */

(() => {
    'use strict';

    // ── DOM Elements ───────────────────────────────────────────
    const statusIndicator = document.getElementById('status-indicator');
    const statusText = document.getElementById('status-text');
    const fpsValue = document.getElementById('fps-value');

    const btnWebcam = document.getElementById('btn-webcam');
    const btnFile = document.getElementById('btn-file');
    const fileInputGroup = document.getElementById('file-input-group');
    const videoPathInput = document.getElementById('video-path');

    const btnStart = document.getElementById('btn-start');
    const btnStop = document.getElementById('btn-stop');

    const cameraFeed = document.getElementById('camera-feed');
    const depthFeed = document.getElementById('depth-feed');
    const detectionOverlay = document.getElementById('detection-overlay');
    const cameraPlaceholder = document.getElementById('camera-placeholder');
    const depthPlaceholder = document.getElementById('depth-placeholder');

    const statAvg = document.getElementById('stat-avg');
    const statClose = document.getElementById('stat-close');
    const statFar = document.getElementById('stat-far');
    const statCenter = document.getElementById('stat-center');
    const riskLevel = document.getElementById('risk-level');

    const collisionWarning = document.getElementById('collision-warning');
    const warningText = document.getElementById('warning-text');
    const warningTtc = document.getElementById('warning-ttc');

    const detectionCount = document.getElementById('detection-count');
    const detectionsList = document.getElementById('detections-list');

    const ctx = detectionOverlay.getContext('2d');

    // ── State ──────────────────────────────────────────────────
    let ws = null;
    let sourceMode = 'webcam'; // 'webcam' or 'file'
    let isStreaming = false;

    // ── Color palette for detection boxes ──────────────────────
    const BOX_COLORS = [
        '#FFFFFF', '#e2e8f0', '#94a3b8', '#cbd5e1',
        '#f1f5f9', '#d1d5db', '#9ca3af', '#6b7280'
    ];

    function getColorForClass(name) {
        let hash = 0;
        for (let i = 0; i < name.length; i++) {
            hash = name.charCodeAt(i) + ((hash << 5) - hash);
        }
        return BOX_COLORS[Math.abs(hash) % BOX_COLORS.length];
    }

    // ── Source Toggle ──────────────────────────────────────────
    btnWebcam.addEventListener('click', () => {
        sourceMode = 'webcam';
        btnWebcam.classList.add('active');
        btnFile.classList.remove('active');
        fileInputGroup.style.display = 'none';
    });

    btnFile.addEventListener('click', () => {
        sourceMode = 'file';
        btnFile.classList.add('active');
        btnWebcam.classList.remove('active');
        fileInputGroup.style.display = 'flex';
    });

    // ── Start / Stop ───────────────────────────────────────────
    btnStart.addEventListener('click', startStream);
    btnStop.addEventListener('click', stopStream);

    function startStream() {
        if (isStreaming) return;

        const source = sourceMode === 'file' ? videoPathInput.value.trim() : 'webcam';

        // Open WebSocket
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        ws = new WebSocket(`${protocol}//${window.location.host}/ws`);

        ws.onopen = () => {
            setStatus('connected', 'Connected');
            isStreaming = true;
            btnStart.disabled = true;
            btnStop.disabled = false;

            // Send start command
            ws.send(JSON.stringify({
                action: 'start',
                source: source
            }));
        };

        ws.onmessage = (event) => {
            const data = JSON.parse(event.data);
            handleMessage(data);
        };

        ws.onerror = (err) => {
            console.error('WebSocket error:', err);
            setStatus('error', 'Error');
        };

        ws.onclose = () => {
            setStatus('disconnected', 'Disconnected');
            isStreaming = false;
            btnStart.disabled = false;
            btnStop.disabled = true;
        };
    }

    function stopStream() {
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ action: 'stop' }));
        }
        cleanup();
    }

    function cleanup() {
        if (ws) {
            ws.close();
            ws = null;
        }
        isStreaming = false;
        btnStart.disabled = false;
        btnStop.disabled = true;
    }

    // ── Status UI ──────────────────────────────────────────────
    function setStatus(state, text) {
        statusIndicator.className = `status-badge ${state}`;
        statusText.textContent = text;
    }

    // ── Message Handler ────────────────────────────────────────
    function handleMessage(data) {
        if (data.type === 'frame') {
            updateFrame(data);
        } else if (data.type === 'status') {
            if (data.message === 'Stopped' || data.message === 'Stream ended') {
                setStatus('disconnected', data.message);
                isStreaming = false;
                btnStart.disabled = false;
                btnStop.disabled = true;
            }
        } else if (data.type === 'error') {
            setStatus('error', data.message);
            cleanup();
        }
    }

    function updateFrame(data) {
        // Camera image
        cameraFeed.src = `data:image/jpeg;base64,${data.image}`;
        cameraFeed.classList.add('visible');
        cameraPlaceholder.classList.add('hidden');

        // Depth image
        depthFeed.src = `data:image/jpeg;base64,${data.depth_image}`;
        depthFeed.classList.add('visible');
        depthPlaceholder.classList.add('hidden');

        // FPS
        fpsValue.textContent = data.fps.toFixed(1);

        // Stats
        updateStats(data.depth_stats);

        // Risk
        updateRisk(data.collision_risk);

        // Collision warning banner
        updateCollisionWarning(data.collision_warning, data.collision_ttc);

        // Detections
        drawDetections(data.detections || []);
        updateDetectionsList(data.detections || []);
    }

    // ── Stats Update ───────────────────────────────────────────
    function updateStats(stats) {
        statAvg.textContent = stats.average_depth.toFixed(1) + ' m';
        statClose.textContent = stats.closest_object.toFixed(1) + ' m';
        statFar.textContent = stats.farthest_object.toFixed(1) + ' m';
        statCenter.textContent = stats.center_depth.toFixed(1) + ' m';
    }

    // ── Risk Update ────────────────────────────────────────────
    function updateRisk(risk) {
        riskLevel.textContent = risk;
        riskLevel.className = 'risk-level';
        if (risk === 'LOW') riskLevel.classList.add('low');
        else if (risk === 'MEDIUM') riskLevel.classList.add('medium');
        else if (risk === 'HIGH') riskLevel.classList.add('high');
    }

    // ── Collision Warning Banner ──────────────────────────────
    function updateCollisionWarning(level, ttc) {
        if (!level || level === 'SAFE') {
            collisionWarning.classList.add('hidden');
            collisionWarning.className = 'collision-warning hidden';
            return;
        }

        collisionWarning.classList.remove('hidden');

        if (level === 'CRASH IMMINENT') {
            collisionWarning.className = 'collision-warning crash-imminent';
            warningText.textContent = '⚠ CRASH IMMINENT';
        } else if (level === 'CAUTION') {
            collisionWarning.className = 'collision-warning caution';
            warningText.textContent = '⚠ CAUTION';
        }

        if (ttc && ttc < 100) {
            warningTtc.textContent = `${ttc.toFixed(1)}s to impact`;
        } else {
            warningTtc.textContent = '';
        }
    }

    // ── Draw Bounding Boxes on Canvas ─────────────────────────
    function drawDetections(detections) {
        const container = document.getElementById('camera-container');
        const img = cameraFeed;

        if (!img.naturalWidth || !img.naturalHeight) return;

        // Match canvas to the displayed image size
        const rect = img.getBoundingClientRect();
        const containerRect = container.getBoundingClientRect();

        detectionOverlay.width = containerRect.width;
        detectionOverlay.height = containerRect.height;

        ctx.clearRect(0, 0, detectionOverlay.width, detectionOverlay.height);

        // Calculate scale: the image is object-fit: contain inside the container
        const imgAspect = img.naturalWidth / img.naturalHeight;
        const containerAspect = containerRect.width / containerRect.height;

        let drawWidth, drawHeight, offsetX, offsetY;
        if (imgAspect > containerAspect) {
            drawWidth = containerRect.width;
            drawHeight = containerRect.width / imgAspect;
            offsetX = 0;
            offsetY = (containerRect.height - drawHeight) / 2;
        } else {
            drawHeight = containerRect.height;
            drawWidth = containerRect.height * imgAspect;
            offsetX = (containerRect.width - drawWidth) / 2;
            offsetY = 0;
        }

        const scaleX = drawWidth / img.naturalWidth;
        const scaleY = drawHeight / img.naturalHeight;

        detections.forEach(det => {
            const [x1, y1, x2, y2] = det.bbox;
            const color = getColorForClass(det.name);

            const rx1 = x1 * scaleX + offsetX;
            const ry1 = y1 * scaleY + offsetY;
            const rx2 = x2 * scaleX + offsetX;
            const ry2 = y2 * scaleY + offsetY;
            const rw = rx2 - rx1;
            const rh = ry2 - ry1;

            // Box — red for approaching objects
            const boxColor = det.status === 'approaching' ? '#ff4444' : color;
            ctx.strokeStyle = boxColor;
            ctx.lineWidth = det.status === 'approaching' ? 2.5 : 1.5;
            ctx.setLineDash([]);
            ctx.strokeRect(rx1, ry1, rw, rh);

            // Semi-transparent fill
            ctx.fillStyle = color.replace(')', ', 0.06)').replace('rgb', 'rgba');
            ctx.fillRect(rx1, ry1, rw, rh);

            // Label with velocity + TTC warning
            const distText = det.distance > 0 ? ` · ${det.distance}m` : '';
            let velText = '';
            if (det.velocity !== undefined && det.velocity !== 0) {
                const arrow = det.status === 'approaching' ? '↓' : det.status === 'receding' ? '↑' : '';
                velText = ` ${arrow}${Math.abs(det.velocity).toFixed(1)}m/s`;
            }
            let warnText = '';
            if (det.warning === 'CRASH IMMINENT') {
                warnText = ` ⚠${det.ttc.toFixed(1)}s`;
            } else if (det.warning === 'CAUTION') {
                warnText = ` ${det.ttc.toFixed(1)}s`;
            }
            const zoneText = det.zone ? ` | ${det.zone.charAt(0).toUpperCase() + det.zone.slice(1)}` : '';
            const label = `${det.name}${distText}${zoneText}${velText}${warnText}`;
            ctx.font = '500 11px Inter, sans-serif';
            const labelWidth = ctx.measureText(label).width + 12;
            const labelHeight = 20;

            ctx.fillStyle = 'rgba(0, 0, 0, 0.7)';
            ctx.beginPath();
            ctx.roundRect(rx1, ry1 - labelHeight - 2, labelWidth, labelHeight, 4);
            ctx.fill();

            // Label text
            ctx.fillStyle = det.warning === 'CRASH IMMINENT' ? '#ff2222' :
                det.status === 'approaching' ? '#ff4444' : color;
            ctx.fillText(label, rx1 + 6, ry1 - 7);

            // Corner accents
            const cornerLen = Math.min(12, rw * 0.25, rh * 0.25);
            ctx.strokeStyle = color;
            ctx.lineWidth = 2;

            // Top-left
            ctx.beginPath();
            ctx.moveTo(rx1, ry1 + cornerLen);
            ctx.lineTo(rx1, ry1);
            ctx.lineTo(rx1 + cornerLen, ry1);
            ctx.stroke();

            // Top-right
            ctx.beginPath();
            ctx.moveTo(rx2 - cornerLen, ry1);
            ctx.lineTo(rx2, ry1);
            ctx.lineTo(rx2, ry1 + cornerLen);
            ctx.stroke();

            // Bottom-left
            ctx.beginPath();
            ctx.moveTo(rx1, ry2 - cornerLen);
            ctx.lineTo(rx1, ry2);
            ctx.lineTo(rx1 + cornerLen, ry2);
            ctx.stroke();

            // Bottom-right
            ctx.beginPath();
            ctx.moveTo(rx2 - cornerLen, ry2);
            ctx.lineTo(rx2, ry2);
            ctx.lineTo(rx2, ry2 - cornerLen);
            ctx.stroke();
        });
    }

    // ── Detections List UI ─────────────────────────────────────
    function updateDetectionsList(detections) {
        detectionCount.textContent = detections.length;

        if (detections.length === 0) {
            detectionsList.innerHTML = '<p class="no-detections">No objects detected</p>';
            return;
        }

        // Separate detections into zone buckets (every detection is a separate entry)
        const zoneBuckets = { 'left': [], 'center': [], 'right': [] };
        detections.forEach(det => {
            const z = det.zone || 'center';
            if (!zoneBuckets[z]) zoneBuckets[z] = [];
            zoneBuckets[z].push(det);
        });

        // Build per-zone numbered instance counters
        // e.g. if zone "left" has [car, car, person] → Car 1, Car 2, Person 1
        const columns = [
            { key: 'left', title: 'Left' },
            { key: 'center', title: 'Middle' },
            { key: 'right', title: 'Right' }
        ];

        let html = '';

        columns.forEach(col => {
            html += `<div class="zone-column">
                        <div class="zone-title">${col.title}</div>`;

            const items = zoneBuckets[col.key].sort((a, b) => a.distance - b.distance);

            if (items.length === 0) {
                html += `<div style="text-align: center; opacity: 0.3; font-size: 0.7em; margin-top: 10px;">None</div>`;
            } else {
                // Number each instance per class within this zone
                const classCounts = {};
                items.forEach(det => {
                    classCounts[det.name] = (classCounts[det.name] || 0) + 1;
                });
                const classIndex = {};

                items.forEach(det => {
                    const color = getColorForClass(det.name);
                    const isApproaching = det.status === 'approaching';
                    const isClose = det.distance > 0 && det.distance < 3;
                    const statusClass = isApproaching ? 'approaching' : det.status === 'receding' ? 'receding' : '';
                    const distText = det.distance > 0 ? `${det.distance}m` : '—';

                    // Numbered label: "Car 1", "Car 2", or just "Car" if only one
                    classIndex[det.name] = (classIndex[det.name] || 0) + 1;
                    const instanceLabel = classCounts[det.name] > 1
                        ? `${det.name} ${classIndex[det.name]}`
                        : det.name;

                    let velHtml = '';
                    if (det.velocity !== undefined && det.velocity !== 0) {
                        const arrow = isApproaching ? '↓' : '↑';
                        const velClass = isApproaching ? 'vel-approach' : 'vel-recede';
                        velHtml = `<span class="detection-velocity ${velClass}">${arrow}${Math.abs(det.velocity).toFixed(1)}m/s</span>`;
                    }

                    let ttcHtml = '';
                    if (det.warning === 'CRASH IMMINENT') {
                        ttcHtml = `<span class="detection-ttc ttc-crash">⚠ ${det.ttc.toFixed(1)}s</span>`;
                    } else if (det.warning === 'CAUTION') {
                        ttcHtml = `<span class="detection-ttc ttc-caution">${det.ttc.toFixed(1)}s</span>`;
                    }

                    html += `
                        <div class="detection-item ${statusClass}">
                            <div class="detection-name" style="width: 100%; display: flex; justify-content: space-between;">
                                <span><span class="color-dot" style="background:${isApproaching ? '#ff4444' : color}; display: inline-block; margin-right: 4px;"></span>${instanceLabel}</span>
                                <span class="detection-distance ${isClose ? 'close-warn' : ''}">${distText}</span>
                            </div>
                            <div class="detection-info" style="margin-top: 2px;">
                                ${ttcHtml}
                                ${velHtml}
                            </div>
                        </div>
                    `;
                });
            }
            html += `</div>`;
        });

        detectionsList.innerHTML = html;
    }

    // ── Handle page unload ─────────────────────────────────────
    window.addEventListener('beforeunload', () => {
        if (ws) ws.close();
    });
})();
