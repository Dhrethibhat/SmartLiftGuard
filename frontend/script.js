const API_BASE = "http://127.0.0.1:8000";

let liveStatusInterval = null;
let sirenRepeatInterval = null;
let isMuted = false;
let currentState = "ALLOWED";

// ELEMENTS
const videoStatus = document.getElementById("videoStatus");
const liveCameraFeed = document.getElementById("liveCameraFeed");
const startLiveButton = document.getElementById("startLiveButton");
const stopLiveButton = document.getElementById("stopLiveButton");
const muteButton = document.getElementById("muteButton");
const downloadCsvButton = document.getElementById("downloadCsvButton");
const cameraMessage = document.getElementById("cameraMessage");
const modelErrorBanner = document.getElementById("modelErrorBanner");

// AUDIO SIREN (Web Audio API)
let audioCtx = null;

function ensureAudioContext() {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) {
        return null;
    }
    if (!audioCtx) {
        audioCtx = new AudioContextClass();
    }
    if (audioCtx.state === "suspended") {
        audioCtx.resume();
    }
    return audioCtx;
}

function playSingleSirenTone() {
    if (isMuted) {
        return;
    }
    const ctx = ensureAudioContext();
    if (!ctx) {
        return;
    }
    const start = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(1200, start);
    gain.gain.setValueAtTime(0.001, start);
    gain.gain.linearRampToValueAtTime(0.22, start + 0.02);
    gain.gain.setValueAtTime(0.22, start + 0.65);
    gain.gain.exponentialRampToValueAtTime(0.001, start + 0.72);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(start);
    osc.stop(start + 0.73);
}

function startSirenLoop() {
    if (sirenRepeatInterval) {
        return;
    }
    playSingleSirenTone();
    sirenRepeatInterval = setInterval(function () {
        if (currentState === "NOT ALLOWED" && !isMuted) {
            playSingleSirenTone();
        }
    }, 1500);
}

function stopSirenLoop() {
    if (sirenRepeatInterval) {
        clearInterval(sirenRepeatInterval);
        sirenRepeatInterval = null;
    }
}

if (muteButton) {
    muteButton.addEventListener("click", function () {
        isMuted = !isMuted;
        muteButton.textContent = isMuted ? "🔇 Siren: Muted" : "🔊 Siren: On";
        if (isMuted) {
            stopSirenLoop();
        } else if (currentState === "NOT ALLOWED") {
            ensureAudioContext();
            startSirenLoop();
        }
    });
}

// DATE AND CLOCK
function updateClock() {
    const now = new Date();
    document.getElementById("date").textContent = now.toLocaleDateString("en-US", {
        month: "short",
        day: "numeric",
        year: "numeric",
    });
    document.getElementById("clock").textContent = now.toLocaleTimeString("en-US");
}
updateClock();
setInterval(updateClock, 1000);

// ACCESS BANNER STATE
function updateAccessCard(state, banner, nonExemptCount, exemptCount) {
    const accessTitle = document.getElementById("accessTitle");
    const accessMessage = document.getElementById("accessMessage");
    const checkIcon = document.getElementById("checkIcon");
    const sirenStateText = document.getElementById("sirenStateText");

    const prevState = currentState;
    currentState = state;

    if (state === "NOT ALLOWED") {
        accessTitle.textContent = banner || "STUDENT DETECTED - LIFT ACCESS NOT ALLOWED";
        accessMessage.textContent = `${nonExemptCount} non-exempt student(s) detected`;
        checkIcon.textContent = "!";
        sirenStateText.textContent = isMuted ? "Muted" : "ACTIVE";
        if (prevState !== "NOT ALLOWED" || !sirenRepeatInterval) {
            startSirenLoop();
        }
    } else {
        accessTitle.textContent = banner || "ALLOWED - LIFT OPEN";
        accessMessage.textContent =
            exemptCount > 0
                ? `${exemptCount} wheelchair user(s) exempt`
                : "No non-exempt student detected";
        checkIcon.textContent = "✓";
        sirenStateText.textContent = "Standby";
        stopSirenLoop();
    }
}

// MODEL HEALTH BANNER
function updateModelHealth(modelStatus) {
    const healthText = document.getElementById("modelHealthText");
    const yoloBadge = document.getElementById("yoloBadge");
    if (!modelStatus) {
        return;
    }
    const errs = modelStatus.errors || {};
    const errKeys = Object.keys(errs);
    if (errKeys.length > 0) {
        const msg = errKeys.map((k) => `${k}: ${errs[k]}`).join(" | ");
        modelErrorBanner.textContent = `Model Error — ${msg}`;
        modelErrorBanner.style.display = "block";
        healthText.textContent = "Error";
        yoloBadge.textContent = "● Model Error";
    } else {
        modelErrorBanner.style.display = "none";
        healthText.textContent = `Ready (${(modelStatus.loaded_models || []).length})`;
        yoloBadge.textContent = "● YOLO Ready";
    }
}

// DB SUMMARY & HISTORY
async function refreshDashboardFromDb() {
    try {
        const [sumRes, detRes] = await Promise.all([
            fetch(`${API_BASE}/summary`),
            fetch(`${API_BASE}/detections`),
        ]);

        if (sumRes.ok) {
            const sum = await sumRes.json();
            const total = sum.students_detected ?? 0;
            document.getElementById("studentsDetected").textContent = total;
            document.getElementById("studentsDetectedRow").textContent = total;
            document.getElementById("alertsTriggered").textContent = sum.alerts_triggered ?? 0;
            document.getElementById("wheelchairExemptions").textContent = sum.wheelchair_exemptions ?? 0;
            document.getElementById("avgLatencyMs").textContent = Number(sum.avg_latency_ms ?? 0).toFixed(1);
            document.getElementById("detectionFps").textContent = Number(sum.fps ?? 0).toFixed(1);
            updateModelHealth(sum.model_status);
        }

        if (detRes.ok) {
            const detData = await detRes.json();
            renderHistoryTable(detData.detections || []);
        }
    } catch (error) {
        // Ignore transient network errors during startup
    }
}

function renderHistoryTable(detections) {
    const historyBody = document.getElementById("historyBody");
    historyBody.innerHTML = "";

    if (!Array.isArray(detections) || detections.length === 0) {
        historyBody.innerHTML = '<tr><td colspan="6">No detection history available.</td></tr>';
        return;
    }

    detections.slice(0, 50).forEach(function (row) {
        const tr = document.createElement("tr");

        const tdTime = document.createElement("td");
        tdTime.textContent = row.timestamp || "";

        const tdClass = document.createElement("td");
        const rawClass = String(row.class || "student").toLowerCase();
        if (["first_year", "second_year", "third_year", "student_uniform", "uniform"].includes(rawClass)) {
            tdClass.textContent = "Uniform Detected";
        } else if (["red_idcard", "student_id"].includes(rawClass)) {
            tdClass.textContent = "Student ID";
        } else {
            tdClass.textContent = row.class || "Student";
        }

        const tdConf = document.createElement("td");
        tdConf.textContent = row.confidence !== null && row.confidence !== undefined
            ? Number(row.confidence).toFixed(2)
            : "-";

        const tdSource = document.createElement("td");
        tdSource.textContent = row.source || "live";

        const tdExempt = document.createElement("td");
        tdExempt.textContent = row.exempt ? "1 (Yes)" : "0 (No)";

        const tdDecision = document.createElement("td");
        tdDecision.textContent = row.access_decision || "UNKNOWN";
        tdDecision.className = row.access_decision === "ALLOWED" ? "allowed" : "blocked";

        tr.appendChild(tdTime);
        tr.appendChild(tdClass);
        tr.appendChild(tdConf);
        tr.appendChild(tdSource);
        tr.appendChild(tdExempt);
        tr.appendChild(tdDecision);
        historyBody.appendChild(tr);
    });
}

// DOWNLOAD CSV
if (downloadCsvButton) {
    downloadCsvButton.addEventListener("click", function () {
        window.location.href = `${API_BASE}/events/csv`;
    });
}

// LIVE CAMERA
async function pollLiveStatus() {
    try {
        const response = await fetch(`${API_BASE}/live-status`);
        if (!response.ok) {
            return;
        }
        const data = await response.json();
        updateModelHealth(data.model_status);

        if (!data.active) {
            return;
        }

        updateAccessCard(
            data.state || "ALLOWED",
            data.banner || "ALLOWED - LIFT OPEN",
            data.non_exempt_count ?? 0,
            data.exempt_count ?? 0
        );

        document.getElementById("avgLatencyMs").textContent = Number(data.avg_latency_ms ?? 0).toFixed(1);
        document.getElementById("detectionFps").textContent = Number(data.fps ?? 0).toFixed(1);

        await refreshDashboardFromDb();
    } catch (error) {
        // Ignore transient polling errors while stream starts
    }
}

if (startLiveButton && stopLiveButton) {
    startLiveButton.addEventListener("click", function () {
        ensureAudioContext();
        cameraMessage.style.display = "none";

        liveCameraFeed.src = `${API_BASE}/live-camera?t=${Date.now()}`;
        liveCameraFeed.style.display = "block";

        startLiveButton.disabled = true;
        stopLiveButton.disabled = false;
        document.getElementById("videoSystemStatus").textContent = "Live Camera";
        videoStatus.textContent = "Live webcam active. Monitoring for students...";

        if (liveStatusInterval) {
            clearInterval(liveStatusInterval);
        }
        liveStatusInterval = setInterval(pollLiveStatus, 1000);
    });

    stopLiveButton.addEventListener("click", async function () {
        if (liveStatusInterval) {
            clearInterval(liveStatusInterval);
            liveStatusInterval = null;
        }
        stopSirenLoop();
        currentState = "ALLOWED";

        liveCameraFeed.removeAttribute("src");
        liveCameraFeed.style.display = "none";
        cameraMessage.style.display = "block";

        startLiveButton.disabled = false;
        stopLiveButton.disabled = true;

        try {
            await fetch(`${API_BASE}/stop-camera`, { method: "POST" });
        } catch (error) {
            // Ignore network errors on stop
        }

        updateAccessCard("ALLOWED", "ALLOWED - LIFT OPEN", 0, 0);
        document.getElementById("videoSystemStatus").textContent = "Standby";
        videoStatus.textContent = "Live camera stopped.";
    });
}

// Initial DB load on page open
refreshDashboardFromDb();
