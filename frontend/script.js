const API_BASE = "http://127.0.0.1:8000";

let liveStatusInterval = null;
let sirenRepeatInterval = null;
let isMuted = false;
let currentState = "ALLOWED";
let currentVideoMode = "live";
let lastDbTotalDetections = 0;

// ELEMENTS
const sidebar = document.getElementById("sidebar");
const sidebarToggle = document.getElementById("sidebarToggle");
const sidebarOverlay = document.getElementById("sidebarOverlay");
const navItems = document.querySelectorAll(".nav-item");

const systemOnlineDot = document.getElementById("systemOnlineDot");
const systemOnlineText = document.getElementById("systemOnlineText");
const modelErrorBanner = document.getElementById("modelErrorBanner");

const cameraStage = document.getElementById("cameraStage");
const cameraMessage = document.getElementById("cameraMessage");
const liveCameraFeed = document.getElementById("liveCameraFeed");
const processedVideo = document.getElementById("processedVideo");
const fullscreenButton = document.getElementById("fullscreenButton");
const cameraFeedLabel = document.getElementById("cameraFeedLabel");
const cameraFooterLabel = document.getElementById("cameraFooterLabel");
const feedDot = document.getElementById("feedDot");

const videoModeSelect = document.getElementById("videoModeSelect");
const liveControls = document.getElementById("liveControls");
const uploadControls = document.getElementById("uploadControls");
const videoFileInput = document.getElementById("videoFileInput");
const processVideoButton = document.getElementById("processVideoButton");

const startLiveButton = document.getElementById("startLiveButton");
const stopLiveButton = document.getElementById("stopLiveButton");
const muteButton = document.getElementById("muteButton");
const downloadCsvButton = document.getElementById("downloadCsvButton");
const videoStatusText = document.getElementById("videoStatusText");

const kpiFrames = document.getElementById("kpiFrames");
const kpiFramesLabel = document.getElementById("kpiFramesLabel");
const kpiFramesBar = document.getElementById("kpiFramesBar");
const kpiDetections = document.getElementById("kpiDetections");
const kpiDetectionsLabel = document.getElementById("kpiDetectionsLabel");
const kpiDetectionsBar = document.getElementById("kpiDetectionsBar");

// MOBILE SIDEBAR TOGGLE
function closeSidebar() {
    if (sidebar) sidebar.classList.remove("open");
    if (sidebarOverlay) sidebarOverlay.classList.remove("open");
}

if (sidebarToggle && sidebar && sidebarOverlay) {
    sidebarToggle.addEventListener("click", function () {
        if (window.innerWidth <= 900) {
            sidebar.classList.toggle("open");
            sidebarOverlay.classList.toggle("open");
        } else {
            const collapsed = sidebar.style.display === "none";
            sidebar.style.display = collapsed ? "flex" : "none";
        }
    });

    sidebarOverlay.addEventListener("click", closeSidebar);
}

navItems.forEach(function (link) {
    link.addEventListener("click", function () {
        navItems.forEach((n) => n.classList.remove("active"));
        link.classList.add("active");
        if (window.innerWidth <= 900) {
            closeSidebar();
        }
    });
});

// FULLSCREEN TOGGLE
if (fullscreenButton && cameraStage) {
    fullscreenButton.addEventListener("click", function () {
        if (!document.fullscreenElement) {
            if (cameraStage.requestFullscreen) {
                cameraStage.requestFullscreen().catch(() => {});
            }
        } else if (document.exitFullscreen) {
            document.exitFullscreen().catch(() => {});
        }
    });
}

// STATUS HELPER
function setVideoStatus(message) {
    if (videoStatusText) {
        videoStatusText.textContent = message;
    }
}

function setFeedFooter(text, isLive) {
    if (cameraFooterLabel) {
        cameraFooterLabel.innerHTML = "";
        const dot = document.createElement("span");
        dot.className = isLive ? "feed-dot live" : "feed-dot";
        dot.id = "feedDot";
        cameraFooterLabel.appendChild(dot);
        cameraFooterLabel.appendChild(document.createTextNode(" " + text));
    } else if (feedDot) {
        feedDot.classList.toggle("live", Boolean(isLive));
    }
}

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
        const sirenStateText = document.getElementById("sirenStateText");
        if (isMuted) {
            stopSirenLoop();
            if (currentState === "NOT ALLOWED" && sirenStateText) {
                sirenStateText.textContent = "Muted";
            }
        } else if (currentState === "NOT ALLOWED") {
            ensureAudioContext();
            startSirenLoop();
            if (sirenStateText) {
                sirenStateText.textContent = "ACTIVE";
            }
        }
    });
}

// DATE AND CLOCK
function updateClock() {
    const now = new Date();
    const dateEl = document.getElementById("date");
    const clockEl = document.getElementById("clock");
    if (dateEl) {
        dateEl.textContent = now.toLocaleDateString("en-GB", {
            day: "2-digit",
            month: "short",
            year: "numeric",
        });
    }
    if (clockEl) {
        clockEl.textContent = now.toLocaleTimeString("en-US", {
            hour: "2-digit",
            minute: "2-digit",
        });
    }
}
updateClock();
setInterval(updateClock, 1000);

// ACCESS BANNER STATE
function updateAccessCard(state, banner, lecturerCount, badgeCount, studentCount, accompaniedCount, exemptCount, noIdCount) {
    const accessCard = document.getElementById("accessCard");
    const accessTitle = document.getElementById("accessTitle");
    const accessMessage = document.getElementById("accessMessage");
    const checkIcon = document.getElementById("checkIcon");
    const sirenStateText = document.getElementById("sirenStateText");
    const sirenSysDot = document.getElementById("sirenSysDot");
    const accessDecisionBar = document.getElementById("accessDecisionBar");
    const accessDecisionText = document.getElementById("accessDecisionText");

    const prevState = currentState;
    currentState = state;

    if (state === "NOT ALLOWED") {
        accessCard.classList.remove("allowed-state");
        accessCard.classList.add("denied-state");
        accessTitle.textContent = banner || "ACCESS DENIED";
        if (studentCount > 0) {
            accessMessage.textContent = `${studentCount} student ID(s) detected without Lecturer/Badge or Wheelchair`;
        } else if (noIdCount > 0) {
            accessMessage.textContent = `${noIdCount} person(s) detected with NO ID`;
        } else {
            accessMessage.textContent = "Unauthorized access detected";
        }
        checkIcon.textContent = "!";
        sirenStateText.textContent = isMuted ? "Muted" : "ACTIVE";
        if (sirenSysDot) {
            sirenSysDot.className = "sys-dot sys-err";
        }
        if (accessDecisionBar) {
            accessDecisionBar.classList.remove("allowed-pill");
            accessDecisionBar.classList.add("denied-pill");
        }
        if (accessDecisionText) {
            accessDecisionText.textContent = "NOT ALLOWED";
        }
        if (prevState !== "NOT ALLOWED" || !sirenRepeatInterval) {
            startSirenLoop();
        }
    } else {
        accessCard.classList.remove("denied-state");
        accessCard.classList.add("allowed-state");
        accessTitle.textContent = banner || "ACCESS ALLOWED";
        if (lecturerCount > 0 || badgeCount > 0) {
            const parts = [];
            if (lecturerCount > 0) parts.push(`${lecturerCount} lecturer ID`);
            if (badgeCount > 0) parts.push(`${badgeCount} badge ID`);
            if (accompaniedCount > 0) parts.push(`${accompaniedCount} accompanied student(s)`);
            accessMessage.textContent = `Authorized: ${parts.join(", ")}`;
        } else if (exemptCount > 0) {
            accessMessage.textContent = `Exempt: ${exemptCount} wheelchair user(s) allowed`;
        } else {
            accessMessage.textContent = "Monitoring Lecturer ID, Badge ID, Student ID & Wheelchair";
        }
        checkIcon.textContent = "✓";
        sirenStateText.textContent = "Standby";
        if (sirenSysDot) {
            sirenSysDot.className = "sys-dot sys-ok";
        }
        if (accessDecisionBar) {
            accessDecisionBar.classList.remove("denied-pill");
            accessDecisionBar.classList.add("allowed-pill");
        }
        if (accessDecisionText) {
            accessDecisionText.textContent = "ALLOWED";
        }
        stopSirenLoop();
    }
}

// MODEL & SYSTEM HEALTH
function setSystemOnline(isOnline) {
    if (systemOnlineDot) {
        systemOnlineDot.classList.toggle("offline", !isOnline);
    }
    if (systemOnlineText) {
        systemOnlineText.textContent = isOnline ? "System Online" : "Backend Offline";
    }
    const dbSysDot = document.getElementById("dbSysDot");
    const dbHealthText = document.getElementById("dbHealthText");
    if (dbSysDot && dbHealthText) {
        dbSysDot.className = isOnline ? "sys-dot sys-ok" : "sys-dot sys-err";
        dbHealthText.textContent = isOnline ? "Connected" : "Disconnected";
    }
}

function updateModelHealth(modelStatus) {
    const healthText = document.getElementById("modelHealthText");
    const modelSysDot = document.getElementById("modelSysDot");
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
        if (modelSysDot) modelSysDot.className = "sys-dot sys-err";
        yoloBadge.textContent = "● Model Error";
        yoloBadge.classList.remove("is-live");
        yoloBadge.classList.add("is-error");
    } else {
        modelErrorBanner.style.display = "none";
        healthText.textContent = `Ready (${(modelStatus.loaded_models || []).length})`;
        if (modelSysDot) modelSysDot.className = "sys-dot sys-ok";
        yoloBadge.classList.remove("is-error");
        if (liveStatusInterval) {
            yoloBadge.textContent = "● LIVE";
            yoloBadge.classList.add("is-live");
        } else {
            yoloBadge.textContent = "● YOLO Ready";
            yoloBadge.classList.remove("is-live");
        }
    }
}

function updateKpiBarsForLive(fpsValue, totalDetections) {
    if (currentVideoMode !== "live") {
        return;
    }
    const fps = Number(fpsValue || 0);
    if (kpiFrames) kpiFrames.textContent = fps.toFixed(1);
    if (kpiFramesLabel) kpiFramesLabel.textContent = "Detection FPS";
    if (kpiFramesBar) {
        const pct = Math.max(0, Math.min(100, (fps / 30) * 100));
        kpiFramesBar.style.width = `${pct.toFixed(0)}%`;
    }

    const total = Number(totalDetections || 0);
    if (kpiDetections) kpiDetections.textContent = total;
    if (kpiDetectionsLabel) kpiDetectionsLabel.textContent = "Detections Found";
    if (kpiDetectionsBar) {
        const pct = total > 0 ? Math.min(100, Math.max(12, total * 4)) : 0;
        kpiDetectionsBar.style.width = `${pct.toFixed(0)}%`;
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
            setSystemOnline(true);
            const sum = await sumRes.json();
            const total = sum.total_detections ?? 0;
            const fps = Number(sum.fps ?? 0);
            lastDbTotalDetections = total;

            document.getElementById("totalDetections").textContent = total;
            document.getElementById("lecturerCount").textContent = sum.lecturer_count ?? 0;
            document.getElementById("badgeCount").textContent = sum.badge_count ?? 0;
            document.getElementById("studentCount").textContent = sum.student_count ?? 0;
            const noIdEl = document.getElementById("noIdCount");
            if (noIdEl) noIdEl.textContent = sum.no_id_count ?? 0;
            const wcEl = document.getElementById("wheelchairCount");
            if (wcEl) wcEl.textContent = sum.wheelchair_exemptions ?? 0;
            document.getElementById("allowedCount").textContent = sum.allowed ?? 0;
            document.getElementById("alertsTriggered").textContent = sum.alerts_triggered ?? sum.not_allowed ?? 0;
            document.getElementById("avgLatencyMs").textContent = Number(sum.avg_latency_ms ?? 0).toFixed(1);
            document.getElementById("detectionFps").textContent = fps.toFixed(1);

            updateKpiBarsForLive(fps, total);
            updateModelHealth(sum.model_status);
        }

        if (detRes.ok) {
            const detData = await detRes.json();
            renderHistoryTable(detData.detections || []);
        }
    } catch (error) {
        setSystemOnline(false);
    }
}

function renderHistoryTable(detections) {
    const historyBody = document.getElementById("historyBody");
    historyBody.innerHTML = "";

    if (!Array.isArray(detections) || detections.length === 0) {
        historyBody.innerHTML = '<tr><td colspan="5" class="empty-cell">No detection history available.</td></tr>';
        return;
    }

    detections.slice(0, 50).forEach(function (row) {
        const tr = document.createElement("tr");

        const tdTime = document.createElement("td");
        tdTime.textContent = row.timestamp || "";

        const tdCategory = document.createElement("td");
        const rawCat = String(row.category || row.class || "student_id").toLowerCase();
        if (["lecturer_id", "lecturer", "blue_idcard"].includes(rawCat)) {
            tdCategory.textContent = "Lecturer ID";
        } else if (["badge_id", "badge", "batch", "hod_badge"].includes(rawCat)) {
            tdCategory.textContent = "Badge ID";
        } else if (rawCat === "student_accompanied") {
            tdCategory.textContent = "Student (with Lecturer/Badge)";
        } else if (rawCat === "no_id") {
            tdCategory.textContent = row.exempt ? "No ID (Wheelchair)" : "No ID";
        } else if (row.exempt) {
            tdCategory.textContent = "Student (Wheelchair)";
        } else {
            tdCategory.textContent = "Student ID";
        }

        const tdConf = document.createElement("td");
        tdConf.textContent =
            row.confidence !== null && row.confidence !== undefined
                ? Number(row.confidence).toFixed(2)
                : "-";

        const tdSource = document.createElement("td");
        tdSource.textContent = row.source || "live";

        const tdDecision = document.createElement("td");
        const decisionText = row.access_decision || "UNKNOWN";
        const tag = document.createElement("span");
        tag.className = decisionText === "ALLOWED" ? "decision-tag allowed" : "decision-tag blocked";
        tag.textContent = decisionText;
        tdDecision.appendChild(tag);

        tr.appendChild(tdTime);
        tr.appendChild(tdCategory);
        tr.appendChild(tdConf);
        tr.appendChild(tdSource);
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

// VIDEO SOURCE MODE SWITCH
if (videoModeSelect) {
    videoModeSelect.addEventListener("change", function () {
        currentVideoMode = videoModeSelect.value;
        if (currentVideoMode === "upload") {
            liveControls.style.display = "none";
            uploadControls.style.display = "flex";
            if (cameraFeedLabel) cameraFeedLabel.textContent = "Source: Recorded Video";
            if (kpiFramesLabel) kpiFramesLabel.textContent = "Frames Processed";
            if (kpiDetectionsLabel) kpiDetectionsLabel.textContent = "Detections Found";
            if (kpiFrames) kpiFrames.textContent = "0";
            if (kpiFramesBar) kpiFramesBar.style.width = "0%";
            setVideoStatus("Select a video file (.mp4, .avi, .mov, .mkv) to analyze.");
        } else {
            uploadControls.style.display = "none";
            liveControls.style.display = "grid";
            processedVideo.pause();
            processedVideo.removeAttribute("src");
            processedVideo.style.display = "none";
            if (!liveStatusInterval) {
                cameraMessage.style.display = "block";
            }
            if (cameraFeedLabel) cameraFeedLabel.textContent = "Camera: Lift Lobby";
            updateKpiBarsForLive(
                document.getElementById("detectionFps").textContent,
                lastDbTotalDetections
            );
            setVideoStatus(liveStatusInterval ? "Real-time detection in progress..." : "Live camera standby.");
        }
    });
}

// UPLOAD & PROCESS RECORDED VIDEO
if (processVideoButton) {
    processVideoButton.addEventListener("click", async function () {
        const file = videoFileInput && videoFileInput.files ? videoFileInput.files[0] : null;
        if (!file) {
            setVideoStatus("Please choose a video file first.");
            return;
        }

        // Stop live camera if running
        if (liveStatusInterval) {
            stopLiveButton.click();
        }

        processVideoButton.disabled = true;
        document.getElementById("videoSystemStatus").textContent = "Uploading...";
        setVideoStatus(`Uploading ${file.name}...`);

        try {
            const formData = new FormData();
            formData.append("file", file);

            const uploadRes = await fetch(`${API_BASE}/upload-video`, {
                method: "POST",
                body: formData,
            });
            if (!uploadRes.ok) {
                const err = await uploadRes.json().catch(() => ({}));
                throw new Error(err.detail || "Upload failed");
            }
            const uploadData = await uploadRes.json();

            document.getElementById("videoSystemStatus").textContent = "Processing...";
            setVideoStatus("Running YOLO detection on recorded video...");

            const procRes = await fetch(`${API_BASE}/process-video/${encodeURIComponent(uploadData.filename)}`, {
                method: "POST",
            });
            if (!procRes.ok) {
                const err = await procRes.json().catch(() => ({}));
                throw new Error(err.detail || "Video processing failed");
            }
            const result = await procRes.json();

            cameraMessage.style.display = "none";
            liveCameraFeed.style.display = "none";
            processedVideo.src = `${API_BASE}/processed-video/${encodeURIComponent(result.processed_video)}?t=${Date.now()}`;
            processedVideo.style.display = "block";
            setFeedFooter(`Processed Video • ${Number(result.fps ?? 0).toFixed(1)} FPS`, false);

            const frames = Number(result.frames_processed ?? 0);
            const dets = Number(result.detections_found ?? 0);
            if (kpiFrames) kpiFrames.textContent = frames;
            if (kpiFramesLabel) kpiFramesLabel.textContent = "Frames Processed";
            if (kpiFramesBar) kpiFramesBar.style.width = frames > 0 ? "100%" : "0%";
            if (kpiDetections) kpiDetections.textContent = dets;
            if (kpiDetectionsLabel) kpiDetectionsLabel.textContent = "Detections Found";
            if (kpiDetectionsBar) kpiDetectionsBar.style.width = dets > 0 ? "100%" : "0%";

            document.getElementById("avgLatencyMs").textContent = Number(result.avg_latency_ms ?? 0).toFixed(1);
            document.getElementById("detectionFps").textContent = Number(result.fps ?? 0).toFixed(1);
            document.getElementById("videoSystemStatus").textContent = "Completed";
            setVideoStatus(`Completed in ${result.processing_time_s ?? 0}s (${dets} detections).`);
            await refreshDashboardFromDb();
        } catch (error) {
            document.getElementById("videoSystemStatus").textContent = "Error";
            setVideoStatus(`Error: ${error.message}`);
        } finally {
            processVideoButton.disabled = false;
        }
    });
}

// LIVE CAMERA
async function pollLiveStatus() {
    try {
        const response = await fetch(`${API_BASE}/live-status`);
        if (!response.ok) {
            return;
        }
        setSystemOnline(true);
        const data = await response.json();
        updateModelHealth(data.model_status);

        if (!data.active) {
            return;
        }

        updateAccessCard(
            data.state || "ALLOWED",
            data.banner || "ACCESS ALLOWED",
            data.lecturer_count ?? 0,
            data.badge_count ?? 0,
            data.non_exempt_count ?? data.student_count ?? 0,
            data.accompanied_count ?? 0,
            data.exempt_count ?? 0,
            data.no_id_count ?? 0
        );

        const latency = Number(data.avg_latency_ms ?? 0);
        const fps = Number(data.fps ?? 0);
        document.getElementById("avgLatencyMs").textContent = latency.toFixed(1);
        document.getElementById("detectionFps").textContent = fps.toFixed(1);
        updateKpiBarsForLive(fps, lastDbTotalDetections);

        await refreshDashboardFromDb();
    } catch (error) {
        setSystemOnline(false);
    }
}

if (startLiveButton && stopLiveButton) {
    startLiveButton.addEventListener("click", function () {
        ensureAudioContext();
        cameraMessage.style.display = "none";
        processedVideo.pause();
        processedVideo.style.display = "none";

        liveCameraFeed.src = `${API_BASE}/live-camera?t=${Date.now()}`;
        liveCameraFeed.style.display = "block";

        startLiveButton.disabled = true;
        stopLiveButton.disabled = false;

        const videoSysDot = document.getElementById("videoSysDot");
        if (videoSysDot) videoSysDot.className = "sys-dot sys-ok";
        document.getElementById("videoSystemStatus").textContent = "Live Camera";
        setVideoStatus("Real-time detection in progress...");
        setFeedFooter("Live Feed • YOLO Detection Active", true);

        const yoloBadge = document.getElementById("yoloBadge");
        if (yoloBadge && !yoloBadge.classList.contains("is-error")) {
            yoloBadge.textContent = "● LIVE";
            yoloBadge.classList.add("is-live");
        }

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

        updateAccessCard("ALLOWED", "ACCESS ALLOWED", 0, 0, 0, 0, 0, 0);
        document.getElementById("videoSystemStatus").textContent = "Standby";
        setVideoStatus("Live camera stopped.");
        setFeedFooter("Standby • ID Access Control Mode", false);

        const yoloBadge = document.getElementById("yoloBadge");
        if (yoloBadge && !yoloBadge.classList.contains("is-error")) {
            yoloBadge.textContent = "● YOLO Ready";
            yoloBadge.classList.remove("is-live");
        }
    });
}

// Initial DB load on page open
refreshDashboardFromDb();
